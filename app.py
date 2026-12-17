#!/usr/bin/env python3
"""
Video to Text Converter
Upload any video (or audio) file -> MP3/WAV audio + timestamped transcript
in TXT, SRT, PDF and DOCX.

Transcription engines, in order:
1. Fast engine (Groq): if the GROQ_API_KEY environment variable is set,
   audio chunks go to Groq's Whisper API (whisper-large-v3-turbo) for
   GPU-speed transcription. The key is read from the environment only;
   it is never written to code, logs or responses.
2. Free CPU engine: local faster-whisper (tiny/base, CPU). Used when no
   key is set, and automatically as a fallback if Groq fails or its
   free limit is hit, so a job never dies because of the fast engine.

No ads, no paywall, no in-app file/count limits. Files are processed one
by one from a queue; long files are transcribed in chunks with progress.
The only real limits are the server's disk, RAM and CPU speed, plus any
rate limit on the optional Groq key.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file, abort
from werkzeug.utils import secure_filename

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_DIR", BASE / "data"))
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for d in (UPLOADS, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "600"))  # 10-minute CPU chunks
MODELS = ("tiny", "base")
# Groq fast engine. Key comes from the environment only, never from code.
GROQ_API_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODEL = "whisper-large-v3-turbo"
GROQ_CHUNK_SECONDS = 540          # 9-minute chunks
GROQ_MAX_UPLOAD_BYTES = 24 * 1024 * 1024   # stay under Groq's 25 MB limit
GROQ_TIMEOUT_SECONDS = 120
GROQ_RETRY_DELAY_SECONDS = 3      # one retry on 429/5xx, after this pause
LANGUAGES = {"auto": None, "hi": "hi", "en": "en", "gu": "gu", "mr": "mr", "pa": "pa", "bn": "bn", "ta": "ta", "te": "te", "kn": "kn", "ml": "ml", "ur": "ur", "or": "or", "as": "as", "ne": "ne", "si": "si", "sa": "sa", "es": "es", "fr": "fr", "de": "de", "pt": "pt", "it": "it", "ar": "ar", "ru": "ru", "ja": "ja", "ko": "ko", "zh": "zh", "id": "id", "tr": "tr", "nl": "nl", "pl": "pl", "vi": "vi", "th": "th", "fa": "fa", "ps": "ps"}  # Whisper language codes; auto = detect
MP3_BITRATES = (320, 192, 128, 64)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = None  # no in-app size limit; server disk is the limit

jobs = {}          # job_id -> dict
jobs_lock = threading.Lock()
queue = []         # job_ids waiting
queue_event = threading.Event()
_model_cache = {}
_model_lock = threading.Lock()


def ffprobe_duration(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120)
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def run(cmd, timeout=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "ffmpeg failed")[-500:])
    return r


def get_model(name):
    with _model_lock:
        if name not in _model_cache:
            from faster_whisper import WhisperModel
            # int8 keeps RAM low enough for small/free servers
            _model_cache[name] = WhisperModel(name, device="cpu", compute_type="int8")
        return _model_cache[name]


def load_wav_array(path):
    """Read a 16 kHz mono 16-bit WAV as float32 numpy (bypasses PyAV decode)."""
    import wave
    import numpy as np
    with wave.open(str(path), "rb") as w:
        frames = w.readframes(w.getnframes())
        channels = w.getnchannels()
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


class GroqError(RuntimeError):
    """Groq fast engine failed; caller falls back to the CPU engine."""


# Groq verbose_json reports the detected language as a name ("Hindi"),
# local faster-whisper reports a code ("hi"). Normalise to the code so
# the dashboard and PDF/DOCX show the same thing for both engines.
_LANGUAGE_NAMES = {
    "hindi": "hi", "english": "en", "gujarati": "gu", "marathi": "mr",
    "punjabi": "pa", "bengali": "bn", "tamil": "ta", "telugu": "te",
    "kannada": "kn", "malayalam": "ml", "urdu": "ur", "odia": "or",
    "assamese": "as", "nepali": "ne", "sinhala": "si", "sanskrit": "sa",
    "spanish": "es", "french": "fr", "german": "de", "portuguese": "pt",
    "italian": "it", "arabic": "ar", "russian": "ru", "japanese": "ja",
    "korean": "ko", "chinese": "zh", "indonesian": "id", "turkish": "tr",
    "dutch": "nl", "polish": "pl", "vietnamese": "vi", "thai": "th",
    "persian": "fa", "pashto": "ps",
}


def _normalise_language(value):
    if not value:
        return None
    value = str(value).strip().lower()
    return _LANGUAGE_NAMES.get(value, value)


def _groq_multipart_body(path, language):
    """Build a multipart/form-data body with the stdlib only."""
    boundary = "----VideoToText" + uuid.uuid4().hex
    fields = [("model", GROQ_MODEL),
              ("response_format", "verbose_json"),
              ("timestamp_granularities[]", "segment")]
    if language:  # None means auto detect: omit the field entirely
        fields.append(("language", language))
    body = bytearray()
    for name, value in fields:
        body += (f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                 f"{value}\r\n").encode("utf-8")
    body += (f"--{boundary}\r\n"
             f'Content-Disposition: form-data; name="file"; '
             f'filename="{path.name}"\r\n'
             f"Content-Type: audio/mpeg\r\n\r\n").encode("utf-8")
    body += path.read_bytes()
    body += f"\r\n--{boundary}--\r\n".encode("utf-8")
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def groq_transcribe_chunk(path, language, api_key):
    """One Groq transcription request. Retries once on 429/5xx.

    Returns the parsed verbose_json dict. Raises GroqError on any
    failure; the message never contains the API key.
    """
    body, content_type = _groq_multipart_body(path, language)
    last_error = None
    for attempt in (1, 2):
        req = urllib.request.Request(
            GROQ_API_URL, data=body, method="POST",
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": content_type})
        try:
            with urllib.request.urlopen(
                    req, timeout=GROQ_TIMEOUT_SECONDS) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # Read and discard the error body; never echo it back, it is
            # not needed and must not leak request details into logs.
            try:
                e.read()
            except Exception:
                pass
            last_error = GroqError(f"Groq HTTP {e.code}")
            if e.code != 429 and e.code < 500:
                raise last_error
        except Exception as e:  # timeout, DNS, connection reset, bad JSON
            last_error = GroqError(f"Groq request failed: {type(e).__name__}")
        if attempt == 1:
            time.sleep(GROQ_RETRY_DELAY_SECONDS)
    raise last_error or GroqError("Groq request failed")


def transcribe_with_groq(job_id, mono, outdir, language, api_key):
    """Transcribe the 16 kHz mono WAV via Groq, chunk by chunk.

    Chunks are 9-minute 64 kbps MP3s (about 4.3 MB each, safely under
    the 24 MB upload cap). Segment timestamps are offset back to the
    full timeline. Returns (segments, detected_language_code).
    """
    chunk_dir = outdir / "_groq_chunks"
    chunk_dir.mkdir(exist_ok=True)
    try:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(mono), "-vn",
             "-ac", "1", "-ar", "16000", "-codec:a", "libmp3lame",
             "-b:a", "64k", "-f", "segment",
             "-segment_time", str(GROQ_CHUNK_SECONDS),
             "-reset_timestamps", "1",
             str(chunk_dir / "chunk-%05d.mp3")])
        chunks = sorted(chunk_dir.glob("chunk-*.mp3"))
        if not chunks:
            raise GroqError("No audio chunks could be made for Groq")
        for chunk in chunks:
            if chunk.stat().st_size >= GROQ_MAX_UPLOAD_BYTES:
                raise GroqError("Audio chunk too large for Groq upload")
        total = len(chunks)
        set_job(job_id, engine="groq", chunks_total=total, chunks_done=0,
                segments=[], segments_total=0,
                status="Fast engine (Groq) transcribing")
        segments_all = []
        detected = None
        for i, chunk in enumerate(chunks):
            offset = i * GROQ_CHUNK_SECONDS
            data = groq_transcribe_chunk(chunk, language, api_key)
            if detected is None:
                detected = _normalise_language(data.get("language"))
            chunk_segments = data.get("segments") or []
            if chunk_segments:
                for s in chunk_segments:
                    text = str(s.get("text", "")).strip()
                    if text:
                        segments_all.append(
                            (offset + float(s.get("start", 0)),
                             offset + float(s.get("end", 0)), text))
            elif str(data.get("text", "")).strip():
                # No segment timestamps returned: keep the text as one
                # segment spanning the chunk instead of losing it.
                segments_all.append(
                    (offset, offset + float(data.get("duration") or 0),
                     str(data["text"]).strip()))
            done = i + 1
            set_job(job_id, segments=_segment_dicts(segments_all),
                    segments_total=len(segments_all), chunks_done=done,
                    progress=10 + int(88 * done / total),
                    status=("Fast engine (Groq) transcribing "
                            f"chunk {done}/{total}"))
        return segments_all, detected
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def transcribe_local(job_id, mono, outdir, model_name, language):
    """Transcribe the 16 kHz mono WAV with local faster-whisper (CPU)."""
    chunk_dir = outdir / "_chunks"
    chunk_dir.mkdir(exist_ok=True)
    try:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(mono),
             "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
             "-c", "copy", str(chunk_dir / "chunk-%05d.wav")])
        chunks = sorted(chunk_dir.glob("chunk-*.wav")) or [mono]
        total = len(chunks)
        set_job(job_id, engine="cpu", chunks_total=total, chunks_done=0,
                segments=[], segments_total=0,
                status=("Free CPU engine transcribing "
                        "(fast engine limit/no key)"))
        model = get_model(model_name)
        segments_all = []
        detected = None
        for i, chunk in enumerate(chunks):
            offset = i * CHUNK_SECONDS
            segs, info = model.transcribe(
                load_wav_array(chunk), language=language, vad_filter=True,
                beam_size=1, condition_on_previous_text=False)
            if detected is None:
                detected = getattr(info, "language", None)
            for s in segs:
                text = s.text.strip()
                if text:
                    segments_all.append((offset + s.start, offset + s.end, text))
            done = i + 1
            set_job(job_id, segments=_segment_dicts(segments_all),
                    segments_total=len(segments_all), chunks_done=done,
                    progress=10 + int(88 * done / total),
                    status=("Free CPU engine transcribing "
                            "(fast engine limit/no key) "
                            f"chunk {done}/{total}"))
        return segments_all, detected
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def srt_time(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def set_job(job_id, **kw):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kw)



FONT_DIRS = ("/usr/share/fonts/truetype/noto", "/usr/share/fonts/truetype/dejavu",
             "/usr/share/fonts", "C:/Windows/Fonts")


def _find_font(names):
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return str(p)
    return None


def _ts(sec):
    """Timestamp as HH:MM:SS, e.g. 00:01:23 (podcast style)."""
    return srt_time(sec).replace(",", ".")[:8]


def _segment_dicts(segments):
    return [{"start": round(float(s), 2), "end": round(float(e), 2),
             "text": t} for s, e, t in segments]


def make_transcript_pdf(path, filename, language, segments):
    """Transcript PDF with embedded Unicode font (Hindi/Devanagari safe)."""
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    main_font = _find_font(["NotoSans-Regular.ttf", "DejaVuSans.ttf", "arial.ttf"])
    bold_font = _find_font(["NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"])
    deva_font = _find_font(["NotoSansDevanagari-Regular.ttf"])
    deva_bold = _find_font(["NotoSansDevanagari-Bold.ttf"])
    family = "helvetica"
    if main_font:
        pdf.add_font("NotoSans", "", main_font)
        if bold_font:
            pdf.add_font("NotoSans", "B", bold_font)
        family = "NotoSans"
        fallbacks = []
        if deva_font:
            pdf.add_font("NotoDeva", "", deva_font)
            if deva_bold:
                pdf.add_font("NotoDeva", "B", deva_bold)
            fallbacks.append("NotoDeva")
        if fallbacks:
            try:
                pdf.set_fallback_fonts(fallbacks)
            except Exception:
                pass
        try:
            pdf.set_text_shaping(True)  # correct Devanagari matra shaping
        except Exception:
            pass
    pdf.set_font(family, "B" if bold_font else "", 18)
    pdf.multi_cell(0, 9, "Transcript", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(family, "", 11)
    pdf.multi_cell(0, 6, f"File: {filename}", new_x="LMARGIN", new_y="NEXT")
    if language:
        pdf.multi_cell(0, 6, f"Detected language: {language}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font(family, "", 12)
    if segments:
        for start, end, text in segments:
            pdf.multi_cell(0, 7, f"[{_ts(start)} - {_ts(end)}]  {text}", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
    else:
        pdf.multi_cell(0, 7, "No speech was detected in this file.", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def make_transcript_docx(path, filename, language, segments):
    """Transcript DOCX (opens in Word / Google Docs) with timestamps."""
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Noto Sans"
    style.font.size = Pt(12)
    doc.add_heading("Transcript", level=1)
    doc.add_paragraph(f"File: {filename}")
    if language:
        doc.add_paragraph(f"Detected language: {language}")
    if segments:
        for start, end, text in segments:
            p = doc.add_paragraph()
            run = p.add_run(f"[{_ts(start)} - {_ts(end)}]  ")
            run.bold = True
            p.add_run(text)
    else:
        doc.add_paragraph("No speech was detected in this file.")
    doc.save(str(path))


def process_job(job_id):
    with jobs_lock:
        job = dict(jobs[job_id])
    src = Path(job["src"])
    outdir = OUTPUTS / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(job["filename"]).stem or "audio"
    try:
        set_job(job_id, status="extracting audio", progress=2)
        duration = ffprobe_duration(src)
        set_job(job_id, duration=duration)

        # WAV (full quality) + MP3 in 4 qualities
        wav = outdir / f"{stem}.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
             "-ac", "2", "-ar", "44100", str(wav)])
        outputs = {"wav": wav.name}
        for br in MP3_BITRATES:
            mp3 = outdir / f"{stem}-{br}kbps.mp3"
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
                 "-codec:a", "libmp3lame", "-b:a", f"{br}k", str(mp3)])
            outputs[f"mp3-{br}"] = mp3.name
        set_job(job_id, outputs=dict(outputs), progress=10,
                status="audio ready, transcribing")

        # 16 kHz mono WAV: the single source both engines transcribe.
        mono = outdir / "_mono16k.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
             "-ac", "1", "-ar", "16000", str(mono)])

        language = LANGUAGES.get(job["language"])
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        segments_all = None   # list of (start, end, text)
        detected = None
        if api_key:
            try:
                segments_all, detected = transcribe_with_groq(
                    job_id, mono, outdir, language, api_key)
            except Exception:
                # Fast engine failed or hit its limit: fall through to
                # the free CPU engine below. Partial Groq segments are
                # discarded so the transcript is never half-and-half.
                segments_all = None
                detected = None
        if segments_all is None:
            segments_all, detected = transcribe_local(
                job_id, mono, outdir, job["model"], language)

        txt = outdir / f"{stem}-transcript.txt"
        txt.write_text(
            "\n".join(f"[{_ts(s)}] {t}" for s, _, t in segments_all) + "\n",
            encoding="utf-8")
        srt = outdir / f"{stem}-transcript.srt"
        with srt.open("w", encoding="utf-8") as f:
            for n, (a, b, t) in enumerate(segments_all, 1):
                f.write(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n")
        outputs["txt"] = txt.name
        outputs["srt"] = srt.name
        pdf = outdir / f"{stem}-transcript.pdf"
        make_transcript_pdf(pdf, job["filename"], detected, segments_all)
        outputs["pdf"] = pdf.name
        docx = outdir / f"{stem}-transcript.docx"
        make_transcript_docx(docx, job["filename"], detected, segments_all)
        outputs["docx"] = docx.name

        # clean intermediates, keep only downloadable outputs + original
        # (engine chunk folders are removed inside each engine function)
        mono.unlink(missing_ok=True)
        set_job(job_id, status="done", progress=100, outputs=outputs,
                detected_language=detected,
                segments=_segment_dicts(segments_all),
                segments_total=len(segments_all),
                preview="\n".join(
                    f"[{_ts(s)}] {t}" for s, _, t in segments_all)[:20000],
                finished_at=time.time())
    except Exception as e:
        set_job(job_id, status="error", error=str(e)[:500])


def worker():
    while True:
        queue_event.wait()
        while True:
            with jobs_lock:
                if not queue:
                    queue_event.clear()
                    break
                job_id = queue.pop(0)
                if job_id in jobs:
                    jobs[job_id]["status"] = "processing"
            process_job(job_id)


threading.Thread(target=worker, daemon=True).start()


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/api/health")
def health():
    # fast_engine only says whether a Groq key is configured; the key
    # itself is never returned.
    return jsonify(ok=True, ffmpeg=bool(shutil.which("ffmpeg")),
                   fast_engine=bool(os.environ.get("GROQ_API_KEY", "").strip()),
                   jobs=len(jobs), queued=len(queue))


@app.route("/api/jobs", methods=["POST"])
def create_jobs():
    files = request.files.getlist("files") or request.files.getlist("file")
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify(error="No file selected."), 400
    model = request.form.get("model", "tiny")
    if model not in MODELS:
        model = "tiny"
    language = request.form.get("language", "auto")
    if language not in LANGUAGES:
        language = "auto"
    created = []
    for f in files:
        job_id = uuid.uuid4().hex[:12]
        safe = secure_filename(f.filename) or "upload"
        dest_dir = UPLOADS / job_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / safe
        f.save(dest)
        job = {"id": job_id, "filename": f.filename, "src": str(dest),
               "size": dest.stat().st_size, "model": model,
               "language": language, "status": "queued", "progress": 0,
               "engine": None,
               "outputs": {}, "created_at": time.time()}
        with jobs_lock:
            jobs[job_id] = job
            queue.append(job_id)
        created.append(public_job(job))
    queue_event.set()
    return jsonify(jobs=created)


def public_job(job):
    out = {k: job.get(k) for k in
           ("id", "filename", "size", "model", "language", "status",
            "progress", "engine", "outputs", "duration", "chunks_total",
            "chunks_done", "detected_language", "preview", "error")}
    segments = job.get("segments") or []
    out["segments"] = segments[:500]
    out["segments_total"] = job.get("segments_total", len(segments))
    out["segments_truncated"] = len(segments) > 500
    return out


@app.route("/api/jobs")
def list_jobs():
    with jobs_lock:
        items = sorted(jobs.values(), key=lambda j: j["created_at"], reverse=True)
        return jsonify(jobs=[public_job(j) for j in items],
                       queued=len(queue))


@app.route("/api/jobs/<job_id>")
def get_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            abort(404)
        return jsonify(public_job(job))


@app.route("/api/jobs/<job_id>/download/<kind>")
def download(job_id, kind):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job or kind not in job.get("outputs", {}):
        abort(404)
    path = OUTPUTS / job_id / job["outputs"][kind]
    if not path.exists():
        abort(404)
    return send_file(path, as_attachment=True, download_name=path.name)


@app.route("/api/jobs/<job_id>", methods=["DELETE"])
def delete_job(job_id):
    with jobs_lock:
        job = jobs.pop(job_id, None)
        if job_id in queue:
            queue.remove(job_id)
    if not job:
        abort(404)
    shutil.rmtree(UPLOADS / job_id, ignore_errors=True)
    shutil.rmtree(OUTPUTS / job_id, ignore_errors=True)
    return jsonify(ok=True)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#0d1126">
<meta name="format-detection" content="telephone=no">
<title>Video to Text Converter - Free Audio to Text, Video to Audio and Podcast Transcript</title>
<meta name="description" content="Free video to text converter. Upload video, podcast or audio in any format and convert video to text, audio to text or video to audio MP3. Transcript with timestamps in TXT, PDF, DOC and SRT, Hindi and 34 languages, no ads.">
<meta name="keywords" content="video to text converter, audio to text, video to audio, podcast transcript, speech to text Hindi, transcript generator, MP4 to text, MP3 to text">
<meta name="robots" content="index, follow">
<link rel="canonical" href="https://video-to-audio-transcript-rajan.netlify.app/">
<meta property="og:type" content="website">
<meta property="og:title" content="Video to Text Converter - Free Audio to Text, Video to Audio and Podcast Transcript">
<meta property="og:description" content="Free video to text converter. Upload video, podcast or audio in any format and convert video to text, audio to text or video to audio MP3. Transcript with timestamps in TXT, PDF, DOC and SRT, Hindi and 34 languages, no ads.">
<meta property="og:url" content="https://video-to-audio-transcript-rajan.netlify.app/">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="Video to Text Converter - Free Audio to Text, Video to Audio and Podcast Transcript">
<meta name="twitter:description" content="Free video to text converter. Upload video, podcast or audio in any format and convert video to text, audio to text or video to audio MP3. Transcript with timestamps in TXT, PDF, DOC and SRT, Hindi and 34 languages, no ads.">
<script type="application/ld+json">{"@context": "https://schema.org", "@type": "WebApplication", "name": "Video to Text Converter", "applicationCategory": "MultimediaApplication", "operatingSystem": "Any browser", "offers": {"@type": "Offer", "price": "0", "priceCurrency": "INR"}, "description": "Free video to text converter. Upload video, podcast or audio in any format and convert video to text, audio to text or video to audio MP3. Transcript with timestamps in TXT, PDF, DOC and SRT, Hindi and 34 languages, no ads.", "featureList": ["Video to text", "Audio to text", "Video to audio MP3", "Podcast transcript with timestamps", "TXT PDF DOC SRT transcript", "Hindi and 34 languages"]}</script>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font-family:"Avenir Next","Segoe UI",system-ui,-apple-system,Arial,sans-serif;background:#eef0f8;color:#161b33;line-height:1.55}
a{color:inherit}.wrap{max-width:1160px;margin:0 auto;padding:0 24px}
header{position:sticky;top:0;z-index:20;background:rgba(13,17,38,.96);border-bottom:1px solid #2a3160}
.nav{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:14px 0}
.logo{display:flex;align-items:center;gap:11px;text-decoration:none;font-weight:800;font-size:18px;letter-spacing:-.3px;color:#fff}
.logo-mark{width:38px;height:38px;border-radius:10px;background:linear-gradient(140deg,#7c5cff,#4b2fd6);color:#ffd166;display:flex;align-items:center;justify-content:center;font-size:17px;font-weight:800;box-shadow:0 6px 18px rgba(124,92,255,.45)}
.logo small{display:block;font-size:11px;font-weight:700;color:#aeb6dd;letter-spacing:.6px;text-transform:uppercase}
.nav-links{display:flex;gap:26px;align-items:center;font-size:14.5px;font-weight:600;color:#d6dbf2}
.nav-links a{text-decoration:none}.nav-links a:hover{color:#ffd166}
.nav-cta{background:#ffb03a;color:#231400!important;padding:10px 18px;border-radius:999px;font-weight:800}
.hero{position:relative;padding:66px 0 58px;text-align:center;color:#fff;background:radial-gradient(760px 380px at 50% -80px,rgba(124,92,255,.55) 0%,rgba(124,92,255,0) 70%),linear-gradient(180deg,#141a3d 0%,#0d1126 100%)}
.hero:before,.hero:after{content:"";position:absolute;top:0;bottom:0;width:26px;background-image:radial-gradient(circle at 50% 50%,rgba(255,255,255,.28) 5px,transparent 6px);background-size:26px 34px;background-repeat:repeat-y;opacity:.5}
.hero:before{left:10px}.hero:after{right:10px}
.badge{display:inline-flex;gap:8px;align-items:center;background:rgba(255,255,255,.08);border:1px solid #454e85;border-radius:999px;padding:7px 15px;font-size:13px;font-weight:700;color:#e7eaff}
.badge i{width:8px;height:8px;border-radius:50%;background:#ffb03a;display:inline-block;box-shadow:0 0 0 4px rgba(255,176,58,.22)}
h1{font-size:54px;line-height:1.07;letter-spacing:-1.4px;margin:24px auto 14px;max-width:860px;font-weight:800}
h1 .hl{color:#b7a6ff}h1 .hl2{color:#ffd166;white-space:nowrap}
.sub{color:#ccd3f2;font-size:17.5px;max-width:760px;margin:0 auto 30px}
.card{max-width:880px;margin:0 auto;background:#fff;color:#161b33;border:1px solid #d9def2;border-radius:20px;padding:24px;box-shadow:0 30px 70px rgba(4,6,20,.5);text-align:left}
#drop{border:2px dashed #9a8cff;border-radius:16px;padding:42px 18px;text-align:center;cursor:pointer;background:#f7f8ff}
#drop:hover{border-color:#7c5cff;background:#eef0ff}
#drop.over{border-color:#ffb03a;background:#fff4e0;box-shadow:inset 0 0 0 3px rgba(255,176,58,.25)}
#drop b{font-size:20px;color:#141a3d}.hint{color:#4c547e;font-size:14px;margin-top:7px}
#picked{margin-top:12px;font-weight:700;color:#5233e0;word-break:break-all}#picked:empty{margin-top:0}
.row{display:flex;gap:12px;flex-wrap:wrap;margin-top:18px}
label{font-size:14px;font-weight:700;color:#2b3170;display:flex;flex-direction:column;gap:6px;flex:1;min-width:150px}
select{padding:12px;border:1.5px solid #c9cffc;border-radius:11px;font-size:16px;background:#fff;color:#161b33;font-family:inherit}
select:focus{border-color:#7c5cff;outline:3px solid rgba(124,92,255,.2)}
#go{background:linear-gradient(140deg,#7c5cff,#5233e0);color:#fff;border:0;border-radius:14px;padding:16px 22px;font-size:17px;font-weight:800;cursor:pointer;width:100%;margin-top:18px;font-family:inherit;box-shadow:0 12px 26px rgba(92,60,230,.4)}
#go:hover:not(:disabled){filter:brightness(1.08)}#go:disabled{background:#b9bde0;box-shadow:none;cursor:not-allowed}
.trust{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}
.trust span{background:#ece8ff;color:#3d25a8;border:1px solid #d5ccff;border-radius:999px;padding:5px 12px;font-size:13px;font-weight:700}
.formats{margin-top:18px;border-top:1px solid #dde1f2;padding-top:16px;display:grid;gap:10px}
.fmt-group{display:grid;grid-template-columns:118px 1fr;gap:10px;font-size:13.5px;line-height:1.6}
.fmt-group b{color:#141a3d}.fmt-group span{color:#4c547e;word-break:break-word}
.fmt-note{margin:2px 0 0;color:#4c547e;font-size:13.5px;line-height:1.65}
#jobs{max-width:880px;margin:0 auto;text-align:left}
.job{background:#fff;color:#161b33;border:1px solid #d9def2;border-left:6px solid #7c5cff;border-radius:16px;padding:18px;margin-top:16px;box-shadow:0 20px 44px rgba(4,6,20,.35)}
.job h3{margin:0 0 4px;font-size:16px;word-break:break-all;color:#141a3d}
.meta{color:#5a628c;font-size:13px}
.flowsteps{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:14px 0 4px}
.fstep{font-size:13px;font-weight:800;padding:7px 13px;border-radius:999px;background:#eef0f8;color:#7a81a8;border:1.5px solid #d9def2}
.fstep.active{background:#fff4e0;color:#8a4d00;border-color:#ffd9a0}
.fstep.done{background:#5233e0;color:#fff;border-color:#5233e0}
.farrow{color:#9aa2c9;font-weight:800}
.audionote{margin-top:10px;background:#ece8ff;border:1px solid #d5ccff;color:#3d25a8;border-radius:10px;padding:10px 13px;font-size:13.5px;font-weight:600}
.bar{height:11px;background:#e3e6f5;border-radius:99px;overflow:hidden;margin:12px 0 7px}
.bar i{display:block;height:100%;background:linear-gradient(90deg,#7c5cff,#ffb03a);width:0;transition:width .5s}
.status{font-size:14px;font-weight:700;color:#2b3170}
.dls{display:flex;gap:8px;flex-wrap:wrap;margin-top:13px}
.dls a{background:linear-gradient(140deg,#7c5cff,#5233e0);color:#fff;text-decoration:none;padding:10px 14px;border-radius:10px;font-size:14px;font-weight:800;display:inline-flex;align-items:center}
.dls a:hover{filter:brightness(1.08)}
.dls a.alt{background:#1b2145;color:#fff}.dls a.alt:hover{background:#2a3160}
pre{background:#f7f8ff;border:1px solid #dde1f2;border-radius:10px;padding:13px;white-space:pre-wrap;font-size:14px;line-height:1.6;max-height:180px;overflow:auto;color:#2b3170}
.del{background:none;color:#a11c14;width:auto;padding:5px 0;font-size:13px;margin:8px 0 0;box-shadow:none;font-weight:700;border:0;cursor:pointer;font-family:inherit}
.del:hover{text-decoration:underline}
.err{color:#a11c14;font-weight:700}
.transcript-box{margin-top:14px;border:1px solid #dde1f2;border-radius:12px;background:#fbfbff;overflow:hidden}
.thead{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding:11px 14px;background:#ece8ff;border-bottom:1px solid #dde1f2}
.thead b{color:#141a3d;font-size:14.5px}.thead span{color:#4c547e;font-size:12.5px}
.copybtn{width:auto;margin:0;padding:9px 15px;font-size:13.5px;border-radius:9px;background:#ffb03a;color:#231400;font-weight:800;cursor:pointer;border:0;font-family:inherit}
.copybtn:hover{background:#ffc266}
.tbody{max-height:320px;overflow:auto;padding:8px 14px}
.tseg{display:grid;grid-template-columns:86px 1fr;gap:12px;padding:8px 0;border-bottom:1px solid #e6e9f7;font-size:14.5px;line-height:1.6}
.tseg:last-child{border-bottom:0}
.tts{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;font-weight:700;color:#3d25a8;background:#ece8ff;border-radius:6px;padding:3px 7px;height:fit-content;text-align:center;white-space:nowrap}
section{padding:66px 0 8px}
.sec-head{text-align:center;max-width:700px;margin:0 auto 38px}
.sec-head .kicker{color:#5233e0;font-weight:800;font-size:12.5px;letter-spacing:1.6px;text-transform:uppercase}
.sec-head h2{font-size:35px;letter-spacing:-.8px;margin:10px 0;line-height:1.15;color:#141a3d}
.sec-head p{color:#4c547e;margin:0;font-size:16px}
.features{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.feature{background:#fff;border:1px solid #dde1f2;border-top:4px solid #7c5cff;border-radius:16px;padding:26px;box-shadow:0 10px 28px rgba(20,26,61,.07)}
.feature:nth-child(2n){border-top-color:#ffb03a}
.feature .icon{width:48px;height:48px;border-radius:12px;background:#ece8ff;color:#5233e0;display:flex;align-items:center;justify-content:center;margin-bottom:16px;font-weight:800;font-size:15px}
.feature:nth-child(2n) .icon{background:#fff0d6;color:#8a4d00}
.feature h3{margin:0 0 8px;font-size:17.5px;color:#141a3d}
.feature p{margin:0;color:#4c547e;font-size:14.5px}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.step{background:linear-gradient(160deg,#1b2145,#0d1126);color:#e7eaff;border-radius:16px;padding:28px}
.step .num{font-size:46px;font-weight:800;color:#ffb03a;line-height:1;margin-bottom:14px}
.step h3{margin:0 0 8px;font-size:17.5px;color:#fff}.step p{margin:0;color:#c3caef;font-size:14.5px}
.supported{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.supported div{background:#fff;border:1px solid #dde1f2;border-radius:14px;padding:20px;text-align:center}
.supported b{display:block;font-size:16px;margin-bottom:4px;color:#141a3d}
.supported span{color:#5a628c;font-size:13px}
.faq{max-width:820px;margin:0 auto}
.faq details{background:#fff;border:1px solid #dde1f2;border-radius:14px;padding:18px 22px;margin-bottom:12px}
.faq summary{font-weight:800;cursor:pointer;font-size:16px;list-style:none;color:#141a3d}
.faq summary::-webkit-details-marker{display:none}
.faq summary:after{content:"+";float:right;color:#5233e0;font-size:20px;line-height:1}
.faq details[open] summary:after{content:"-"}
.faq p{color:#4c547e;margin:12px 0 2px;font-size:15px}
.note{max-width:820px;margin:34px auto 0;color:#5a628c;font-size:13.5px;line-height:1.65;text-align:center}
footer{margin-top:72px;background:#0d1126;color:#c3caef;padding:46px 0 34px}
.foot{display:flex;justify-content:space-between;gap:28px;flex-wrap:wrap}
.foot p{max-width:430px;font-size:14px;margin:12px 0 0;color:#c3caef}
.foot-links{display:flex;gap:44px;font-size:14px}
.foot-links b{color:#fff;display:block;margin-bottom:10px}
.foot-links a{display:block;text-decoration:none;margin-bottom:8px;color:#c3caef}
.foot-links a:hover{color:#ffd166}
.copy{border-top:1px solid #2a3160;margin-top:32px;padding-top:20px;font-size:13px;color:#aeb6dd;display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap}
:focus{outline:3px solid #ffb03a;outline-offset:2px}
:focus-visible{outline:3px solid #ffb03a;outline-offset:2px}
@supports not (gap:1px){.dls a,.trust span,.fstep{margin:0 8px 8px 0}.row>*+*{margin-left:12px}}
img,video{max-width:100%}
html,body{overflow-x:hidden}
a,button,select,input{min-height:44px}
@media(max-width:900px){.features{grid-template-columns:repeat(2,1fr)}.supported{grid-template-columns:repeat(2,1fr)}}
@media(max-width:640px){.wrap{padding:0 16px}.nav-links a:not(.nav-cta){display:none}.logo{font-size:15px;white-space:nowrap}.logo small{font-size:9.5px}.nav-cta{white-space:nowrap;padding:9px 14px;font-size:13.5px}.hero{padding:44px 0 46px}.hero:before,.hero:after{display:none}h1{font-size:35px;letter-spacing:-.7px}h1 .hl2{white-space:normal}.sub{font-size:15.5px}.card{padding:18px;border-radius:16px}#drop{padding:30px 14px}.features,.steps{grid-template-columns:1fr}section{padding:48px 0 4px}.sec-head h2{font-size:27px}.fmt-group{grid-template-columns:1fr;gap:2px}label{min-width:100%}.tseg{grid-template-columns:76px 1fr;gap:9px}}
@media(max-width:400px){.nav-cta{display:none}.logo{font-size:14px}.logo small{display:none}.logo-mark{width:32px;height:32px}.nav{gap:8px}}
@media(max-width:360px){h1{font-size:30px}.wrap{padding:0 12px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*{transition:none!important}}
</style></head><body>
<header><div class="wrap nav"><a class="logo" href="#top"><span class="logo-mark">V</span><span>Video to Text Converter<small>Free - No Ads</small></span></a><nav class="nav-links"><a href="#features">Features</a><a href="#how">How It Works</a><a href="#uses">Uses</a><a href="#faq">FAQ</a><a class="nav-cta" href="#top">Convert Now</a></nav></div></header>
<div class="hero" id="top"><div class="wrap">
<span class="badge"><i></i> Free, unlimited files, no ads, no sign-up</span>
<h1>Video to <span class="hl">Text</span> Converter, Audio to Text in <span class="hl2">One Upload</span></h1>
<p class="sub">Upload any video, podcast or audio file. Convert video to text, audio to text, or video to audio MP3, and get a podcast transcript with timestamps in TXT, PDF, DOC and SRT. Hindi and 34 languages.</p>
<noscript><div style="max-width:880px;margin:0 auto 16px;padding:14px 18px;background:#fff3cd;border:1px solid #e6c65c;border-radius:12px;color:#5c4700;font-weight:600;text-align:left">Upload aur transcript ke liye JavaScript chahiye. Opera Mini ke proxy mode me file upload kaam nahi karega, Chrome, Firefox, Edge ya Opera browser me kholiye.</div></noscript>
<div class="card">
  <div id="drop"><b>Tap to browse video or audio files</b><div class="hint">or drag and drop here. Video, podcast and audio, every common format is welcome. Multiple files join one queue in this dashboard. Long videos are transcribed in chunks.</div></div>
  <input type="file" id="files" multiple accept="video/*,audio/*,.mp4,.mov,.mkv,.avi,.webm,.flv,.wmv,.3gp,.3g2,.ts,.m2ts,.mts,.mpg,.mpeg,.m4v,.ogv,.rm,.rmvb,.asf,.vob,.f4v,.mp3,.wav,.m4a,.aac,.ogg,.oga,.opus,.flac,.wma,.amr,.aiff,.aif,.caf,.mp2,.ac3,.dts,.mka,.weba" hidden>
  <div id="picked" class="hint"></div>
  <div class="row">
    <label>Language <select id="language"><option value="auto" selected>Auto detect (recommended)</option><optgroup label="Indian languages"><option value="hi">Hindi</option><option value="en">English</option><option value="gu">Gujarati</option><option value="mr">Marathi</option><option value="pa">Punjabi</option><option value="bn">Bengali</option><option value="ta">Tamil</option><option value="te">Telugu</option><option value="kn">Kannada</option><option value="ml">Malayalam</option><option value="ur">Urdu</option><option value="or">Odia</option><option value="as">Assamese</option><option value="ne">Nepali</option><option value="si">Sinhala</option><option value="sa">Sanskrit</option></optgroup><optgroup label="International languages"><option value="es">Spanish</option><option value="fr">French</option><option value="de">German</option><option value="pt">Portuguese</option><option value="it">Italian</option><option value="ar">Arabic</option><option value="ru">Russian</option><option value="ja">Japanese</option><option value="ko">Korean</option><option value="zh">Chinese</option><option value="id">Indonesian</option><option value="tr">Turkish</option><option value="nl">Dutch</option><option value="pl">Polish</option><option value="vi">Vietnamese</option><option value="th">Thai</option><option value="fa">Persian</option><option value="ps">Pashto</option></optgroup></select></label>
    <label>Accuracy <select id="model"><option value="tiny">Fast (tiny)</option><option value="base">Better (base, slower)</option></select></label>
  </div>
  <button id="go" disabled>Convert + Transcribe</button>
  <div class="trust"><span>Free</span><span>Unlimited files</span><span>No ads</span><span>34 languages, auto detect</span><span>TXT + PDF + DOCX + SRT</span><span>Podcast transcript with timestamps</span><span>Fast engine with free CPU fallback</span></div>
  <div class="formats">
    <div class="fmt-group"><b>Video formats</b><span>MP4, MOV, MKV, AVI, WEBM, FLV, WMV, 3GP, 3G2, TS, M2TS, MTS, MPG, MPEG, M4V, OGV, RM, RMVB, ASF, VOB, F4V</span></div>
    <div class="fmt-group"><b>Audio formats</b><span>MP3, WAV, M4A, AAC, OGG, OGA, OPUS, FLAC, WMA, AMR, AIFF, AIF, CAF, MP2, AC3, DTS, MKA, WEBA</span></div>
    <p class="fmt-note">Audio file upload karne par seedha transcript banega: TXT, PDF, DOCX aur SRT. Video upload karne par pehle MP3 / WAV audio ready hoga, phir transcript. Language Auto detect par rakhein ya apni language chunein. Accuracy audio ki clarity aur language par depend karti hai: tiny model kuch languages me kamzor hai, base model better hai lekin slow hai. Podcast upload karne par dashboard me har hisse ka timestamp [00:01:23] ke saath transcript dikhega aur Copy Transcript button se copy hoga. Speaker ke naam auto-detect nahi hote, isliye naam nahi dikhte. Agar server par fast engine (Groq) set hai to transcript GPU speed se banega aur dashboard me engine dikhega; fast engine ki free limit khatam ho jaye to wahi file apne aap free CPU engine se banegi, sirf time zyada lagega.</p>
  </div>
</div>
<div id="jobs"></div>
</div></div>
<section id="features"><div class="wrap"><div class="sec-head"><div class="kicker">Features</div><h2>One upload solves many problems</h2><p>Whether you want a transcript, only the audio, or text from a recording, it all happens in this one dashboard.</p></div><div class="features"><div class="feature"><div class="icon">V2T</div><h3>Video to Text</h3><p>Upload a lecture, reel, interview or class video and read the full transcript with a timestamp on every part.</p></div><div class="feature"><div class="icon">A2T</div><h3>Audio to Text</h3><p>Voice notes, recordings and songs with clear speech become readable text in TXT, PDF, DOC and SRT.</p></div><div class="feature"><div class="icon">MP3</div><h3>Video to Audio</h3><p>First the audio is ready as MP3 in four qualities plus WAV. Download it while the transcript is still being made.</p></div><div class="feature"><div class="icon">POD</div><h3>Podcast Transcript</h3><p>Podcast video or podcast audio gets a transcript with timestamps like [00:01:23], ready to copy or publish.</p></div><div class="feature"><div class="icon">34</div><h3>Hindi and 34 Languages</h3><p>Auto detect or choose Hindi, Gujarati, Marathi, English and 30 more languages before you convert.</p></div><div class="feature"><div class="icon">ALL</div><h3>Every Format, One Dashboard</h3><p>MP4, MOV, MKV, MP3, WAV, M4A and many more. Add many files together, they wait in one queue.</p></div></div></div></section>
<section id="how"><div class="wrap"><div class="sec-head"><div class="kicker">How It Works</div><h2>Convert in 3 simple steps</h2><p>No account and no software to install. It works in your phone or laptop browser.</p></div><div class="steps">
<div class="step"><div class="num">1</div><h3>Upload video or audio</h3><p>Tap the box or drag your file in. Podcast, lecture, reel, interview or voice note, any format with sound.</p></div>
<div class="step"><div class="num">2</div><h3>Audio ready first</h3><p>MP3 and WAV download buttons appear as soon as the audio is extracted, before the transcript finishes.</p></div>
<div class="step"><div class="num">3</div><h3>Transcript with timestamps</h3><p>Read it in the dashboard, copy it, or download TXT, PDF, DOC and SRT files.</p></div>
</div></div></section>
<section id="uses"><div class="wrap"><div class="sec-head"><div class="kicker">Who Uses It</div><h2>Made for everyday transcript work</h2><p>Students, creators, podcasters and professionals use it to turn speech into text they can search, edit and share.</p></div><div class="supported">
<div><b>Podcasters</b><span>Episode transcript with timestamps for show notes</span></div>
<div><b>Students</b><span>Lecture video to text for revision notes</span></div>
<div><b>Creators</b><span>Reel and video captions in SRT</span></div>
<div><b>Interviews</b><span>Recording to text in TXT, PDF or DOC</span></div>
<div><b>Meetings</b><span>Audio recording to readable text</span></div>
<div><b>Language Learners</b><span>Hindi and 34 languages with auto detect</span></div>
<div><b>Editors</b><span>Video to audio MP3 for editing</span></div>
<div><b>Researchers</b><span>Long audio transcribed in chunks with progress</span></div>
</div></div></section>
<section id="faq"><div class="wrap"><div class="sec-head"><div class="kicker">FAQ</div><h2>Common questions</h2></div><div class="faq"><details><summary>How do I convert video to text online for free?</summary><p>Upload your video file in the box above, keep Language on Auto detect or choose your language, then press Convert + Transcribe. The transcript appears in this dashboard with timestamps, and you can download it as TXT, PDF, DOC or SRT. It is free, with no ads and no sign-up.</p></details><details><summary>Can I convert audio to text with this tool?</summary><p>Yes. Upload an MP3, WAV, M4A or other audio file and it goes straight to transcript. You also get MP3 and WAV copies of the audio if you need them.</p></details><details><summary>How do I convert video to audio MP3?</summary><p>Upload the video and press Convert + Transcribe. Audio is made first, so MP3 320, 192, 128 and 64 kbps plus WAV download buttons appear before the transcript finishes.</p></details><details><summary>Does it make a podcast transcript with timestamps?</summary><p>Yes. Upload podcast video or podcast audio. Every part of the transcript shows its time, like [00:01:23], in the dashboard and in the TXT, PDF, DOC and SRT files. Speaker names are not detected, so no names are shown.</p></details><details><summary>Does Hindi speech to text work here?</summary><p>Yes, Hindi is supported along with Gujarati, Marathi, Punjabi, Bengali, Tamil, Telugu, English and more, 34 languages in total with auto detect. Accuracy depends on audio clarity: clear speech works best, and the Better accuracy option is slower but usually cleaner.</p></details><details><summary>Which file formats can I upload?</summary><p>Video: MP4, MOV, MKV, AVI, WEBM, FLV, WMV, 3GP, TS and more. Audio: MP3, WAV, M4A, AAC, OGG, OPUS, FLAC, WMA, AMR and more. If the file has sound, try it.</p></details></div>
<p class="note">Honest note: there is no limit inside this app. The only limits are the server it runs on: its disk space for uploads, its RAM, and CPU speed for transcription. On a small free server a long video can take a long time and files may be cleared when the server restarts. Download your audio and transcript when they are ready. Only upload content you own or have permission to use.</p>
</div></section>
<footer><div class="wrap"><div class="foot"><div><a class="logo" href="#top"><span class="logo-mark">V</span><span>Video to Text Converter</span></a><p>Free video to text, audio to text and video to audio converter with podcast transcript timestamps in TXT, PDF, DOC and SRT.</p></div>
<div class="foot-links"><div><b>Site</b><a href="#features">Features</a><a href="#how">How It Works</a><a href="#uses">Uses</a><a href="#faq">FAQ</a></div><div><b>Convert</b><a href="#top">Video to Text</a><a href="#top">Audio to Text</a><a href="#top">Video to Audio</a><a href="#top">Podcast Transcript</a></div></div></div>
<div class="copy"><span>Video to Text Converter</span><span>Free, unlimited, no ads. Only upload content you own or have permission for.</span></div></div></footer>
<script>
const drop=document.getElementById('drop'),input=document.getElementById('files'),
go=document.getElementById('go'),picked=document.getElementById('picked'),jobsEl=document.getElementById('jobs');
let chosen=[];
drop.onclick=()=>input.click();
input.onchange=()=>setFiles([...input.files]);
['dragover','dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.toggle('over',e==='dragover');if(e==='drop')setFiles([...ev.dataTransfer.files])}));
function setFiles(f){chosen=f;picked.textContent=f.length?f.map(x=>x.name+' ('+(x.size/1048576).toFixed(1)+' MB)').join(', '):'';go.disabled=!f.length}
go.onclick=async()=>{go.disabled=true;go.textContent='Uploading...';
 const fd=new FormData();chosen.forEach(f=>fd.append('files',f));
 fd.append('language',document.getElementById('language').value);
 fd.append('model',document.getElementById('model').value);
 try{const r=await fetch('/api/jobs',{method:'POST',body:fd});const d=await r.json();
  if(!r.ok)alert(d.error||'Upload failed');}catch(e){alert('Upload failed: '+e)}
 go.textContent='Convert + Transcribe';chosen=[];input.value='';picked.textContent='';refresh()};
const langNames={hi:'Hindi',en:'English',gu:'Gujarati',mr:'Marathi',pa:'Punjabi',bn:'Bengali',ta:'Tamil',te:'Telugu',kn:'Kannada',ml:'Malayalam',ur:'Urdu',or:'Odia',as:'Assamese',ne:'Nepali',si:'Sinhala',sa:'Sanskrit',es:'Spanish',fr:'French',de:'German',pt:'Portuguese',it:'Italian',ar:'Arabic',ru:'Russian',ja:'Japanese',ko:'Korean',zh:'Chinese',id:'Indonesian',tr:'Turkish',nl:'Dutch',pl:'Polish',vi:'Vietnamese',th:'Thai',fa:'Persian',ps:'Pashto'};
const labels={'mp3-320':'MP3 320 kbps','mp3-192':'MP3 192 kbps','mp3-128':'MP3 128 kbps','mp3-64':'MP3 64 kbps','wav':'WAV','txt':'Transcript TXT','srt':'Transcript SRT','pdf':'Transcript PDF','docx':'Transcript DOCX (DOC)'};
function esc(s){return (s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}

let lastJobs={};
function fmtTs(s){s=Math.max(0,Math.floor(s||0));const h=String(Math.floor(s/3600)).padStart(2,'0'),m=String(Math.floor(s%3600/60)).padStart(2,'0'),x=String(s%60).padStart(2,'0');return '['+h+':'+m+':'+x+']'}
function transcriptBox(j){const segs=j.segments||[];if(!segs.length)return j.preview?'<pre>'+esc(j.preview)+'</pre>':'';
 const rows=segs.map(sg=>'<div class="tseg"><span class="tts">'+fmtTs(sg.start)+'</span><span>'+esc(sg.text)+'</span></div>').join('');
 const more=j.segments_truncated?'<div class="thead"><span>Preview me pehle 500 hisse dikh rahe hain. Pura transcript TXT / PDF / DOCX download me hai.</span></div>':'';
 return '<div class="transcript-box"><div class="thead"><b>Transcript with timestamps</b><span>Podcast / video / audio, har hisse ka time</span><button class="copybtn" onclick="copyTranscript(\''+j.id+'\',this)">Copy Transcript</button></div><div class="tbody">'+rows+'</div>'+more+'</div>'}
async function copyTranscript(id,btn){const j=lastJobs[id]||{};const segs=j.segments||[];
 let text=segs.length?segs.map(sg=>fmtTs(sg.start)+' '+sg.text).join('\n'):(j.preview||'');
 if(j.segments_truncated&&j.outputs&&j.outputs.txt){try{text=await (await fetch('/api/jobs/'+id+'/download/txt')).text()}catch(e){}}
 try{await navigator.clipboard.writeText(text)}catch(e){const ta=document.createElement('textarea');ta.value=text;document.body.appendChild(ta);ta.select();document.execCommand('copy');ta.remove()}
 if(btn){const old=btn.textContent;btn.textContent='Copied';setTimeout(()=>btn.textContent=old,1800)}}
async function refresh(){try{const d=await (await fetch('/api/jobs')).json();
 lastJobs={};d.jobs.forEach(j=>lastJobs[j.id]=j);jobsEl.innerHTML=d.jobs.map(j=>{const o=j.outputs||{};const audioReady=!!(o.wav||o['mp3-320']||o['mp3-192']||o['mp3-128']||o['mp3-64']);const trReady=!!(o.txt||o.srt||o.pdf||o.docx);const isAudio=/\.(mp3|wav|m4a|aac|ogg|oga|opus|flac|wma|amr|aiff|aif|caf|mp2|ac3|dts|mka|weba)$/i.test(j.filename||'');return `<div class="job"><h3>${esc(j.filename)}</h3>
 <div class="meta">${(j.size/1048576).toFixed(1)} MB${j.duration?' · '+Math.round(j.duration/60)+' min':''} · ${j.model} · ${j.language}${j.engine?' · engine: '+(j.engine==='groq'?'Fast engine (Groq)':'Free CPU engine'):''}${j.detected_language?' · detected language: '+(langNames[j.detected_language]||j.detected_language):''}</div>
 <div class="flowsteps"><span class="fstep done">1. Uploaded</span><span class="farrow">&#8250;</span><span class="fstep ${audioReady?'done':(j.status==='error'?'':'active')}">2. Audio ready</span><span class="farrow">&#8250;</span><span class="fstep ${trReady?'done':(audioReady&&j.status!=='error'?'active':'')}">3. Transcript ready</span></div>
 ${audioReady&&!trReady?`<div class="audionote">${isAudio?'Audio file mila. Seedha transcript ban raha hai: TXT, PDF, DOCX aur SRT. MP3 / WAV bhi abhi download kar sakte hain.':'Audio is ready. You can download MP3 / WAV now, the transcript (TXT, PDF, DOCX, SRT) is still being made below.'}</div>`:''}
 <div class="bar"><i style="width:${j.progress||0}%"></i></div>
 <div class="status">${esc(j.status)}${j.status!=='done'&&j.status!=='error'?' · '+(j.progress||0)+'%':''}</div>
 ${j.error?`<div class="err">${esc(j.error)}</div>`:''}
 <div class="dls">${Object.keys(labels).filter(k=>j.outputs&&j.outputs[k]).map(k=>`<a class="${['txt','srt','pdf','docx'].includes(k)?'':'alt'}" href="/api/jobs/${j.id}/download/${k}">${labels[k]}</a>`).join('')}</div>
 ${transcriptBox(j)}
 <button class="del" onclick="delJob('${j.id}')">Delete</button></div>`}).join('');
}catch(e){}}
async function delJob(id){await fetch('/api/jobs/'+id,{method:'DELETE'});refresh()}
refresh();setInterval(refresh,2500);
</script></body></html>"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    app.run(host="0.0.0.0", port=port)
