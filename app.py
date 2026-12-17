#!/usr/bin/env python3
"""
Video to Audio + Transcript
Upload any video (or audio) file -> MP3/WAV audio + TXT/SRT transcript.
Transcription runs locally with faster-whisper (tiny/base, CPU). No API key,
no ads, no paywall, no in-app file/count limits. Files are processed one by
one from a queue; long files are transcribed in 10-minute chunks with
progress. The only real limits are the server's disk, RAM and CPU speed.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time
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

CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "600"))  # 10-minute chunks
MODELS = ("tiny", "base")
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

        # 16 kHz mono WAV for Whisper, split into chunks for long files
        mono = outdir / "_mono16k.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
             "-ac", "1", "-ar", "16000", str(mono)])
        chunk_dir = outdir / "_chunks"
        chunk_dir.mkdir(exist_ok=True)
        run(["ffmpeg", "-y", "-v", "error", "-i", str(mono),
             "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
             "-c", "copy", str(chunk_dir / "chunk-%05d.wav")])
        chunks = sorted(chunk_dir.glob("chunk-*.wav")) or [mono]
        total_chunks = len(chunks)
        set_job(job_id, chunks_total=total_chunks, chunks_done=0)

        model = get_model(job["model"])
        language = LANGUAGES.get(job["language"])
        segments_all = []   # (start, end, text)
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
                    segments_total=len(segments_all))
            set_job(job_id, chunks_done=done,
                    progress=10 + int(88 * done / total_chunks),
                    status=f"transcribing chunk {done}/{total_chunks}")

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
        mono.unlink(missing_ok=True)
        shutil.rmtree(chunk_dir, ignore_errors=True)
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
    return jsonify(ok=True, ffmpeg=bool(shutil.which("ffmpeg")),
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
            "progress", "outputs", "duration", "chunks_total",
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
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#0c3f3a">
<title>Video to Audio + Transcript - Free, Unlimited</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#f6f8fc;color:#14213d}
header{background:#fff;border-bottom:1px solid #e3e9f4;padding:14px 20px;font-weight:800;font-size:20px}
header span{color:#2563eb}
main{max-width:860px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:30px;margin:10px 0 6px}.sub{color:#5b6b82;margin:0 0 20px}
.card{background:#fff;border:1px solid #e3e9f4;border-radius:16px;padding:20px;box-shadow:0 4px 20px rgba(20,33,61,.05)}
#drop{border:2px dashed #b9c8e2;border-radius:14px;padding:34px 16px;text-align:center;cursor:pointer;background:#fbfdff}
#drop.over{border-color:#2563eb;background:#eff5ff}
#drop b{font-size:18px}.hint{color:#5b6b82;font-size:14px;margin-top:6px}
.row{display:flex;gap:12px;flex-wrap:wrap;margin-top:16px}
label{font-size:14px;font-weight:600;color:#33415c;display:flex;flex-direction:column;gap:6px;flex:1;min-width:150px}
select{padding:11px;border:1px solid #ccd6e8;border-radius:10px;font-size:16px;background:#fff}
button{background:#2563eb;color:#fff;border:0;border-radius:12px;padding:14px 22px;font-size:17px;font-weight:700;cursor:pointer;width:100%;margin-top:16px}
button:disabled{background:#9db8e8}
.trust{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.trust span{background:#eef4ff;color:#1d4ed8;border-radius:999px;padding:5px 12px;font-size:13px;font-weight:600}
.job{background:#fff;border:1px solid #e3e9f4;border-radius:14px;padding:16px;margin-top:14px}
.job h3{margin:0 0 4px;font-size:16px;word-break:break-all}
.meta{color:#5b6b82;font-size:13px}
.bar{height:10px;background:#e8eef8;border-radius:99px;overflow:hidden;margin:10px 0 6px}
.bar i{display:block;height:100%;background:#2563eb;width:0;transition:width .5s}
.status{font-size:14px;font-weight:600}
.dls{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.dls a{background:#14213d;color:#fff;text-decoration:none;padding:10px 14px;border-radius:10px;font-size:14px;font-weight:600}
.dls a.alt{background:#eef4ff;color:#1d4ed8}
pre{background:#f6f8fc;border-radius:10px;padding:12px;white-space:pre-wrap;font-size:14px;max-height:180px;overflow:auto}
.del{background:none;color:#b91c1c;width:auto;padding:4px 0;font-size:13px;margin:0}
.err{color:#b91c1c;font-weight:600}
.note{color:#5b6b82;font-size:13px;margin-top:18px;line-height:1.5}
@media(max-width:560px){h1{font-size:24px}.card{padding:16px}}

.formats{margin-top:18px;border-top:1px solid #dde9e3;padding-top:16px;display:grid;gap:10px}
.fmt-group{display:grid;grid-template-columns:118px 1fr;gap:10px;font-size:13.5px;line-height:1.6}
.fmt-group b{color:#0c3f3a}
.fmt-group span{color:#3d5a55;word-break:break-word}
.fmt-note{margin:2px 0 0;color:#46645e;font-size:13.5px;line-height:1.6}
@media(max-width:560px){.fmt-group{grid-template-columns:1fr;gap:2px}}

.flowsteps{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:14px 0 4px}
.fstep{font-size:13px;font-weight:800;padding:7px 13px;border-radius:999px;background:#eef3f0;color:#7d968e;border:1.5px solid #d8e4de}
.fstep.active{background:#fdf3dd;color:#7a5200;border-color:#ecd9a8}
.fstep.done{background:#0c3f3a;color:#fff;border-color:#0c3f3a}
.farrow{color:#9db8ae;font-weight:800}
.audionote{margin-top:10px;background:#e7f3ec;border:1px solid #bcdcc8;color:#14532d;border-radius:10px;padding:10px 13px;font-size:13.5px;font-weight:600}

.transcript-box{margin-top:14px;border:1px solid #dde9e3;border-radius:12px;background:#f7faf8;overflow:hidden}
.thead{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding:11px 14px;background:#e9f3ee;border-bottom:1px solid #dde9e3}
.thead b{color:#0c3f3a;font-size:14.5px}
.thead span{color:#46645e;font-size:12.5px}
.copybtn{width:auto;margin:0;padding:9px 15px;font-size:13.5px;border-radius:9px;background:#0c3f3a;color:#fff;font-weight:800;cursor:pointer;border:0;box-shadow:none}
.copybtn:hover{background:#0e554d}
.tbody{max-height:320px;overflow:auto;padding:8px 14px}
.tseg{display:grid;grid-template-columns:86px 1fr;gap:12px;padding:8px 0;border-bottom:1px solid #e4ede8;font-size:14.5px;line-height:1.6}
.tseg:last-child{border-bottom:0}
.tts{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;font-weight:700;color:#0a6b5e;background:#e0efe7;border-radius:6px;padding:3px 7px;height:fit-content;text-align:center;white-space:nowrap}
@media(max-width:560px){.tseg{grid-template-columns:76px 1fr;gap:9px}}

/* Browser compat fallbacks */
:focus{outline:3px solid #d9a441;outline-offset:2px}
html,body{overflow-x:hidden}
a,button,select,input{min-height:44px}
img,video,iframe{max-width:100%}
@supports not (aspect-ratio:16/9){img,video,iframe{height:auto}}
</style></head><body>
<header>Video<span>ToText</span></header>
<main>
<h1>Video to Audio + Transcript</h1>
<p class="sub">Upload any video or audio file, in any format, podcast video or podcast audio bhi chalega. Get MP3 / WAV audio and a transcript with timestamps in TXT, PDF, DOCX (DOC) and SRT. Free and unlimited, no ads, no sign-up.</p>
<div class="card">
  <div id="drop"><b>Tap to browse video or audio files</b><div class="hint">or drag and drop here. Every common video and audio format is welcome. Multiple files join one queue in this dashboard. Long videos are transcribed in chunks.</div></div>
  <input type="file" id="files" multiple accept="video/*,audio/*,.mp4,.mov,.mkv,.avi,.webm,.flv,.wmv,.3gp,.3g2,.ts,.m2ts,.mts,.mpg,.mpeg,.m4v,.ogv,.rm,.rmvb,.asf,.vob,.f4v,.mp3,.wav,.m4a,.aac,.ogg,.oga,.opus,.flac,.wma,.amr,.aiff,.aif,.caf,.mp2,.ac3,.dts,.mka,.weba" hidden>
  <div id="picked" class="hint"></div>
  <div class="row">
    <label>Language
      <select id="language"><option value="auto" selected>Auto detect (recommended)</option><optgroup label="Indian languages"><option value="hi">Hindi</option><option value="en">English</option><option value="gu">Gujarati</option><option value="mr">Marathi</option><option value="pa">Punjabi</option><option value="bn">Bengali</option><option value="ta">Tamil</option><option value="te">Telugu</option><option value="kn">Kannada</option><option value="ml">Malayalam</option><option value="ur">Urdu</option><option value="or">Odia</option><option value="as">Assamese</option><option value="ne">Nepali</option><option value="si">Sinhala</option><option value="sa">Sanskrit</option></optgroup><optgroup label="International languages"><option value="es">Spanish</option><option value="fr">French</option><option value="de">German</option><option value="pt">Portuguese</option><option value="it">Italian</option><option value="ar">Arabic</option><option value="ru">Russian</option><option value="ja">Japanese</option><option value="ko">Korean</option><option value="zh">Chinese</option><option value="id">Indonesian</option><option value="tr">Turkish</option><option value="nl">Dutch</option><option value="pl">Polish</option><option value="vi">Vietnamese</option><option value="th">Thai</option><option value="fa">Persian</option><option value="ps">Pashto</option></optgroup></select></label>
    <label>Accuracy
      <select id="model"><option value="tiny">Fast (tiny)</option><option value="base">Better (base, slower)</option></select></label>
  </div>
  <button id="go" disabled>Convert + Transcribe</button>
  <div class="trust"><span>Free</span><span>Unlimited files</span><span>No ads</span><span>34 languages, auto detect</span><span>TXT + PDF + DOCX + SRT</span><span>Podcast transcript with timestamps</span></div>
  <div class="formats">
    <div class="fmt-group"><b>Video formats</b><span>MP4, MOV, MKV, AVI, WEBM, FLV, WMV, 3GP, 3G2, TS, M2TS, MTS, MPG, MPEG, M4V, OGV, RM, RMVB, ASF, VOB, F4V</span></div>
    <div class="fmt-group"><b>Audio formats</b><span>MP3, WAV, M4A, AAC, OGG, OGA, OPUS, FLAC, WMA, AMR, AIFF, AIF, CAF, MP2, AC3, DTS, MKA, WEBA</span></div>
    <p class="fmt-note">Any other video or audio format also works if the file has sound. Audio file upload karne par seedha transcript banega: TXT, PDF, DOCX aur SRT. Language Auto detect par rakhein ya apni language chunein. Accuracy audio ki clarity aur language par depend karti hai: tiny model kuch languages me kamzor hai, base model better hai lekin slow hai. Add many files together, they wait in one queue in this dashboard. Podcast upload karne par dashboard me har hisse ka timestamp [00:01:23] ke saath transcript dikhega aur Copy Transcript button se copy hoga. Speaker ke naam auto-detect nahi hote, isliye naam nahi dikhte.</p>
  </div>
</div>
<div id="jobs"></div>
<p class="note">Honest note: there is no limit inside this app. The only limits are the server it runs on: its disk space for uploads, its RAM, and CPU speed for transcription. On a small free server a long video can take a long time and files may be cleared when the server restarts. Download your audio and transcript when they are ready. Only upload content you own or have permission to use.</p>
</main>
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
 <div class="meta">${(j.size/1048576).toFixed(1)} MB${j.duration?' · '+Math.round(j.duration/60)+' min':''} · ${j.model} · ${j.language}${j.detected_language?' · detected language: '+(langNames[j.detected_language]||j.detected_language):''}</div>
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
