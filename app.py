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
LANGUAGES = {"auto": None, "hi": "hi", "en": "en"}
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
            set_job(job_id, chunks_done=done,
                    progress=10 + int(88 * done / total_chunks),
                    status=f"transcribing chunk {done}/{total_chunks}")

        txt = outdir / f"{stem}-transcript.txt"
        txt.write_text("\n".join(t for _, _, t in segments_all) + "\n",
                       encoding="utf-8")
        srt = outdir / f"{stem}-transcript.srt"
        with srt.open("w", encoding="utf-8") as f:
            for n, (a, b, t) in enumerate(segments_all, 1):
                f.write(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n")
        outputs["txt"] = txt.name
        outputs["srt"] = srt.name

        # clean intermediates, keep only downloadable outputs + original
        mono.unlink(missing_ok=True)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        set_job(job_id, status="done", progress=100, outputs=outputs,
                detected_language=detected,
                preview="\n".join(t for _, _, t in segments_all)[:2000],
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
    return {k: job.get(k) for k in
            ("id", "filename", "size", "model", "language", "status",
             "progress", "outputs", "duration", "chunks_total",
             "chunks_done", "detected_language", "preview", "error")}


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
<meta name="viewport" content="width=device-width, initial-scale=1">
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
</style></head><body>
<header>Video<span>ToText</span></header>
<main>
<h1>Video to Audio + Transcript</h1>
<p class="sub">Upload any video file. Get MP3 / WAV audio and a TXT + SRT transcript. Free and unlimited, no ads, no sign-up.</p>
<div class="card">
  <div id="drop"><b>Tap to choose video files</b><div class="hint">or drag and drop here. Multiple files welcome, they join the queue. Long videos are transcribed in chunks.</div></div>
  <input type="file" id="files" multiple accept="video/*,audio/*,.mkv,.mov,.webm,.m4a,.mp3,.wav" hidden>
  <div id="picked" class="hint"></div>
  <div class="row">
    <label>Language
      <select id="language"><option value="auto">Auto detect</option><option value="hi">Hindi</option><option value="en">English</option></select></label>
    <label>Accuracy
      <select id="model"><option value="tiny">Fast (tiny)</option><option value="base">Better (base, slower)</option></select></label>
  </div>
  <button id="go" disabled>Convert + Transcribe</button>
  <div class="trust"><span>Free</span><span>Unlimited files</span><span>No ads</span><span>Hindi + English</span><span>TXT + SRT</span></div>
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
const labels={'mp3-320':'MP3 320 kbps','mp3-192':'MP3 192 kbps','mp3-128':'MP3 128 kbps','mp3-64':'MP3 64 kbps','wav':'WAV','txt':'Transcript TXT','srt':'Transcript SRT'};
function esc(s){return (s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function refresh(){try{const d=await (await fetch('/api/jobs')).json();
 jobsEl.innerHTML=d.jobs.map(j=>`<div class="job"><h3>${esc(j.filename)}</h3>
 <div class="meta">${(j.size/1048576).toFixed(1)} MB${j.duration?' · '+Math.round(j.duration/60)+' min':''} · ${j.model} · ${j.language}${j.detected_language?' · detected: '+j.detected_language:''}</div>
 <div class="bar"><i style="width:${j.progress||0}%"></i></div>
 <div class="status">${esc(j.status)}${j.status!=='done'&&j.status!=='error'?' · '+(j.progress||0)+'%':''}</div>
 ${j.error?`<div class="err">${esc(j.error)}</div>`:''}
 <div class="dls">${Object.keys(labels).filter(k=>j.outputs&&j.outputs[k]).map(k=>`<a class="${k==='txt'||k==='srt'?'':'alt'}" href="/api/jobs/${j.id}/download/${k}">${labels[k]}</a>`).join('')}</div>
 ${j.preview?`<pre>${esc(j.preview)}</pre>`:''}
 <button class="del" onclick="delJob('${j.id}')">Delete</button></div>`).join('');
}catch(e){}}
async function delJob(id){await fetch('/api/jobs/'+id,{method:'DELETE'});refresh()}
refresh();setInterval(refresh,2500);
</script></body></html>"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    app.run(host="0.0.0.0", port=port)
