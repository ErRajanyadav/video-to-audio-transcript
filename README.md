# Video to Audio + Transcript

Upload any video or audio file (MP4, MOV, MKV, AVI, WEBM, FLV, WMV, 3GP, TS and more; MP3, WAV, M4A, AAC, OGG, OPUS, FLAC, WMA, AMR and more) and get:

- **Audio**: MP3 in 320 / 192 / 128 / 64 kbps, plus full-quality WAV
- **Transcript**: TXT, PDF, DOCX (DOC, opens in Word / Google Docs) and SRT, all with timestamps. Podcast video or podcast audio works too: the dashboard shows the transcript with a timestamp on every segment, like [00:01:23], with a Copy Transcript button. Speaker names are not detected, so none are shown. Audio files go straight to transcript in the same dashboard: upload, audio ready (MP3/WAV downloadable), then transcript ready.
- **Languages**: Auto detect, Hindi, English (Whisper supports many more)
- **Free and unlimited**: no ads, no sign-up, no paywall, no in-app file
  count or size limit. Multiple files join a queue and are processed one
  by one. Long videos are transcribed in 10-minute chunks with progress.

Transcription runs locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (tiny or base
model, CPU, int8). No API key and no per-minute cost. The model downloads
once on first use (tiny about 75 MB, base about 145 MB).

## Run on your laptop (best speed and no server limits)

You need Python 3.10+ and ffmpeg installed.

Windows: double-click `run.bat`, then open http://localhost:5001

Mac / Linux:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
# open http://localhost:5001
```

## Run with Docker / deploy free

```bash
docker build -t video-to-audio-transcript .
docker run -p 5001:5001 video-to-audio-transcript
```

A `render.yaml` is included for Render's free Docker web service.

## Honest limits (server only, not the app)

- The app itself has **no limit** on file size, file count or minutes.
  The real limits are the machine it runs on: disk space for uploads and
  outputs, RAM, and CPU speed.
- On a small free server (about 512 MB RAM, shared CPU): use the **tiny**
  model. The base model may run out of memory. Transcription can be
  slower than real time, so a 1-hour video may take 1 hour or more.
  Free servers also sleep when idle and their disk is wiped on restart,
  so download results promptly. Very large uploads may fail if the
  server disk fills.
- On a normal laptop: tiny transcribes roughly 2-5x faster than real
  time, base is slower but more accurate, especially for Hindi.
- Accuracy depends on audio clarity. Background music, overlapping
  speakers and heavy accents reduce accuracy. Tiny is fastest and least
  accurate; base is the better default when the machine can handle it.
- Files are stored on the server until you press Delete. Only upload
  content you own or have permission to use.

## How it works

Flask web app. ffmpeg extracts WAV/MP3 audio and a 16 kHz mono copy,
split into 10-minute chunks. faster-whisper transcribes each chunk and
timestamps are offset back to the full timeline for the SRT, PDF and DOCX. The PDF embeds Noto Sans and Noto Sans Devanagari so Hindi text renders correctly. One worker
processes the queue sequentially so small servers do not run out of RAM.
Progress is shown live on the page.
