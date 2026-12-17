# Video to Text Converter

Free video to text, audio to text and video to audio converter. Upload video, podcast or audio in any format and get a transcript with timestamps in TXT, PDF, DOCX (DOC) and SRT, plus MP3/WAV audio. Hindi and 34 languages with auto detect. Live: https://video-to-audio-transcript-rajan.netlify.app/

Upload any video or audio file (MP4, MOV, MKV, AVI, WEBM, FLV, WMV, 3GP, TS and more; MP3, WAV, M4A, AAC, OGG, OPUS, FLAC, WMA, AMR and more) and get:

- **Audio**: MP3 in 320 / 192 / 128 / 64 kbps, plus full-quality WAV
- **Transcript**: TXT, PDF, DOCX (DOC, opens in Word / Google Docs) and SRT, all with timestamps. Podcast video or podcast audio works too: the dashboard shows the transcript with a timestamp on every segment, like [00:01:23], with a Copy Transcript button. Speaker names are not detected, so none are shown. Audio files go straight to transcript in the same dashboard: upload, audio ready (MP3/WAV downloadable), then transcript ready.
- **Languages**: Auto detect plus 34 languages including Hindi, Gujarati, Marathi, English
- **Free and unlimited**: no ads, no sign-up, no paywall, no in-app file
  count or size limit. Multiple files join a queue and are processed one
  by one. Long videos are transcribed in 10-minute chunks with progress.

## Transcription engines: fast (Groq) with free CPU fallback

1. **Fast engine (Groq), optional:** set the `GROQ_API_KEY` environment
   variable on the server (for example in Render: service, Environment,
   Add Environment Variable, name `GROQ_API_KEY`). Audio is split into
   9-minute 64 kbps MP3 chunks (about 4.3 MB each, under the 24 MB
   upload cap) and sent to Groq's Whisper API
   (`whisper-large-v3-turbo`, segment timestamps), which runs on GPUs,
   so long files finish far faster than on a free CPU. One retry is
   made on rate-limit/server errors. Note: when the key is set, the
   audio chunks are sent to Groq for transcription, and Groq's free
   tier has its own rate limits. The key is read from the environment
   only; never put it in code or commit it to the repo.
2. **Free CPU engine, always available:** local
   [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (tiny or
   base model, CPU, int8), no API key and no per-minute cost. It is
   used when no key is set, and automatically as a fallback if Groq
   fails or its limit is hit, so a job still completes, just slower.
   The model downloads once on first use (tiny about 75 MB, base about
   145 MB).

The dashboard and the job API (`engine` field) show which engine ran:
`groq` (Fast engine) or `cpu` (Free CPU engine). `/api/health` reports
`fast_engine: true/false` (whether a key is configured, never the key).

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
- With the Groq fast engine set, speed is GPU-class, but the free tier
  rate limit decides how much audio can go through quickly; past the
  limit, jobs fall back to the CPU engine below automatically.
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

Flask web app. ffmpeg extracts WAV/MP3 audio and a 16 kHz mono copy.
If `GROQ_API_KEY` is set, 9-minute 64 kbps MP3 chunks go to Groq's
Whisper API (stdlib `urllib` multipart, no extra dependency); on any
failure or limit the same file is transcribed locally by faster-whisper
in 10-minute chunks. Either way, segment timestamps are offset back to
the full timeline for the TXT, SRT, PDF and DOCX. The PDF embeds Noto
Sans and Noto Sans Devanagari so Hindi text renders correctly. One
worker processes the queue sequentially so small servers do not run out
of RAM. Progress and the engine name are shown live on the page.
