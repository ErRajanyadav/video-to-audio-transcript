#!/bin/sh
exec gunicorn app:app --workers 1 --threads 4 --timeout 0 --bind 0.0.0.0:${PORT:-5001}
