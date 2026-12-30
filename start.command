#!/bin/bash
set -e
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Install Python 3.11 or 3.12 from https://www.python.org/downloads/macos/"
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
fi
if [ ! -f .venv/.studio-installed ] || [ requirements.txt -nt .venv/.studio-installed ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.studio-installed
fi
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
