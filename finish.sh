#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec caffeinate -i .venv/bin/python -u finish.py "$@"
