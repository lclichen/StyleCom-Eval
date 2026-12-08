#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python bg_quality_eval.py "$@"
