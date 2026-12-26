#!/bin/bash
# Double-click me to open Rubato.
cd "$(dirname "$0")"
source ~/.venvs/rubato/bin/activate
python -m rubato.app
