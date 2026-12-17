#!/bin/bash
set -euo pipefail
umask 077
python3 -B "$(dirname "$0")"/install.py "$@"
