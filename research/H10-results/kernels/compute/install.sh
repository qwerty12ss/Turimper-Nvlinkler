#!/bin/bash
set -euo pipefail
umask 077
exec python3 -B "$(dirname "$0")/install.py" "$@"
