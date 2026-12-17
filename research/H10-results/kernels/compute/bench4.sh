#!/bin/bash
source "$(dirname "$0")/runtime.sh"
exec python -Bu bench4.py "$@"
