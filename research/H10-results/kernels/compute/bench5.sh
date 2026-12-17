#!/bin/bash
source "$(dirname "$0")/runtime.sh"
exec python -Bu bench5.py "$@"
