#!/bin/bash
set -euo pipefail
export E="$Z" eng="$Z"
cd "$Z"
exec bash lab.sh -B "$X18/$1.py" "${@:2}"
