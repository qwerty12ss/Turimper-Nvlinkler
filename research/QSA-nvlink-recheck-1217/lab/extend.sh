#!/bin/bash
set -euo pipefail
umask 077
cd "$N"
test "${N##*/}" = tp2-qnv2-1217 && test ! -f STOP
bash lab.sh -B "$R/lab/long.py"
