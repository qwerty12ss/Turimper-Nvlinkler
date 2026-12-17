#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
sha256sum bench21.py install.py lexicon21.py lexicon21.u8 fixtures21.py patch21.py selftest21.py \
  ../witness/span/{install.py,tree20.so} ../../draftmath/{distribution.py,p13/{stage13.py,p13.py,libp13.so,librefresh13.so},alias14/{alias14.py,libalias14.so}} >sources.sha256
sha256sum -c sources.sha256
python3 -B patch21.py
