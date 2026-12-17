#!/bin/bash
set -eu
cd "$(dirname "$0")"/../local
for p in cuda-cupti-13-0 cuda-cupti-dev-13-0; do
  curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/${p}_13.0.85-1_amd64.deb" -o "$p.deb"
done
sha256sum -c <<'END'
9aed978b1a218973e65434cca49698ba5d3ecb1881200bb0764e6021a84ee1f5  cuda-cupti-13-0.deb
a87387a285424391802b4aa1310eaf4f9b2b2696df1110523a3435b792988868  cuda-cupti-dev-13-0.deb
END
for p in cuda-cupti-13-0 cuda-cupti-dev-13-0; do dpkg-deb -x "$p.deb" cupti; done
