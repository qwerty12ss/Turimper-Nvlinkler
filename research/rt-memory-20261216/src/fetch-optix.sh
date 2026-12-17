#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
mkdir -p local
cd local
curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/libnvidia-gl-580_580.178.04-1ubuntu1_amd64.deb" -o gl.deb
curl -fsSL "https://codeload.github.com/NVIDIA/optix-dev/tar.gz/refs/tags/v9.0.0" -o headers.tar.gz
sha256sum -c <<'END'
e144987000bfbe56919057ed93e5c2e438af6d87b2c0cb606e59f67ee54babc1  gl.deb
069a5860040ea611e7eb6317f8e3bb0f0d54a5acac744568f7290d7cb8711c05  headers.tar.gz
END
dpkg-deb --fsys-tarfile gl.deb |tar -xf - --strip-components=4 --wildcards './usr/lib/x86_64-linux-gnu/libnvoptix.so*'
tar -xzf headers.tar.gz
