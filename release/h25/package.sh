#!/usr/bin/env bash
# Build the ELF from the public tree and the matching binary kernel pack.
set -euo pipefail
export LC_ALL=C
cd -- "$(dirname -- "$0")"
out=${1:?Specify a new output directory}
mkdir -p "$out"
out=$(realpath "$out")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/root/mixed75/engine"
cp -r snapshot "$tmp/root/"
if [[ -n ${2:-} ]]; then
 (cd "$(dirname "$2")" && sha256sum --check "$(basename "$2").sha256")
 tar -xzf "$2" -C "$tmp/root"
fi
cp h25 runtime.py startup.py base.json original.json snapshot.sha256 ../../{target.sha256,draft.sha256,LICENSE.vllm,SOURCES.md,mixed75/kernels/SEPPiA-LICENSE} "$tmp/root/"
cp ../../mixed75/{extract.py,repack.py,mask30.json,packs.json,experts.sha256} "$tmp/root/mixed75/"
cp ../../mixed75/engine/radix.py "$tmp/root/mixed75/engine/"
cp launcher.c "$tmp"
cd "$tmp/root"
sha256sum --quiet -c snapshot.sha256
find snapshot -type f | sort |diff - <(cut -c67- snapshot.sha256)
tarball() {
 tar --mode='u+rwX,go-rwx' --owner=0 --group=0 --numeric-owner --mtime='@0' --sort=name -cf - "$@" | gzip -n -9
}
find snapshot -type f -name '*.so' |sort > ../libs
tarball -T ../libs > "$out/sm75-h25-kernels.tar.gz"
find . -type f -print0 |sort -z|xargs -0 sha256sum > ../sums
mv ../sums SHA256SUMS
tarball . > ../payload.tar.gz
cd ..
cc -std=c11 -O2 -Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now,-z,noexecstack \
  "-DDIGEST=\"$(sha256sum payload.tar.gz |cut -d' ' -f1)\"" launcher.c -o "$out/turimper-h25-linux-x86_64"
cd "$out"
for file in turimper-h25-linux-x86_64 sm75-h25-kernels.tar.gz; do sha256sum "$file" > "$file.sha256"; done
