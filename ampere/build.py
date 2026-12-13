"""Build an isolated SM86 vLLM overlay from the pinned weicj installation."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

from prepare import patch_files, sha, write_overlay

HERE = Path(__file__).resolve().parent
HASHES = json.loads((HERE / "vllm.json").read_text())
PREBUILT_SHA256 = "f2dabd39959a525d0cfb6e944b21c63d39909f39d7d9e1c2b2fda0bb5554012d"


def verify(root, *, tree=False):
    hashes = HASHES.copy()
    if tree:
        hashes.update(json.loads((HERE / "tree.json").read_text()))
        if not (root / "libsm86.so").is_file():
            raise RuntimeError("Run python3 -m ampere.build --tree first")
    elif (root / "libsm86.so").exists():
        raise RuntimeError("Use the standard overlay for A and B")
    for relative, (_, expected) in hashes.items():
        path = root / relative
        if sha(path.read_bytes()) != expected:
            raise RuntimeError(f"Unexpected vLLM source: {path}")


def build(site, dest, *, tree=False, prebuilt=False):
    if prebuilt and not tree:
        raise ValueError("--prebuilt requires --tree")
    library = None
    if prebuilt:
        library = (HERE / "prebuilt/libsm86.so").read_bytes()
        if sha(library) != PREBUILT_SHA256:
            raise RuntimeError("Unexpected SHA-256 for prebuilt/libsm86.so")
    if dest.is_relative_to(site / "vllm"):
        raise ValueError("Choose a new overlay directory outside vllm/")
    outputs = patch_files(site / "vllm", HERE)
    if dest.exists():
        verify(dest, tree=tree)
        if prebuilt and (dest / "libsm86.so").read_bytes() != library:
            raise RuntimeError("Existing SM86 library differs from the release. Use a fresh checkout or --dest.")
        print(f"Verified existing SM86 overlay at {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        overlay = Path(temp) / "overlay"
        write_overlay(site / "vllm", overlay, outputs)
        if tree:
            for name, data in patch_files(overlay / "vllm", HERE, "tree").items():
                (overlay / name).write_bytes(data)
            if prebuilt:
                (overlay / "libsm86.so").write_bytes(library)
            else:
                nvcc = Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
                subprocess.run([os.getenv("NVCC", str(nvcc)), "-std=c++20", "-arch=sm_86",
                                "-O3", "-Xcompiler", "-fPIC", "--shared", "--cudart=shared",
                                HERE / "sm86.cu", "-o", overlay / "libsm86.so"], check=True)
        verify(overlay, tree=tree)
        overlay.rename(dest)
    print(f"Built SM86 overlay at {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, help="directory containing weicj's vllm/")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--tree", action="store_true", help="Compile SM86 K7 and MoE kernels")
    parser.add_argument("--prebuilt", action="store_true",
                        help="Use the verified ampere/prebuilt/libsm86.so from the SM86 release")
    args = parser.parse_args()
    site = args.site or Path(importlib.util.find_spec("vllm").origin).parent.parent
    dest = args.dest or HERE.parent / ".build" / ("sm86-tree" if args.tree else "sm86")
    build(site.resolve(), dest.resolve(), tree=args.tree, prebuilt=args.prebuilt)
