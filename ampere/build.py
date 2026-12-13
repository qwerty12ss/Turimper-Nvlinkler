"""Build an isolated SM86 vLLM overlay from the pinned weicj installation."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

from prepare import patch_files, sha, write_overlay

HERE = Path(__file__).resolve().parent
HASHES = json.loads((HERE / "vllm.json").read_text())


def verify(root):
    for relative, (_, expected) in HASHES.items():
        path = root / relative
        if sha(path.read_bytes()) != expected:
            raise RuntimeError(f"Unexpected vLLM source: {path}")


def build(site, dest):
    if dest.is_relative_to(site / "vllm"):
        raise ValueError("Choose a new overlay directory outside vllm/")
    outputs = patch_files(site / "vllm", HERE)
    if dest.exists():
        verify(dest)
        print(f"Verified existing SM86 overlay at {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tree = Path(temp) / "overlay"
        write_overlay(site / "vllm", tree, outputs)
        verify(tree)
        tree.rename(dest)
    print(f"Built SM86 overlay at {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, help="directory containing weicj's vllm/")
    parser.add_argument("--dest", type=Path, default=HERE.parent / ".build" / "sm86")
    args = parser.parse_args()
    site = args.site or Path(importlib.util.find_spec("vllm").origin).parent.parent
    build(site.resolve(), args.dest.resolve())
