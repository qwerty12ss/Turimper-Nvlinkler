"""Regression test for the GitHub ELF and Docker image. No GPUs or weights needed."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

# Reference from the complete H25 vLLM tree on the measurement host,
# with only the libstage.so checksum in keep_runtime.py updated for packaging.
PY_COUNT = 3674
PY_DIGEST = "7a0058987e2eb20e5265d81b07c9ac4abe467289677049830eb421f9932b6c96"


def check_tree(site):
    paths = sorted((site / "vllm").rglob("*.py"),
                   key=lambda p: p.relative_to(site).as_posix())
    digest = hashlib.sha256()
    for path in paths:
        name = path.relative_to(site).as_posix().encode()
        digest.update(name + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    if (len(paths), digest.hexdigest()) != (PY_COUNT, PY_DIGEST):
        raise SystemExit(f"Unexpected vLLM tree ({len(paths)} files, {digest.hexdigest()})")
    print(f"H25 vLLM OK ({len(paths)} Python files, {digest.hexdigest()})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installer", type=Path, help="Local installer after SHA-256 verification")
    installer = parser.parse_args().installer.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="h25-image-") as work:
        root = Path(work) / "h25"
        subprocess.run([installer, "--extract", root], check=True)
        for step in ("verify", "build"):
            subprocess.run(["./h25", step], cwd=root, check=True)
        check_tree(root / "engine/.build/site")


if __name__ == "__main__":
    main()
