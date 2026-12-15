"""CPU-only comparison with the SM75 machine-code section from the P7 experiment."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

FUNCTION = "_Z6join10ILb1EEvPKmS1_Pi"
EXPECTED = "fc7efcbaac1b025175e35b34bfbe25d2168f4044387307bd8311378d26befea0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    opt = parser.parse_args()
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.0"))
    src = opt.library.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
        subprocess.run([str(cuda/"bin/cuobjdump"), "-xelf", "all", str(src)],
                       check=True, cwd=tmp, env={**os.environ, "TMPDIR": tmp})
        matches = []
        for image in Path(tmp).glob("*.sm_75.cubin"):
            cmd = ["readelf", "--wide", "-x", ".text."+FUNCTION, str(image)]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            data = bytearray()
            for line in res.stdout.splitlines():
                words = line.split()
                if words and words[0].startswith("0x"):
                    if len(words)<5 or not all(re.fullmatch(r"[a-fA-F0-9]{8}",word) for word in words[1:5]):
                        raise ValueError(f"Unexpected readelf output: {line}")
                    data.extend(bytes.fromhex("".join(words[1:5])))
            if data:
                matches.append(data)
        if len(matches) != 1:
            raise ValueError("Expected one matching SM75 kernel")
        data = matches[0]
        fingerprint = hashlib.sha256(data).hexdigest()
        print("P7 SM75 section", len(data), fingerprint)
        if fingerprint != EXPECTED:
            raise SystemExit("Different device code. Check compiler version and rerun GPU equivalence tests.")
        print("P7 SM75 machine code matches the laboratory kernel")


if __name__ == "__main__":
    main()
