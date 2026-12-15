"""Compare complete token streams on an isolated local SM75 server, including reasoning."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from inputs import prepare
from run import measure


def compare(rows):
    if len(rows) < 2:
        raise ValueError("Provide at least two trials")
    for field in ("prompt", "image", "request_sha256", "output_ids_sha256", "generated",
                  "draft_windows", "acceptance_pct"):
        if any(row[field] != rows[0][field] for row in rows[1:]):
            raise RuntimeError(f"Mismatch in {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "image", "task", "corpus"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--context", type=int, choices=(128, 256, 512), required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be >= 2")
    messages, expected = prepare(args)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="strict-", dir=runs))
    rows = []
    with requests.Session() as session:
        session.trust_env = False
        session.headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
        for i in range(args.trials):
            # Same HTTP body on every trial. No cache salt and no generation cap.
            row = measure(session, f"http://127.0.0.1:{args.port}", messages, expected,
                          args.context, dest, f"trial-{i+1}")
            rows.append(row)
            (dest / "metrics.json").write_text(json.dumps(rows, indent=2))
            print(i + 1, row["generated"], row["draft_windows"], row["acceptance_pct"],
                  row["output_ids_sha256"], flush=True)
    compare(rows)
    print("Matching output IDs and aggregate draft counters.", dest)


if __name__ == "__main__":
    os.umask(0o077)
    main()
