"""Install the P7 delta on a separate, stopped H9/H9+D3 directory."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
SITE = ".build/site/vllm"
INDEX = SITE + "/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
RUNNER = SITE + "/v1/worker/gpu/model_runner.py"
ROUTE = "rev2/k7_routes.py"
ORIGINALS = [INDEX, RUNNER, ROUTE]
ADDED = ["p7.py", "libp7.so"]
STATE = ".p7-originals"
PREIMAGE = {
    INDEX: "8df561f2bd4e4a58ceefb7d6dcbf1ded93aa168ff7b4d815310f0c7f2dd1cbf5",
    RUNNER: "fc5a8481ea72ac1793b66c8ed204f6af3432b4b7e7256d262fafc9a818ef28f6",
    ROUTE: "90dc5fccf40ed957ffdacf98e2084faf7772cb7e5167a5c06085f6de2304fe70",
    "wide.py": "476a14e799284c220b91b4ab5a093b95069393d78fedee636f77d97a024430b7",
    "shard75.py": "4373a00623f84e74f9bf9327662401b194e416673edd088f2c43e1ae3f3855af",
    "prefill75.py": "bf8249ad7b48c51ee9d810137aef7b5ad31337a7ec54350a2623f0f6303a8dbb",
    SITE + "/models/qwen4_exp/nvidia/qsa_indexer.py": "3d1a6c2edd8fee8580eb37f78bcd958d7c356e74318ef84c4c5c55f42fec259e",
    SITE + "/v1/worker/gpu/cudagraph_utils.py": "94061cf9914dd159ff70c34259439fa4cfef00555210fa9029d25774e585613f",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(f, expected):
    actual = digest(f.read_bytes())
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {f.name} ({actual}, expected {expected})")


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected a single match for {old!r}")
    return text.replace(old, new)


def transform(files):
    x = files[INDEX].decode()
    x = replace(x, "        part=q.new_empty((8,512),dtype=torch.int64)",
                "        import p7\n        part=p7.part(q)")
    x = replace(x, "        gathered=tp.all_gather(part,dim=0)\n        shard75.merge(gathered,block_indices)",
                "        p7.merge(tp,part,block_indices)")
    x = replace(x, "    shard_start = 0\n    shard_end = rows",
                "    shard_start = 0\n    shard_end = rows\n    p7_cut = 0")
    x = replace(x, "            shard_end = shard_start + shard_rows",
                """            shard_end = shard_start + shard_rows
            import p7
            p7_cut = p7.cut(rows, logits_width, group.world_size, page_table.shape[0],
                            token_topk, compress_ratio)
            if p7_cut:
                shard_start, shard_end = ((0, p7_cut) if group.rank_in_group == 0
                                          else (p7_cut, rows))""")
    x = replace(x, """        local_indices = block_indices[shard_start:shard_end]
        block_indices.copy_(group.all_gather(local_indices, dim=0))""",
                """        if p7_cut:
            p7.gather_rows(group, block_indices, p7_cut)
        else:
            local_indices = block_indices[shard_start:shard_end]
            block_indices.copy_(group.all_gather(local_indices, dim=0))""")
    y = replace(files[RUNNER].decode(), "            wide.init()\n",
                "            wide.init()\n            import p7\n            p7.setup()\n")
    z = replace(files[ROUTE].decode(),
                "    wide.activate('S' if len(request.prefill_token_ids) >= 384 * 1024 else 'B')",
                "    import p7\n    wide.activate(p7.graph(len(request.prefill_token_ids)))")
    out = {INDEX: x.encode(), RUNNER: y.encode(), ROUTE: z.encode()}
    for name, data in out.items():
        ast.parse(data, filename=name)
    return out


def atomic(path, raw):
    # Replacing an inode also protects a hard-linked base from modification.
    mode = (path.stat().st_mode & 0o777) if path.exists() else 0o600
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
        t.write(raw)
        tmp = Path(t.name)
    tmp.chmod(mode)
    os.replace(tmp, path)


def inspect(dst):
    for name in (*PREIMAGE, *ADDED, STATE):
        f = dst / name
        if f.is_symlink() or not f.resolve().is_relative_to(dst):
            raise ValueError(f"Unsafe destination for {name}")
    if dst.name == "qwen4-mixed75-h9-apc":
        raise ValueError("Use a new H10 copy. Never install on the H9 route.")


def backup_paths(dst):
    for name in ORIGINALS:
        yield name, dst / STATE / Path(name).name


def verify(dst, restore=False):
    state = dst / STATE
    manifest = json.loads((state / "installed.json").read_text())
    if set(manifest) != set(PREIMAGE) | set(ADDED):
        raise ValueError("P7 manifest does not describe this overlay")
    for name, sha in manifest.items():
        validate(dst / name, sha)
    old = {}
    for name, f in backup_paths(dst):
        validate(f, PREIMAGE[name])
        old[name] = f.read_bytes()
    if any((dst / name).read_bytes() != data for name, data in transform(old).items()):
        raise ValueError("Installed P7 delta differs from this release")
    if restore:
        for name, data in old.items():
            atomic(dst / name, data)
        for name in ADDED:
            (dst / name).unlink()
        for _, f in backup_paths(dst):
            f.unlink()
        (state / "installed.json").unlink()
        state.rmdir()
    print("P7 restored" if restore else "P7 verified", flush=True)


def install(dst, library, dry=False):
    for line in (HERE / "sources.sha256").read_text().splitlines():
        sha, name = line.split()
        validate(HERE / name, sha)
    for name, sha in PREIMAGE.items():
        validate(dst / name, sha)
    if any((dst / name).exists() for name in (*ADDED, STATE)):
        raise FileExistsError("Found a P7 installation. Check it with --verify.")
    lib = library.read_bytes()
    validate(library, library.with_name(library.name + ".sha256").read_text().split()[0])
    if not lib.startswith(b"\x7fELF") or b"merge_p7\0" not in lib:
        raise ValueError("Expected libp7.so with the merge_p7 symbol")
    old = {n: (dst / n).read_bytes() for n in ORIGINALS}
    files = {"p7.py": (HERE / "p7.py").read_bytes(), "libp7.so": lib, **transform(old)}
    ast.parse(files["p7.py"])
    if dry:
        print("P7 preflight passed", flush=True)
        return
    state = dst / STATE
    state.mkdir(mode=0o700)
    changed = []
    try:
        for name, f in backup_paths(dst):
            atomic(f, old[name])
        for name, data in files.items():
            atomic(dst / name, data)
            changed.append(name)
        manifest = {**PREIMAGE, **{n: digest(data) for n, data in files.items()}}
        atomic(state / "installed.json", (json.dumps(manifest, indent=2) + "\n").encode())
        verify(dst)
    except BaseException:
        for name in reversed(changed):
            if name in old:
                atomic(dst / name, old[name])
            else:
                (dst / name).unlink(missing_ok=True)
        for _, f in backup_paths(dst):
            f.unlink(missing_ok=True)
        (state / "installed.json").unlink(missing_ok=True)
        state.rmdir()
        raise
    print("P7 installed. S >=262144, B below, 2368+2240 at width >=16384, stock H9 scorer.",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=HERE / "build/libp7.so")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--restore", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dst = args.target.resolve(strict=True)
    inspect(dst)
    if args.restore or args.verify:
        verify(dst, args.restore)
    else:
        install(dst, args.library, args.dry_run)


if __name__ == "__main__":
    main()
