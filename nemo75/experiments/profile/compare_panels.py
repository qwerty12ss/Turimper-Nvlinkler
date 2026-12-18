"""Alternate exact expert kernels on real prompt states. Compare to the old output, down to EOS."""


def panel_ab(session, root, ids=range(8), limit=512):
    from service import Session
    from experiments.draft.suffix import Lookup

    path = root / "experiments/dense/panel_end.json"
    data = []
    reference = json.loads((root / "experiments/profile/matrix3840.json").read_text())
    old = NEW[:]
    try:
        NEW[:] = HOLDOUT
        for i in ids:
            text = fixed_input(session, root, i, 3840)
            ref = next(r for r in reference if r["id"] == i)
            assert hashlib.sha256(text.encode()).hexdigest() == ref["prompt_hash"]
            candidates = [0, 1, 2]
            for mode in candidates[i % 3 :] + candidates[: i % 3]:
                session.prefix = None
                sync()
                m.lib.expert_panels(mode)
                m.lib.capture(1)
                m.place(m.prefetch_profile)
                row = dict(id=i, panel=mode)
                for tag in (
                    ["cold", "warm", "direct"]
                    if mode == 1 and i in (0, 3)
                    else ["cold", "warm"]
                ):
                    if tag == "direct":
                        session.decode = Session.decode.__get__(session)
                    try:
                        r = session.ask(text, limit, reuse=True)
                    finally:
                        if tag == "direct":
                            del session.decode
                    r.pop("text")
                    r["stats"] = cache.check(False)
                    assert r["sha256"] == ref["cold"]["sha256"]
                    assert r["cached"] == (0 if tag == "cold" else 3840)
                    print(
                        "end panel",
                        i,
                        mode,
                        tag,
                        r["decode_tps"],
                        r["ttft_ms"],
                        r["sha256"][:7],
                        flush=True,
                    )
                    row[tag] = r
                if mode == 1:
                    spec = session.spec
                    spec.decode = Lookup.decode.__get__(spec)
                    try:
                        r = session.ask(text, limit, reuse=True)
                        r.pop("text")
                        assert r["sha256"] == ref["cold"]["sha256"]
                        row["local"] = r
                        print(
                            "suffix trial",
                            i,
                            r["lookup"],
                            r["found"],
                            r["decode_tps"],
                            flush=True,
                        )
                    finally:
                        del spec.decode
                data.append(row)
                path.write_text(json.dumps(data, indent=2))
    finally:
        NEW[:] = old
        sync()
        m.lib.expert_panels(1)
        m.lib.capture(1)
        session.prefix = None
    return data


all_panels = panel_ab(session, here)
# The worker may have a previous build loaded, open a fresh inode explicitly.
import test_score
import shutil
import tempfile

with tempfile.TemporaryDirectory() as temp:
    shutil.copy(STATE / "score.so", temp)
    test_score.STATE = Path(temp)
    test_score.check()
