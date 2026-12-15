"""One fixed D3 fit. No request traces, online fitting, sampling or graph switches."""
import ctypes as C
from hashlib import sha256
import os
from pathlib import Path
import numpy as np

FIT_SHA256 = "89dc8bfe0aef4b19fbdeb6ee80ad09aaa1779cfd5e73f8a33f79b4ef75be2fb9"
STAGE = 3
P = C.c_void_p


def read_fit(file):
    payload = Path(file).read_bytes()
    if len(payload) != 240 or sha256(payload).hexdigest() != FIT_SHA256:
        raise ValueError("unexpected D3 coefficient file")
    values = np.frombuffer(payload, dtype="<f4")
    if not (np.isfinite(values).all() and (values[:56] > 0).all()
            and (values[:56] <= 1).all() and np.max(np.abs(values[56:])) <= .5):
        raise ValueError("invalid D3 coefficients")
    return values


def load(root, capability, method):
    # The caller runs the two-rank readiness vote even if this module is absent.
    if os.getenv("SM75_D3", "1") != "1":
        return None, "disabled"
    if capability != (7, 5) or method != -1:
        return None, "unsupported-device-or-head"
    values = read_fit(root / "draft_fit.bin")
    lib = C.CDLL(str(root / "d3_k7.so"))
    lib.d3_stage.argtypes = []
    lib.d3_setup.argtypes = [P]
    lib.propose_tree.argtypes = [P]*6
    lib.walk_tree.argtypes = [P]*8
    lib.reset_policy.argtypes = [P]
    lib.online10.argtypes = [P, P, C.c_int] + [P]*9
    if lib.d3_stage() != STAGE:
        return None, "unexpected-kernel-stage"
    rc = lib.d3_setup(values.ctypes.data)
    if rc:
        return None, f"cuda-setup-{rc}"
    return lib, FIT_SHA256
