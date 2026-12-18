"""Load the one native MTP layer from the same MXFP4 checkpoint."""

import json
from contextlib import ExitStack
from safetensors import safe_open
from engine import Bank, PER_MATRIX, sync, torch


class Weights:
    def __init__(self, m):
        self.target = m
        idx = json.loads((m.root / "consolidated.safetensors.index.json").read_text())[
            "weight_map"
        ]
        with ExitStack() as opened:
            paths = {f for k, f in idx.items() if k.startswith("mtp_")}
            files = {
                f: opened.enter_context(
                    safe_open(str(m.root / f), framework="pt", device="cpu")
                )
                for f in paths
            }

            def read(name):
                return files[idx[name]].get_tensor(name)

            self.w = {
                k: read(k).to(
                    device=0, dtype=torch.half if read(k).ndim == 2 else torch.float
                )
                for k in idx
                if k.startswith("mtp_") and ".experts." not in k and "qscale" not in k
            }
            self.banks = [Bank(d, 512) for d in (0, 1)]
            scales = torch.empty((2, 512, 2, PER_MATRIX // 16), dtype=torch.uint8)
            for e in sorted(range(512), key=str):
                for proj in (0, 1):
                    for tag in ("weight", "weight_scale"):
                        name = f"mtp_layers.0.experts.{e}.w{proj + 1}.{tag}"
                        val = read(name)
                        for d, x in enumerate(val.chunk(2, dim=proj)):
                            dst = (
                                self.banks[d].host[e, proj]
                                if tag == "weight"
                                else scales[d, e, proj]
                            )
                            dst.view_as(x).copy_(x)
            for b in self.banks:
                b.hot.copy_(b.host)
                b.scales.copy_(scales[b.rank])
                b.slot.copy_(torch.arange(512, device=b.rank, dtype=torch.int32))
            sync()
