"""One private greedy target and optional MTP draft per worker."""

import time

import torch

from decode.mirror import Mirror
from decode.mtp import Weights
from decode.propose import Proposer
from decode.verify import Verifier
from decode.repeat import Continuations
from engine import D, sync


class Speculation:
    def __init__(self, m):
        self.model = m
        self.mirror = Mirror(m)
        self.verifier = v = Verifier(m, getattr(m, "mtp_depth", 2) + 1)
        self.draft = Proposer(m, v, Weights(m), mode=2, guide=True)
        self.threshold = 2.5
        self.dynamic = True
        self.next_threshold = 0.75

    def close(self):
        sync()
        self.model.lib.release_verify()
        self.verifier = self.draft = None
        torch.cuda.empty_cache()

    def boundary(self):
        h = torch.empty(D, device=1)
        self.model.lib.read_current(h)
        return h.to(0)

    def decode(self, out, limit, eos, max_depth=None, policy="margin", profile=False):
        m = self.model
        v = self.verifier
        p = self.draft
        if max_depth is None:
            max_depth = v.width - 1
        if not 1 <= max_depth < v.width:
            raise ValueError("MTP depth outside verifier capacity")
        proposed_at = [0] * max_depth
        accepted_at = [0] * max_depth
        generated = 0
        scheduler = None
        history = None
        copies = copied = confirmed = 0
        traces = []
        if policy == "cost":
            from decode.cost import CostPolicy

            scheduler = CostPolicy(m.pos, max_depth)
            if max_depth >= 2:
                history = Continuations()
        window_start = time.perf_counter()
        window_stop = None
        p.start_request()
        row = windows = proposals = matches = 0
        # A request-local record of accepted two-token continuations. Never
        # carry difficulty estimates over to the next user message.
        recent = []
        while len(out) < limit and out[-1] != eos:
            remaining = limit - len(out)
            if remaining == 1:
                window_stop = time.perf_counter()
                out.append(m.step(out[-1]))
                break
            if (
                m.residency
                and m.residency.period
                and windows
                and windows % m.residency.period == 0
            ):
                m.residency.age()
            start = time.perf_counter()
            p.suggest(out[-1], row, 1)
            depth = 1
            cutoff = self.threshold
            if self.dynamic and len(recent) == 16:
                accepted = sum(recent)
                if accepted < 5:
                    cutoff = max(5.0, cutoff)
                if accepted > 10:
                    cutoff = min(1.5, cutoff)
            generated += 1
            chain = history and history.find(
                out, min(max_depth, remaining - 1), v.tokens[1], p.result[0]
            )
            if chain:
                # suggest() already seeded the previous real token. As for
                # any accepted MTP row, repair() uses target hidden states.
                depth = len(chain)
                v.tokens[1 : depth + 1].copy_(torch.tensor(chain, dtype=torch.int32))
                torch.cuda.current_stream(0).synchronize()
                generated += depth - 1
                copies += 1
                copied += depth
            elif scheduler is not None:
                depth, extra = scheduler.choose(p, remaining)
                generated += extra
            elif max_depth >= 2 and remaining > 2 and p.result[0].item() >= cutoff:
                p.extend(1)
                generated += 1
                gap = p.result[1].item()
                if not self.dynamic or gap >= self.next_threshold:
                    depth = 2
                    # Extend only a confident prefix. Keep one position for
                    # the guaranteed target prediction, including at the KV limit.
                    while depth < min(max_depth, remaining - 1):
                        if gap < (2.5, 3.0, 3.5)[depth - 2]:
                            break
                        p.extend(depth)
                        generated += 1
                        gap = p.result[depth].item()
                        if gap < 1.0:
                            break
                        depth += 1
            drafted = time.perf_counter()
            m.lib.verify_at(depth + 1, m.pos)
            v.pending = depth + 1
            if getattr(v, "host_ids", None) is not None:
                # verify_at synchronizes after publishing the two six-ID rows.
                ids = v.host_ids.tolist()
                pred = ids[: depth + 1]
                guesses = ids[7 : 7 + depth]
            else:
                pred = v.logits[: depth + 1].argmax(-1).tolist()
                guesses = v.tokens[1 : depth + 1].tolist()
            # Each prediction includes one guaranteed target token. The next
            # row may be used only if its input is that exact prediction.
            row = 0
            while row < depth and pred[row] != eos and guesses[row] == pred[row]:
                row += 1
            verified = time.perf_counter()
            v.commit(row + 1)
            committed = time.perf_counter()
            if chain:
                # A copied suffix provides no calibration for neural gaps.
                confirmed += row
                scheduler.windows += 1
            elif scheduler is not None:
                scheduler.observe(
                    depth,
                    row,
                    drafted - start,
                    verified - drafted,
                    committed - verified,
                )
            if profile:
                traces.append(
                    [
                        depth,
                        row,
                        round((drafted - start) * 1e6, 2),
                        round((verified - drafted) * 1e6, 2),
                        round((committed - verified) * 1e6, 2),
                        [
                            round(v, 3)
                            for v in p.result[: 1 if chain else depth].tolist()
                        ],
                    ]
                )
            out.extend(pred[: row + 1])
            windows += 1
            proposals += depth
            matches += row
            for j in range(depth):
                proposed_at[j] += 1
                accepted_at[j] += int(j < row)
            if self.dynamic and depth >= 2:
                recent = (recent + [row >= 2])[-16:]
        elapsed = (window_stop or time.perf_counter()) - window_start
        return dict(
            mtp_depth=max_depth,
            mtp_policy=policy,
            **({"mtp_profile": traces} if profile else {}),
            mtp_generated=generated,
            mtp_lookup_windows=copies,
            mtp_lookup_proposed=copied,
            mtp_lookup_accepted=confirmed,
            mtp_proposed_at=proposed_at,
            mtp_accepted_at=accepted_at,
            windows=windows,
            proposals=proposals,
            accepted=matches,
            mtp_acceptance_pct=round(100 * matches / proposals, 3)
            if proposals
            else None,
            mtp_window_ms=round(elapsed * 1000 / windows, 4) if windows else None,
            mtp_tokens_per_window=round(1 + matches / windows, 4) if windows else None,
        )
