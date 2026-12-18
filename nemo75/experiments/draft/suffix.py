"""Suffix continuation candidates from the same answer. The full verifier stays unchanged."""

import torch


class Lookup:
    def decode(self, out, limit, eos):
        m = self.model
        v = self.verifier
        p = self.draft
        p.start_request()
        row = windows = proposals = matches = 0
        # A request-local record of accepted two-token continuations. Never
        # carry difficulty estimates over to the next user message.
        recent = []
        history = {}
        start = 0
        attempts = confirmed = 0
        while len(out) < limit and out[-1] != eos:
            remaining = limit - len(out)
            if remaining == 1:
                out.append(m.step(out[-1]))
                break
            if (
                m.residency
                and m.residency.period
                and windows
                and windows % m.residency.period == 0
            ):
                m.residency.age()
            p.suggest(out[-1], row, 1)
            depth = 1
            cutoff = self.threshold
            if self.dynamic and len(recent) == 16:
                accepted = sum(recent)
                if accepted < 5:
                    cutoff = max(5.0, cutoff)
                if accepted > 10:
                    cutoff = min(1.5, cutoff)
            # The first propose call has written its real prefix KV.
            # Accept a remembered pair only for an exact local suffix.
            size = 4
            while start + size + 2 <= len(out):
                history[tuple(out[start : start + size])] = start
                start += 1
            prev = history.get(tuple(out[-size:]))
            lookup = False
            if prev is not None and remaining > 2:
                extra = 0
                while extra < prev and out[prev - extra - 1] == out[-size - extra - 1]:
                    extra += 1
                pair = out[prev + size : prev + size + 2]
                if extra >= 4 or int(v.tokens[1]) == pair[0]:
                    lookup = True
                    attempts += 1
                    v.tokens[1:3].copy_(torch.tensor(pair, dtype=torch.int32))
                    torch.cuda.current_stream(0).synchronize()
                    depth = 2
            if not lookup and remaining > 2 and p.result[0].item() >= cutoff:
                p.extend(1)
                if not self.dynamic or p.result[1].item() >= self.next_threshold:
                    depth = 2
            m.lib.verify_at(depth + 1, m.pos)
            v.pending = depth + 1
            pred = v.logits[: depth + 1].argmax(-1).tolist()
            guesses = v.tokens[1 : depth + 1].tolist()
            # Each prediction includes one guaranteed target token. The next
            # row may be used only if its input is that exact prediction.
            row = 0
            while row < depth and pred[row] != eos and guesses[row] == pred[row]:
                row += 1
            v.commit(row + 1)
            out.extend(pred[: row + 1])
            windows += 1
            proposals += depth
            matches += row
            if lookup:
                confirmed += row
            if self.dynamic and depth == 2:
                recent = (recent + [row == 2])[-16:]
        return dict(
            windows=windows,
            proposals=proposals,
            accepted=matches,
            lookup=attempts,
            found=confirmed,
        )
