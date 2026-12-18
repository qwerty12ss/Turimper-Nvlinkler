"""Hold model arithmetic constant and vary only the MTP stopping rule."""

load("fixed")


class Tuned(stock):
    setting = 1

    def __init__(self, pos, cap):
        super().__init__(pos, cap)
        x = min(1.0, pos / 520192)
        self.verify = [
            a + x * (b - a)
            for a, b in zip(
                (12.2, 13.7, 15.4, 17.1, 19.5), (14.6, 16.9, 19.4, 22.4, 25.9)
            )
        ]
        self.tokens = 2.0
        self.ms = 14.75 + 2.55 * x
        self.draft = 0.60
        self.bias = [0.0, 0.0, 0.04 + 0.04 * x, 0.07 + 0.07 * x, 0.09 + 0.06 * x]

    def delta(self, i):
        # Do not let a transient stall in the previous width make the
        # next expansion appear free.
        d = super().delta(i)
        if self.setting == 1:
            return d
        return min(3.9, max(1.25, d)) * (0.87 if self.setting == 2 else 1.14)


def retune(text, tag, limit=512):
    panel(3)
    ctrl = observe(text, 0, limit)
    panel(4)
    data = []
    try:
        for setting in (0, 1, 2, 3, 3, 2, 1, 0):
            Tuned.setting = setting
            decode.cost.CostPolicy = Tuned if setting else stock
            r = observe(text, 5, limit)
            assert r["sha256"] == ctrl["sha256"]
            data.append(dict(setting=setting, **r))
            (lab / (tag + ".json")).write_text(
                json.dumps(dict(greedy=ctrl, rows=data), indent=2)
            )
    finally:
        decode.cost.CostPolicy = stock
        panel(3)
