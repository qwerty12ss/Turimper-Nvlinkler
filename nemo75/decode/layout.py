"""Allocate the same total storage across layers with different locality."""


def capacities(profile, average, tilt=1.0, minimum=224):
    import torch

    hist = torch.tensor(list(profile.values()), dtype=torch.float32)
    rows, cols = hist.shape
    if not 1 <= average <= cols:
        raise ValueError("invalid capacity")
    minimum = min(average, minimum)
    # Use marginal expert counts in the independent calibration set. The
    # first six layers are more sensitive to offloaded routes during decode.
    values = hist.sort(dim=1, descending=True).values
    values[:6] *= tilt
    values[:, :minimum] = float("inf")
    ranks = values.flatten().argsort(descending=True, stable=True)[: rows * average]
    return dict(
        zip(map(int, profile), torch.bincount(ranks // cols, minlength=rows).tolist())
    )
