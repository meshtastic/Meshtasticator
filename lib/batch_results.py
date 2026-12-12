import numpy as np


def paired_differences(values, baseline):
    """Return one alternative-minus-baseline difference per matched repetition."""
    values = np.asarray(values, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    if values.ndim != 1 or baseline.ndim != 1 or values.shape != baseline.shape:
        raise ValueError("Paired results must be one-dimensional and have equal lengths")
    valid = np.isfinite(values) & np.isfinite(baseline)
    differences = np.full(values.shape, np.nan)
    differences[valid] = values[valid] - baseline[valid]
    return differences


def summarize_differences(differences):
    valid = differences[np.isfinite(differences)]
    if valid.size == 0:
        return np.nan, np.nan, 0
    return float(np.mean(valid)), float(np.std(valid)), int(valid.size)
