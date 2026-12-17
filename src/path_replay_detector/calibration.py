"""Spike-count groups, chance rates and p-values against the randomized datasets."""

import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    """95% Wilson interval of a proportion k / n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    # clamp: at k = 0 or k = n rounding can put a bound a hair past p (negative error bars)
    return float(min(max(c - h, 0.0), p)), float(max(min(c + h, 1.0), p))


def spike_group_edges(null_scores, n_groups=4, column="n_spikes"):
    """Quantile edges of the event spike count (open-ended outer bins)."""
    q = np.quantile(null_scores[column].to_numpy(), np.linspace(0, 1, n_groups + 1)[1:-1])
    return np.r_[-np.inf, q, np.inf]


def spike_group(scores, edges, column="n_spikes"):
    return pd.Series(np.searchsorted(edges, scores[column].to_numpy(), side="right") - 1,
                     index=scores.index, name="spike_group")


def rate_table(real, null, order, epoch_of, labels, groups=None):
    """Per epoch and detector (columns of ``real`` / ``null`` named in ``labels``): detected, expected from the
    randomized rate of the same epoch, excess, times chance, one-sided binomial p, 95% interval of the rate.

    ``real`` needs an ``epoch`` column; ``epoch_of`` maps a candidate_id to its epoch (for ``null``).
    ``groups`` {name: [epochs]}: also one row per group, with its epochs' candidates and randomized events pooled
    (after the epochs, in ``order``)."""
    from scipy.stats import binomtest

    rows = []
    ne = null.candidate_id.map(epoch_of)
    groups = groups or {}
    for lab in labels:
        for ep in list(order) + list(groups):
            members = groups.get(ep, [ep])
            r, n = real.loc[real.epoch.isin(members), lab], null.loc[ne.isin(members), lab]
            k, m = int(r.sum()), len(r)
            fpr = float(n.mean()) if len(n) else np.nan
            # p uses (randomized detections + 1) / (randomized events + 1): never 0, so an epoch where no randomized
            # event passes still gets a (conservative) p instead of NaN
            fpr_p = (float(n.sum()) + 1) / (len(n) + 1) if len(n) else np.nan
            lo, hi = wilson(k, m)
            rows.append(dict(detector=lab, epoch=ep, candidates=m, detected=k, expected=fpr * m,
                             excess=k - fpr * m, x_chance=k / (fpr * m) if fpr > 0 else np.nan,
                             p=binomtest(k, m, fpr_p, alternative="greater").pvalue if 0 < fpr_p < 1 and m else np.nan,
                             rate=k / m if m else np.nan, rate_lo=lo, rate_hi=hi, fpr=fpr))
    return pd.DataFrame(rows)
