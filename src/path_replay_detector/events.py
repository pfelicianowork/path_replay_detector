"""Inputs of the detector: the track, decoded events, 20 ms windows stepped by 5 ms, and randomized datasets.

The detector works on **per-source log-likelihoods**: for every candidate event, every decoding source (a tetrode
for a clusterless decoder, a unit for a sorted decoder), every direction map, every 5 ms bin and every position
bin, log P(spikes of that source in that bin | position, map). A posterior alone is not enough: the randomized
datasets transform each source's map separately (``end_preserving_offsets``), which breaks the agreement between
sources on where the animal is while keeping each source's own content.
"""

from dataclasses import asdict, dataclass

import numpy as np

CONTEXTS = ("outbound", "inbound")   # outbound: increasing position


@dataclass(frozen=True)
class Track:
    """A linearized track: ``track_length_cm`` split into bins of ``position_bin_cm``, one direction map per
    entry of ``contexts`` (outbound = running towards increasing position)."""
    track_length_cm: float = 194.0
    position_bin_cm: float = 2.5
    contexts: tuple = CONTEXTS

    @property
    def n_position_bins(self):
        return int(round(self.track_length_cm / self.position_bin_cm))

    def to_dict(self):
        return asdict(self)


@dataclass
class EventData:
    """One candidate event decoded in 5 ms bins.

    source_ll: (C, S, T, X) float32 log-likelihood per direction map (C), source (S), time bin (T), position (X);
    counts: (S, T) spikes per source and bin; edges: (T + 1,) bin edges in seconds."""
    candidate_id: str
    edges: np.ndarray
    contexts: tuple
    source_names: tuple
    source_ll: np.ndarray
    counts: np.ndarray
    missing_marks: int = 0

    @property
    def times(self):
        return (self.edges[:-1] + self.edges[1:]) / 2


@dataclass(frozen=True)
class WindowParams:
    """Decoding windows: ``window_s`` long, stepped by ``step_s`` (the events are decoded in ``step_s`` bins)."""
    window_s: float = 0.02
    step_s: float = 0.005

    def to_dict(self):
        return asdict(self)


def position_edges(track):
    return np.linspace(0.0, track.track_length_cm, track.n_position_bins + 1)


def position_centres(track):
    e = position_edges(track)
    return (e[:-1] + e[1:]) / 2


def time_edges(start, stop, target_dt):
    """Equal bins exactly tiling [start, stop)."""
    n = max(1, int(np.ceil((stop - start) / target_dt - 1e-9)))
    return np.linspace(start, stop, n + 1)


def roll_sources(source_ll, source_names, offsets):
    """Randomized dataset: one fixed position transform per source ({name: transform}).

    An int is a circular shift of the whole track (bins). A dict {flip, shift, lo, hi} is end-preserving
    (``end_preserving_offsets``): the map is reversed end-for-end if ``flip``, then bins [lo, hi) (the middle of
    the track) are circularly shifted by ``shift``; each source keeps its own reward-end content, but which end it
    points to is random."""
    out = np.empty_like(source_ll)
    for s, name in enumerate(source_names):
        o = offsets[name]
        if isinstance(o, dict):
            v = source_ll[:, s][..., ::-1] if o["flip"] else source_ll[:, s]
            if o["shift"]:
                v = v.copy()
                v[..., o["lo"]:o["hi"]] = np.roll(v[..., o["lo"]:o["hi"]], int(o["shift"]), axis=-1)
            out[:, s] = v
        else:
            out[:, s] = np.roll(source_ll[:, s], int(o), axis=-1)
    return out


def end_preserving_offsets(source_names, n_bins, rng, end_bins, min_fraction=0.2):
    """{source: transform} that keeps each source's reward-end content: a random end-for-end flip, then a
    circular shift (>= ``min_fraction`` of it) of the middle of the track (``end_bins`` from each end).

    The null for decoded content at the reward ends: a whole-track shift moves end content into the middle, so
    randomized events would almost never contain it (``roll_sources`` applies it)."""
    lo, hi = int(end_bins), int(n_bins - end_bins)
    n_mid = hi - lo
    k_lo = int(np.ceil(min_fraction * n_mid))
    out = {}
    for name in sorted(source_names):
        out[name] = dict(flip=bool(rng.random() < 0.5), shift=int(rng.integers(k_lo, n_mid - k_lo + 1)),
                         lo=lo, hi=hi)
    return out


def randomized_event(ev, offsets):
    """The same EventData in one randomized dataset (``roll_sources``), e.g. to draw it."""
    import dataclasses

    return dataclasses.replace(ev, source_ll=roll_sources(ev.source_ll.astype(np.float64), ev.source_names,
                                                          offsets).astype(np.float32))


def stepped(ev, params, offsets=None):
    """(log likelihood (C, T, X), spike counts (S, T), window centres (s from the first)) of windows of
    ``window_s`` stepped by ``step_s``, from an EventData decoded in ``step_s`` bins."""
    k = int(round(params.window_s / params.step_s))
    sll = ev.source_ll.astype(np.float64)
    if offsets is not None:
        sll = roll_sources(sll, ev.source_names, offsets)
    ll = sll.sum(axis=1)
    cs = np.cumsum(np.concatenate([np.zeros_like(ll[:, :1]), ll], axis=1), axis=1)
    cc = np.cumsum(np.concatenate([np.zeros((ev.counts.shape[0], 1)), ev.counts], axis=1), axis=1)
    centers = (ev.edges[:-k] + ev.edges[k:]) / 2
    return cs[:, k:] - cs[:, :-k], cc[:, k:] - cc[:, :-k], centers - ev.edges[0]
