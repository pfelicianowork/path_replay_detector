"""path_replay_detector: replay sequences as constrained paths through a decoded posterior, with thresholds
calibrated on randomized datasets so the false-positive rate is known.

Quick start::

    import path_replay_detector as prd
    track = prd.Track(track_length_cm=194.0)
    res = prd.detect(events, track, epochs=epoch_of_candidate)   # events: list of prd.EventData (5 ms bins)
    res.rates                                                     # detected vs expected by chance per epoch

See README.md and notebooks/01_synthetic_tutorial.ipynb.
"""

from importlib.metadata import PackageNotFoundError, version

from .detect import LABELS, SWITCH_LABELS, Detection, classify_all, detect, randomized_offsets, score_all
from .events import CONTEXTS, EventData, Track, WindowParams, end_preserving_offsets, randomized_event, roll_sources
from .path import VERSION as METHOD_VERSION
from .path import PathParams
from .switch import VERSION as SWITCH_VERSION
from .switch import SwitchParams

try:
    __version__ = version("path_replay_detector")
except PackageNotFoundError:          # running from a source checkout without installing
    __version__ = "0.0.0+unknown"

__all__ = ["CONTEXTS", "Detection", "EventData", "LABELS", "METHOD_VERSION", "PathParams", "SWITCH_LABELS", "SWITCH_VERSION", "SwitchParams", "Track", "WindowParams",
           "classify_all", "detect", "end_preserving_offsets", "randomized_event", "randomized_offsets", "roll_sources",
           "score_all", "__version__"]
