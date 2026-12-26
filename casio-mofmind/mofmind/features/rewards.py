"""Praise / neglect windows that follow each gesture."""

from __future__ import annotations

import numpy as np
import pandas as pd

PRAISE_EVENTS = ("stroke_head", "hug")
ROUGH_EVENTS = ("rough_handling", "upside_down_flip")
PRAISE_WINDOW = pd.Timedelta(seconds=10)
NEGLECT_GAP = pd.Timedelta(hours=6)
PRAISE, ROUGH, NEGLECT = 1.0, -1.0, -0.5


def reward_windows(events: pd.DataFrame) -> pd.DataFrame:
    """Add ``reward``: +1 stroke/hug within 10 s, -1 rough event, -0.5 nothing for 6 h.

    ``events`` must be sorted by household and time. Rough handling is never positive.
    The neglect rule applies to daytime gestures only, so night sleep is not punished.
    """
    out = events.reset_index(drop=True).copy()
    grouped = out.groupby("household_id", observed=True)
    next_ts = grouped["ts"].shift(-1)
    next_event = grouped["event"].shift(-1)
    gap = next_ts - out["ts"]

    praised = (gap <= PRAISE_WINDOW) & next_event.isin(PRAISE_EVENTS)
    rough = out["event"].isin(ROUGH_EVENTS) | ((gap <= PRAISE_WINDOW) & next_event.isin(ROUGH_EVENTS))
    neglected = ((gap >= NEGLECT_GAP) | next_ts.isna()) & (out["ts"].dt.hour < 16)
    out["reward"] = np.select([rough, praised, neglected], [ROUGH, PRAISE, NEGLECT], 0.0).astype(np.float32)
    return out
