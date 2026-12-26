"""Sensor-burst alignment: gap-based episodes and nearest voice-tone clip."""

from __future__ import annotations

import pandas as pd

EPISODE_GAP = pd.Timedelta(seconds=20)
VOICE_TOLERANCE = pd.Timedelta(seconds=2)


def assign_episodes(events: pd.DataFrame, gap: pd.Timedelta = EPISODE_GAP) -> pd.DataFrame:
    """Add ``episode_id`` ({household}-{day}-{seq}); a new episode starts after a gap >= ``gap``."""
    out = events.sort_values(["household_id", "ts"], kind="stable").reset_index(drop=True)
    new = (out.groupby("household_id", observed=True)["ts"].diff().fillna(gap) >= gap) | (
        out.groupby("household_id", observed=True)["day"].diff().fillna(1) != 0
    )
    number = new.astype("int64").groupby([out["household_id"], out["day"]], observed=True).cumsum()
    out["episode_id"] = (
        out["household_id"].astype(str) + "-" + out["day"].astype(str) + "-" + number.astype(str)
    )
    return out


def align_voice(
    events: pd.DataFrame, voice: pd.DataFrame, tolerance: pd.Timedelta = VOICE_TOLERANCE
) -> pd.DataFrame:
    """Attach the nearest voice-tone clip within +/- ``tolerance`` of each event."""
    left = events.sort_values("ts", kind="stable")
    right = voice.sort_values("ts", kind="stable")
    merged = pd.merge_asof(left, right, on="ts", by="household_id", direction="nearest", tolerance=tolerance)
    return merged.sort_values(["household_id", "ts"], kind="stable").reset_index(drop=True)
