from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from mofmind.data import replay, timeline, validation
from mofmind.features import align, context, prosody, rewards, tactile, triplets
from tests.conftest import small_rulebook, synthetic_prosody


def test_resample_endpoints() -> None:
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    out = tactile.resample_captures(values, np.array([0, 4]), np.array([4, 6]))
    assert out.shape == (2, 64, 2)
    np.testing.assert_allclose(out[0, [0, -1], 0], [0, 6])
    np.testing.assert_allclose(out[1, [0, -1], 0], [8, 18])


def test_parse_cost_and_store(tmp_path: Path) -> None:
    header = "subject, variant, gesture, frame, " + ", ".join(f"ch{i}" for i in range(1, 65))
    rows = []
    for subject in range(1, 7):
        for variant, gesture in ((1, 12), (3, 1)):
            rows += [
                f"{subject}, {variant}, {gesture}, {f}, " + ", ".join(["512"] * 64) for f in range(1, 11)
            ]
    (tmp_path / "CoST.csv").write_text("\n".join([header, *rows]))
    meta = tactile.build(tmp_path, tmp_path / "store")
    assert len(meta) == 12 and set(meta["moflin_event"]) == {"stroke_head", "rough_handling"}
    assert set(meta["split"]) == {"train", "val", "test"}
    ids, frames = tactile.load_frames(tmp_path / "store")
    assert frames.shape == (12, 64, 64) and ids[0] == "T00000" and 0.4 < frames.max() < 0.6


def test_prosody_extraction_keeps_no_sentence_code(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    (raw / "AudioWAV").mkdir(parents=True)
    t = np.linspace(0, 1, 16000, dtype=np.float32)
    for speaker in range(1001, 1008):
        sf.write(
            raw / "AudioWAV" / f"{speaker}_DFA_ANG_XX.wav",
            0.3 * np.sin(2 * np.pi * (speaker - 800) * t),
            16000,
        )
    (raw / "AudioWAV" / "1001_IEO_SAD_LO.wav").write_bytes(b"broken")
    demo = "ActorID,Age,Sex\n" + "".join(f"{s},{20 + s % 50},Male\n" for s in range(1001, 1008))
    (raw / "VideoDemographics.csv").write_text(demo)
    table = prosody.build(raw, tmp_path / "store", workers=1)
    assert len(table) == 7 and len(prosody.feature_columns(table)) == prosody.DIM
    assert "DFA" not in table.to_csv() and validation.privacy_column_violations(tmp_path / "store") == []
    assert prosody.feature_columns(
        prosody.build_table(
            sorted((raw / "AudioWAV").glob("10*_DFA*"))[:2],
            pd.read_csv(raw / "VideoDemographics.csv"),
            workers=2,
        )
    )


def test_speaker_split_is_61_15_15() -> None:
    split = prosody.speaker_split([str(i) for i in range(91)])
    assert pd.Series(split).value_counts().to_dict() == {"train": 61, "val": 15, "test": 15}


def test_triplets_respect_constraints() -> None:
    table = synthetic_prosody()
    out = triplets.mine_triplets(table, positives=4, negatives=4)
    info = table.set_index("clip_id")
    a, p, n = (info.loc[out[c].astype(str)] for c in ("anchor_clip", "positive_clip", "negative_clip"))
    assert (a["speaker_id"].to_numpy() == p["speaker_id"].to_numpy()).all()
    assert (a["emotion"].to_numpy() != p["emotion"].to_numpy()).all()
    assert (a["speaker_id"].to_numpy() != n["speaker_id"].to_numpy()).all()
    assert out["same_sex_age"].mean() >= 0.4
    shares = triplets.difficulty(
        out, table["clip_id"].to_numpy(), table[prosody.feature_columns(table)].to_numpy()
    )
    assert shares.sum() == 1.0 or abs(shares.sum() - 1.0) < 1e-9


def _events(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_id": 0,
            "day": 1,
            "event": [e for _, e in rows],
            "ts": pd.to_datetime([f"2026-10-01 {t}" for t, _ in rows]),
        }
    )


def test_reward_windows() -> None:
    out = rewards.reward_windows(
        _events(
            [
                ("08:00:00", "pat_tap"),
                ("08:00:05", "hug"),
                ("09:00:00", "rough_handling"),
                ("09:30:00", "picked_up"),
                ("19:00:00", "set_down"),
            ]
        )
    )
    assert out["reward"].tolist() == [1.0, 0.0, -1.0, -0.5, 0.0]


def test_voice_alignment_and_episodes() -> None:
    events = _events([("08:00:00", "stroke_head"), ("08:00:10", "hug"), ("08:01:00", "play")])
    voice = pd.DataFrame(
        {
            "household_id": [0, 0],
            "ts": pd.to_datetime(["2026-10-01 08:00:01", "2026-10-01 08:01:05"]),
            "clip_id": ["near", "far"],
        }
    )
    out = align.assign_episodes(align.align_voice(events, voice))
    assert out["clip_id"].tolist()[0] == "near" and pd.isna(out["clip_id"].iloc[2])
    assert out["episode_id"].tolist() == ["0-1-1", "0-1-1", "0-1-2"]


def test_timeline_is_seeded_and_valid(mini_store: Path) -> None:
    episodes = pd.read_parquet(mini_store / "interaction_episodes.parquet")
    validation.EPISODES.validate(episodes.astype({"event": str, "posture": str, "target_gesture": str}))
    milestones = pd.read_parquet(mini_store / "personality_milestones.parquet")
    np.testing.assert_allclose(
        milestones[["p_cheerful", "p_shy", "p_energetic", "p_affectionate"]].sum(axis=1), 1, atol=1e-5
    )
    households = pd.read_parquet(mini_store / "households.parquet")
    speakers = pd.read_parquet(mini_store / "owners_and_strangers_prosody.parquet")
    split_of = speakers.drop_duplicates("speaker_id").set_index("speaker_id")["split"].astype(str)
    assert (split_of.loc[households["owner_speaker"]].to_numpy() == households["split"].to_numpy()).all()
    prosody_table = synthetic_prosody()
    tact = pd.read_parquet(
        mini_store / "tactile_interaction_sequences.parquet",
        columns=["touch_id", "moflin_event", "variant", "split"],
    )
    a = timeline.simulate(prosody_table, tact, small_rulebook(2))["events"]
    b = timeline.simulate(prosody_table, tact, small_rulebook(2))["events"]
    pd.testing.assert_frame_equal(a, b)


def test_replay_batches(mini_store: Path) -> None:
    path = mini_store / "replay" / "train.parquet"
    one_pass = list(replay.iter_replay(path, 4, 16))
    episodes = pd.read_parquet(path)
    assert sum(int(b["mask"].sum()) for b in one_pass) == len(episodes)
    random_batch = next(replay.iter_replay(path, 3, 16, seed=1))
    assert random_batch["mask"].shape == (3, 16)


def test_context_tokens() -> None:
    one = np.ones(2)
    out = context.build_context(
        np.array([0, 6]), one * 100, one * 50, np.array([0, 2]), one * 23, one * 5, one * 3
    )
    assert out.shape == (2, 4, 64) and out[1, 1, 4 + 2] == 1.0 and out[0, 1, 4] == 1.0
