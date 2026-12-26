"""50-day household timelines from real CoST touches and CREMA-D tone vectors.

Seeded and vectorised over households: Python loops only run over time steps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from mofmind.core.paths import STORE, load_config
from mofmind.data.validation import EPISODES
from mofmind.domain.snapshots import EVENTS, GESTURES, POSTURES, TOUCH_EVENTS, TRAITS, attachment_stage
from mofmind.features.align import align_voice, assign_episodes
from mofmind.features.rewards import reward_windows

ROLES = ("owner", "family", "stranger", "none")
EPOCH = pd.Timestamp("2026-10-01")
N_ENROL = 10

Arr = npt.NDArray[Any]


def transition_tensor(cfg: dict[str, Any]) -> Arr:
    """``T[style, band, weekend, from, to]`` hourly transition probabilities."""
    bands = np.array([cfg["bands"][b] for b in ("night", "morning", "day", "evening")])
    mult = np.array([cfg["style_multipliers"][s] for s in cfg["care_styles"]])
    base = mult[:, None, None, :] * bands[None, :, None, :]
    base = np.repeat(base, 2, axis=2)
    base[:, :, 1, 0] *= cfg["weekend_away_factor"]
    base /= base.sum(axis=-1, keepdims=True)
    k = base.shape[-1]
    stick = cfg["stickiness"]
    return np.asarray((1 - stick) * base[:, :, :, None, :] + stick * np.eye(k)[None, None, None, :, :])


def hour_band(hour: int) -> int:
    return int(np.select([hour < 6, hour < 9, hour < 17, hour < 22], [0, 1, 2, 3], 0))


def softmax(x: Arr) -> Arr:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def preferred_gestures(va: Arr, event: Arr, role: Arr, trait: Arr, night: Arr) -> tuple[Arr, Arr]:
    """Rulebook gesture per (emotion quadrant, event, role, personality), plus one alternate."""
    g = {name: i for i, name in enumerate(GESTURES)}
    e = {name: i for i, name in enumerate(EVENTS)}
    v, a = va[:, 0], va[:, 1]
    cheer, shy, energetic = trait == 0, trait == 1, trait == 2
    rough = (event == e["rough_handling"]) | (event == e["upside_down_flip"])
    startle = event == e["startle_noise"]
    stranger = role == ROLES.index("stranger")
    stroke, hug = event == e["stroke_head"], event == e["hug"]
    pat, play = event == e["pat_tap"], event == e["play"]
    picked, down = event == e["picked_up"], event == e["set_down"]
    rules: list[tuple[Arr, str, str]] = [
        (rough & (a > 0.2), "chirp_startle", "freeze"),
        (rough, "freeze", "curl_down"),
        (startle & shy, "freeze", "chirp_startle"),
        (startle, "chirp_startle", "freeze"),
        (stranger & shy, "freeze", "look_around"),
        (stranger & (stroke | hug), "tilt_left", "look_around"),
        (stranger, "look_around", "tilt_left"),
        (v < -0.15, "curl_down", "tilt_left"),
        ((stroke | hug) & night, "chirp_sleepy", "tilt_up_slow"),
        (stroke & cheer, "chirp_happy_short", "nuzzle_left"),
        (stroke, "nuzzle_left", "tilt_up_slow"),
        (hug & (v > 0.3), "chirp_happy_long", "nuzzle_left"),
        (hug, "tilt_up_slow", "nuzzle_left"),
        (pat & cheer, "chirp_happy_short", "tilt_right"),
        (pat, "tilt_right", "chirp_happy_short"),
        (play & energetic, "shake_small", "chirp_happy_long"),
        (play, "chirp_happy_short", "shake_small"),
        (picked, "look_around", "tilt_up_slow"),
        (down, "tilt_left", "curl_down"),
    ]
    conditions = [r[0] for r in rules]
    best = np.select(conditions, [g[r[1]] for r in rules], g["tilt_left"])
    alt = np.select(conditions, [g[r[2]] for r in rules], g["look_around"])
    return best.astype(np.int64), alt.astype(np.int64)


class Cast:
    """Which speakers play owner, family and stranger in every household."""

    def __init__(
        self, prosody: pd.DataFrame, splits: Arr, styles: Arr, cfg: dict[str, Any], rng: np.random.Generator
    ):
        ordered = prosody.sort_values(["speaker_id", "clip_id"])
        rank = ordered.groupby("speaker_id", observed=True).cumcount()
        self.enrolment = ordered[rank < N_ENROL]
        live = ordered[rank >= N_ENROL]
        speakers = sorted(ordered["speaker_id"].astype(str).unique())
        self.speakers = np.array(speakers)
        code = {s: i for i, s in enumerate(speakers)}
        live_code = live["speaker_id"].astype(str).map(code).to_numpy()
        order = np.argsort(live_code, kind="stable")
        self.clips = live["clip_id"].to_numpy()[order]
        self.clip_count = np.bincount(live_code, minlength=len(speakers))
        self.clip_start = np.concatenate([[0], np.cumsum(self.clip_count)[:-1]])
        speaker_split = ordered.drop_duplicates("speaker_id").set_index("speaker_id")["split"].astype(str)

        h = len(splits)
        family_size = np.array([cfg["family_members"][cfg["care_styles"][s]] for s in styles])
        self.owner = np.zeros(h, np.int64)
        self.family = np.zeros((h, 3), np.int64)
        self.strangers = np.zeros((h, 6), np.int64)
        pools = {
            name: rng.permutation([code[s] for s in speakers if speaker_split[s] == name])
            for name in ("train", "val", "test")
        }
        used = {name: 0 for name in pools}
        for i in range(h):  # cast assignment, not a data loop
            pool = pools[splits[i]]
            owner = pool[used[splits[i]] % len(pool)]
            used[splits[i]] += 1
            others = rng.permutation(pool[pool != owner])
            self.owner[i] = owner
            self.family[i] = np.resize(others[: family_size[i]], 3)
            self.strangers[i] = np.resize(others[family_size[i] : family_size[i] + 6], 6)

    def clip_for(self, speaker: Arr, u: Arr) -> Arr:
        return np.asarray(
            self.clips[self.clip_start[speaker] + (u * self.clip_count[speaker]).astype(np.int64)]
        )


class TouchBank:
    """Real CoST captures grouped by (subject split, Moflin event, variant)."""

    def __init__(self, tactile: pd.DataFrame) -> None:
        event = tactile["moflin_event"].astype(str).map({n: i for i, n in enumerate(TOUCH_EVENTS)}).to_numpy()
        split = tactile["split"].astype(str).map({"train": 0, "val": 1, "test": 2}).to_numpy()
        variant = tactile["variant"].astype(str).map({"gentle": 0, "normal": 1, "rough": 2}).to_numpy()
        key = split * 15 + event * 3 + variant
        order = np.argsort(key, kind="stable")
        self.ids = tactile["touch_id"].to_numpy()[order]
        self.count = np.bincount(key, minlength=45)
        self.start = np.concatenate([[0], np.cumsum(self.count)[:-1]])

    def pick(self, split: Arr, event: Arr, variant: Arr, u: Arr) -> tuple[Arr, Arr]:
        base = split * 15 + event * 3
        # fall back to any available variant of the same event
        missing = self.count[base + variant] == 0
        fallback = np.argmax(self.count[base[:, None] + np.arange(3)[None, :]], axis=1)
        variant = np.where(missing, fallback, variant)
        key = base + variant
        return self.ids[self.start[key] + (u * self.count[key]).astype(np.int64)], variant


def simulate(
    prosody: pd.DataFrame, tactile: pd.DataFrame, cfg: dict[str, Any] | None = None
) -> dict[str, pd.DataFrame]:
    """Run the rulebook and return events, voice, milestones and households tables."""
    cfg = cfg or load_config("rulebook")
    rng = np.random.default_rng(cfg["seed"])
    splits = np.repeat(list(cfg["households"]), list(cfg["households"].values()))
    h = len(splits)
    split_code = np.array([{"train": 0, "val": 1, "test": 2}[s] for s in splits])
    styles = np.arange(h) % len(cfg["care_styles"])
    cast = Cast(prosody, splits, styles, cfg, rng)
    bank = TouchBank(tactile)

    states = cfg["states"]
    trans = transition_tensor(cfg)
    slot_p = np.array([cfg["slot_probability"][s] for s in states])
    mix = np.array([[cfg["event_mix"].get(s, {}).get(e, 0.0) for e in EVENTS] for s in states])
    mix = mix / np.maximum(mix.sum(axis=1, keepdims=True), 1e-9)
    mix_cdf = np.cumsum(mix, axis=1)
    role_cdf = np.cumsum([cfg["role_mix"][s] for s in cfg["care_styles"]], axis=1)[styles]

    delta = np.array([cfg["deltas"][e] for e in EVENTS])
    role_scale = np.array([cfg["role_scale"][r] for r in ROLES])
    tau = np.array(cfg["tau_minutes"])
    attractor = np.array(cfg["attractor"])
    pcfg = cfg["personality"]
    w = np.array(pcfg["W"])
    bias = rng.normal(0.0, pcfg["household_bias_std"], (h, 4))
    gcfg = cfg["gestures"]

    state = np.full(h, states.index("sleep"))
    emotion = np.zeros((h, 2))
    last_t = np.zeros(h)  # minutes since start
    persona = np.full((h, 4), 0.25)
    events: list[pd.DataFrame] = []
    voices: list[pd.DataFrame] = []
    milestones: list[pd.DataFrame] = []
    ids = np.arange(h)

    def emit(mask: Arr, seconds: Arr, **columns: Arr) -> None:
        frame = {"household_id": ids[mask], "seconds": seconds[mask]}
        frame |= {k: v[mask] for k, v in columns.items()}
        events.append(pd.DataFrame(frame))

    for day in range(1, cfg["days"] + 1):
        weekend = int(day % 7 in (6, 0))
        praise = np.zeros(h)
        rough_n = np.zeros(h)
        play_n = np.zeros(h)
        soothe_n = np.zeros(h)
        total_n = np.zeros(h)
        kinds = np.zeros((h, len(EVENTS)))
        last_day_min = np.full(h, 7 * 60.0)
        longest_gap = np.zeros(h)
        for hour in range(24):
            probs = trans[styles, hour_band(hour), weekend, state]
            state = (rng.random(h)[:, None] > np.cumsum(probs, axis=1)).sum(axis=1).clip(0, len(states) - 1)
            offsets = np.sort(rng.uniform(0, 3500, (h, 3)), axis=1)
            offsets = offsets + np.arange(3) * 30.0  # keep slots at least 30 s apart
            fires = rng.random((h, 3)) < slot_p[state][:, None]
            for slot in range(3):
                mask = fires[:, slot]
                if not mask.any():
                    continue
                seconds = ((day - 1) * 86400 + hour * 3600 + offsets[:, slot]).round()
                now = seconds / 60
                event = (rng.random(h)[:, None] > mix_cdf[state]).sum(axis=1).clip(0, len(EVENTS) - 1)
                who = (rng.random(h)[:, None] > role_cdf).sum(axis=1).clip(0, 2)
                speaker = np.select(
                    [who == 0, who == 1],
                    [cast.owner, cast.family[ids, rng.integers(0, 3, h)]],
                    cast.strangers[ids, rng.integers(0, 6, h)],
                )
                voiced = rng.random(h) < cfg["voice_probability"]
                role = np.where(voiced, who, ROLES.index("none"))
                clip = cast.clip_for(speaker, rng.random(h))

                is_touch = event < len(TOUCH_EVENTS)
                rough_state = state == states.index("rough")
                gentle_p = np.where(state == states.index("soothe"), 0.6, 0.25)
                variant = np.where(rough_state, 2, np.where(rng.random(h) < gentle_p, 0, 1))
                variant = np.where(event == EVENTS.index("rough_handling"), 2, variant)
                touch_event = np.where(is_touch, event, 0)
                # A rough capture maps to rough_handling, so soft events use gentle/normal only.
                variant = np.where(
                    (touch_event != EVENTS.index("rough_handling")) & (variant == 2), 1, variant
                )
                touch_id, variant = bank.pick(split_code, touch_event, variant, rng.random(h))
                touch_id = np.where(is_touch, touch_id, np.full(h, None))

                decay = np.exp(-(now - last_t)[:, None] / tau[None, :])
                rest = persona @ attractor.T
                emotion_now = rest + (emotion - rest) * decay
                change = delta[event] * np.where(delta[event] > 0, role_scale[role][:, None], 1.0)
                change += np.where((is_touch & (variant == 0))[:, None], np.array(cfg["gentle_bonus"]), 0.0)
                change += np.where(
                    (role == ROLES.index("stranger"))[:, None], np.array(cfg["stranger_offset"]), 0.0
                )
                after = np.clip(emotion_now + change, -1.0, 1.0)

                night = np.full(h, hour >= 21 or hour < 6)
                best, alt = preferred_gestures(after, event, role, persona.argmax(axis=1), night)
                took_best = rng.random(h) < gcfg["preferred_probability"]
                gesture = np.where(took_best, best, alt)

                posture = np.select(
                    [event == EVENTS.index("upside_down_flip"), (event == 1) | (event == 7), event == 4],
                    [POSTURES.index("upside_down"), POSTURES.index("held"), POSTURES.index("tilted")],
                    POSTURES.index("upright"),
                )
                base_lux = [2.0, 180.0, 320.0, 120.0][hour_band(hour)]
                lux = (base_lux * rng.lognormal(0.0, 0.35, h)).astype(np.float32)
                loud = np.where(
                    event == EVENTS.index("startle_noise"), 78.0, np.where(rough_state, 62.0, 42.0)
                )
                noise = (loud + rng.normal(0, 4, h)).astype(np.float32)
                emit(
                    mask,
                    seconds,
                    event=event,
                    touch_id=touch_id,
                    posture=posture,
                    lux=lux,
                    noise_db=noise,
                    target_v=after[:, 0].astype(np.float32),
                    target_a=after[:, 1].astype(np.float32),
                    target_gesture=gesture,
                )
                vmask = mask & voiced
                voices.append(
                    pd.DataFrame(
                        {
                            "household_id": ids[vmask],
                            "seconds": seconds[vmask] + rng.uniform(0.0, 1.8, int(vmask.sum())).round(3),
                            "clip_id": clip[vmask],
                            "speaker_role": np.array(ROLES)[who[vmask]],
                        }
                    )
                )

                emotion = np.where(mask[:, None], after, emotion)
                last_t = np.where(mask, now, last_t)
                is_rough = np.isin(event, [EVENTS.index("rough_handling"), EVENTS.index("upside_down_flip")])
                praise_p = np.where(
                    took_best, gcfg["praise_probability"]["preferred"], gcfg["praise_probability"]["other"]
                )
                praised = mask & ~is_rough & (role != ROLES.index("stranger")) & (rng.random(h) < praise_p)
                if praised.any():
                    answer = np.where(rng.random(h) < 0.75, EVENTS.index("stroke_head"), EVENTS.index("hug"))
                    ans_id, _ = bank.pick(split_code, answer, rng.integers(0, 2, h), rng.random(h))
                    ans_seconds = seconds + rng.uniform(2.0, 9.0, h).round(3)
                    emit(
                        praised,
                        ans_seconds,
                        event=answer,
                        touch_id=ans_id,
                        posture=np.zeros(h, np.int64),
                        lux=lux,
                        noise_db=noise,
                        target_v=np.clip(after[:, 0] + delta[answer, 0], -1, 1).astype(np.float32),
                        target_a=np.clip(after[:, 1] + delta[answer, 1], -1, 1).astype(np.float32),
                        target_gesture=gesture,
                    )
                    emotion = np.where(praised[:, None], np.clip(after + delta[answer], -1, 1), emotion)

                praise += praised
                rough_n += mask & is_rough
                play_n += mask & (event == EVENTS.index("play"))
                soothe_n += mask & ((event == 0) | (event == 1))
                total_n += mask
                kinds[ids, event] += mask
                minute = hour * 60 + offsets[:, slot] / 60
                daytime = mask & (minute >= 7 * 60) & (minute <= 22 * 60)
                longest_gap = np.where(daytime, np.maximum(longest_gap, minute - last_day_min), longest_gap)
                last_day_min = np.where(daytime, minute, last_day_min)

        neglect_hours = np.maximum(longest_gap, 22 * 60 - last_day_min) / 60
        share = kinds / np.maximum(kinds.sum(axis=1, keepdims=True), 1)
        variety = -(share * np.log(np.maximum(share, 1e-9))).sum(axis=1) / np.log(len(EVENTS))
        summary = np.stack(
            [
                np.minimum(praise / 8, 1.5),
                np.clip((neglect_hours - 3) / 9, 0, 1.5),
                np.minimum(rough_n / 3, 1.5),
                np.minimum(play_n / 6, 1.5),
                np.minimum(soothe_n / 10, 1.5),
                variety * np.minimum(total_n / 10, 1.0),
            ],
            axis=1,
        )
        gate = pcfg["g0"] * np.exp(-day / pcfg["decay_days"])
        persona = (1 - gate) * persona + gate * softmax((summary @ w.T + bias) / pcfg["temperature"])
        milestones.append(
            pd.DataFrame(
                {
                    "household_id": ids,
                    "day": day,
                    **{f"p_{t}": persona[:, i].astype(np.float32) for i, t in enumerate(TRAITS)},
                    "attachment_stage": attachment_stage(day),
                    "stress_index": (rough_n / np.maximum(total_n, 1)).astype(np.float32),
                    "neglect_hours": neglect_hours.astype(np.float32),
                }
            )
        )

    raw = pd.concat(events, ignore_index=True)
    voice = pd.concat(voices, ignore_index=True)
    for table in (raw, voice):
        table["ts"] = (EPOCH + pd.to_timedelta(table["seconds"], unit="s")).astype("datetime64[ms]")
    raw["day"] = (raw["seconds"] // 86400 + 1).astype(np.int16)
    raw["event"] = np.array(EVENTS)[raw["event"].to_numpy()]
    raw["posture"] = np.array(POSTURES)[raw["posture"].to_numpy()]
    raw["target_gesture"] = np.array(GESTURES)[raw["target_gesture"].to_numpy()]
    households = pd.DataFrame(
        {
            "household_id": ids,
            "split": splits,
            "care_style": np.array(cfg["care_styles"])[styles],
            "owner_speaker": cast.speakers[cast.owner],
        }
    )
    return {
        "events": raw.drop(columns="seconds"),
        "voice": voice.drop(columns="seconds"),
        "milestones": pd.concat(milestones, ignore_index=True),
        "households": households,
        "enrolment": households.merge(
            cast.enrolment[["speaker_id", "clip_id"]].astype({"speaker_id": str}),
            left_on="owner_speaker",
            right_on="speaker_id",
        )[["household_id", "clip_id"]],
    }


def build_episodes(events: pd.DataFrame, voice: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reward windows, voice alignment and episode aggregation."""
    ordered = events.sort_values(["household_id", "ts"], kind="stable")
    aligned = align_voice(reward_windows(ordered), voice)
    aligned = assign_episodes(aligned)
    grouped = aligned.groupby("episode_id", sort=False)
    episodes = grouped.agg(
        household_id=("household_id", "first"),
        day=("day", "first"),
        start_ts=("ts", "min"),
        end_ts=("ts", "max"),
        clip_id=("clip_id", "first"),
        speaker_role=("speaker_role", "first"),
        event=("event", "first"),
        touch_id=("touch_id", "first"),
        posture=("posture", "first"),
        lux=("lux", "first"),
        noise_db=("noise_db", "first"),
        va_v=("target_v", "first"),
        va_a=("target_a", "first"),
        target_gesture=("target_gesture", "first"),
        reward=("reward", "first"),
    ).reset_index()
    episodes["speaker_role"] = episodes["speaker_role"].fillna("none")
    episodes = episodes.sort_values(["household_id", "start_ts"], kind="stable").reset_index(drop=True)
    return aligned, episodes


def build(store: Path = STORE, cfg: dict[str, Any] | None = None) -> dict[str, int]:
    prosody = pd.read_parquet(store / "owners_and_strangers_prosody.parquet")
    tactile = pd.read_parquet(
        store / "tactile_interaction_sequences.parquet",
        columns=["touch_id", "moflin_event", "variant", "split"],
    )
    tables = simulate(prosody, tactile, cfg)
    events, episodes = build_episodes(tables.pop("events"), tables.pop("voice"))
    episodes = EPISODES.validate(episodes)

    first_role = tables["households"].drop_duplicates("owner_speaker").set_index("owner_speaker")
    prosody["household_id"] = (
        prosody["speaker_id"].astype(str).map(first_role["household_id"]).astype("Int16")
    )
    prosody["role"] = pd.Categorical(np.where(prosody["household_id"].notna(), "owner", "stranger"))
    prosody.to_parquet(store / "owners_and_strangers_prosody.parquet", index=False)

    keep = ["household_id", "day", "ts", "event", "touch_id", "posture", "lux", "noise_db"]
    out = events[keep].astype({"event": "category", "posture": "category", "household_id": "int16"})
    out.to_parquet(store / "tactile_posture_events.parquet", index=False)
    episodes.astype(
        {"event": "category", "posture": "category", "speaker_role": "category", "target_gesture": "category"}
    ).to_parquet(store / "interaction_episodes.parquet", index=False)
    tables["milestones"].astype({"attachment_stage": "category"}).to_parquet(
        store / "personality_milestones.parquet", index=False
    )
    tables["households"].to_parquet(store / "households.parquet", index=False)
    tables["enrolment"].to_parquet(store / "enrolment.parquet", index=False)

    from mofmind.data.replay import write_shards

    write_shards(episodes, tables["milestones"], tables["households"], store / "replay")
    return {"events": len(out), "episodes": len(episodes), "households": len(tables["households"])}
