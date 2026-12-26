"""Joins replay shards with touch frames, tone vectors and owner enrolment."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import Tensor

from mofmind.data.replay import Batch, iter_replay
from mofmind.features.context import build_context
from mofmind.features.prosody import feature_columns
from mofmind.features.tactile import load_frames
from mofmind.models.network import MofBrainNet

Arr = npt.NDArray[Any]
TOUCH_CLASSES = ("stroke_head", "hug", "pat_tap", "play", "rough_handling")


@dataclass(slots=True)
class Store:
    """Lookup tables kept in RAM (about 100 MB); episodes are streamed."""

    root: Path
    frames: Tensor  # [N+1, 64, 64] float16, row 0 = no touch
    touch_index: pd.Index
    touch_label: Arr
    touch_split: Arr
    prosody: Tensor  # [M+1, 128], row 0 = no voice
    clip_index: pd.Index
    clips: pd.DataFrame  # clip_id, speaker_id, emotion, split
    enrolment: dict[int, Arr]  # household -> prosody rows

    @classmethod
    def load(cls, root: Path) -> Store:
        ids, frames = load_frames(root)
        tactile = pd.read_parquet(
            root / "tactile_interaction_sequences.parquet", columns=["touch_id", "moflin_event", "split"]
        )
        table = pd.read_parquet(root / "owners_and_strangers_prosody.parquet")
        features = table[feature_columns(table)].to_numpy(np.float32)
        clip_index = pd.Index(table["clip_id"])
        enrol = pd.read_parquet(root / "enrolment.parquet")
        rows = {
            int(str(h)): clip_index.get_indexer(g["clip_id"]) + 1 for h, g in enrol.groupby("household_id")
        }
        zero = np.zeros((1, 64, 64), np.float32)
        return cls(
            root=root,
            frames=torch.from_numpy(np.concatenate([zero, frames]).astype(np.float16)),
            touch_index=pd.Index(ids),
            touch_label=tactile["moflin_event"]
            .astype(str)
            .map({n: i for i, n in enumerate(TOUCH_CLASSES)})
            .to_numpy(),
            touch_split=tactile["split"].astype(str).to_numpy(),
            prosody=torch.from_numpy(
                np.concatenate([np.zeros((1, features.shape[1]), np.float32), features])
            ),
            clip_index=clip_index,
            clips=table[["clip_id", "speaker_id", "emotion", "split"]].astype(str),
            enrolment=rows,
        )

    def train_features(self) -> Tensor:
        return self.prosody[1:][torch.from_numpy((self.clips["split"] == "train").to_numpy())]

    @torch.no_grad()
    def centroids(self, net: MofBrainNet) -> dict[int, Tensor]:
        was_training = net.training
        net.eval()
        out = {}
        for house, rows in self.enrolment.items():
            z = net.prosody(self.prosody[torch.from_numpy(rows)])
            mean = z.mean(0)
            out[house] = mean / (mean.norm() + 1e-8)
        net.train(was_training)
        return out

    def tensors(
        self, batch: Batch, centroids: dict[int, Tensor], split_name: str | None = None
    ) -> dict[str, Tensor]:
        """Turn a padded replay batch into model inputs and targets."""
        b, s = batch["day"].shape
        flat = {k: v.reshape(b * s) for k, v in batch.items() if k != "mask"}
        touch_rows = self.touch_index.get_indexer(pd.Index(flat["touch_id"])) + 1
        clip_rows = self.clip_index.get_indexer(pd.Index(flat["clip_id"])) + 1
        context = build_context(
            flat["event"],
            flat["lux"],
            flat["noise_db"],
            flat["posture"],
            flat["hour"],
            flat["gap_min"],
            flat["day"],
        )
        labels = np.where(touch_rows > 0, self.touch_label[np.maximum(touch_rows - 1, 0)], -1)

        def stack(prefix: str) -> Tensor:
            names = ("cheerful", "shy", "energetic", "affectionate")
            return torch.from_numpy(
                np.stack([batch[f"{prefix}_{n}"] for n in names], axis=-1).astype(np.float32)
            )

        houses = batch["household_id"][:, 0]
        return {
            "frames": self.frames[torch.from_numpy(touch_rows)].float().reshape(b, s, 64, 64),
            "context": torch.from_numpy(context).reshape(b, s, 4, 64),
            "prosody": self.prosody[torch.from_numpy(clip_rows)].reshape(b, s, -1),
            "centroid": torch.stack([centroids[int(h)] for h in houses]),
            "pi_prev": stack("prev")[:, 0],
            "day": torch.from_numpy(batch["day"].astype(np.float32)),
            "va": torch.from_numpy(np.stack([batch["va_v"], batch["va_a"]], axis=-1).astype(np.float32)),
            "pi": stack("pi"),
            "gesture": torch.from_numpy(batch["gesture"].astype(np.int64)),
            "reward": torch.from_numpy(batch["reward"].astype(np.float32)),
            "touch_label": torch.from_numpy(labels.astype(np.int64)).reshape(b, s),
            "mask": torch.from_numpy(batch["mask"]),
        }

    def batches(
        self,
        split: str,
        households: int,
        episodes: int,
        centroids: dict[int, Tensor],
        seed: int | None = None,
    ) -> Iterator[dict[str, Tensor]]:
        path = self.root / "replay" / f"{split}.parquet"
        for batch in iter_replay(path, households, episodes, seed):
            yield self.tensors(batch, centroids)
