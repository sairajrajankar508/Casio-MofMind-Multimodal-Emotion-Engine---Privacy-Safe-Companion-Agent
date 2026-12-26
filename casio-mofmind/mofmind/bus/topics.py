"""Bus topic names."""

from __future__ import annotations

from enum import StrEnum


class Topic(StrEnum):
    LATENT_SNAPSHOT = "latent.snapshot"
    DEVICE_HEALTH = "device.health"
    APP_REQUEST = "app.request"
