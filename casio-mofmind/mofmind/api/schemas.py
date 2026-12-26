"""Response models."""

from __future__ import annotations

from pydantic import BaseModel


class SyncResponse(BaseModel):
    accepted: int
    device_day: int


class HealthResponse(BaseModel):
    status: str
    provider: str
    model_loaded: bool
    documents: int
