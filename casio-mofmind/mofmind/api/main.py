"""FastAPI application: lifespan loads the index and agents once."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mofmind.agents.graph import MofLifeAgent
from mofmind.agents.providers import make_provider
from mofmind.agents.tools import TrajectoryStore
from mofmind.api.routes import router
from mofmind.core.paths import MODELS, load_config
from mofmind.rag.retriever import HybridRetriever, build_retriever


@dataclass(slots=True)
class Services:
    store: TrajectoryStore
    agent: MofLifeAgent
    provider_name: str
    model_loaded: bool
    documents: int


def build_services(
    retriever: HybridRetriever | None = None, config: dict[str, Any] | None = None
) -> Services:
    config = config or load_config("agents")
    retriever = retriever or build_retriever()
    store = TrajectoryStore()
    agent = MofLifeAgent(store, retriever, make_provider(config), max_rewrites=config.get("max_rewrites", 2))
    return Services(
        store=store,
        agent=agent,
        provider_name=config.get("provider", "fake"),
        model_loaded=(MODELS / "mofbrain.onnx").exists(),
        documents=len({c.doc_id for c in retriever.index.chunks}),
    )


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_services()
        yield

    app = FastAPI(title="MofLife", version="1.0.0", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the rejected input, which could be speech. Never do that.
        errors = [{"type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    return app


app = create_app()
