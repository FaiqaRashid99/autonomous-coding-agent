"""
FastAPI entry point for the Multi-Agent Autonomous Coding Agent system.

Run with:
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_stream import router as stream_router
from app.api.routes_tasks import router as tasks_router
from app.config import settings
from app.core.logging_utils import get_logger

logger = get_logger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Autonomous Coding Agent API. Provider=%s Workspace=%s",
                settings.llm_provider, settings.workspace_path)
    yield
    logger.info("Shutting down Autonomous Coding Agent API.")


app = FastAPI(
    title="Multi-Agent Autonomous Coding Agent",
    description=(
        "A production-grade multi-agent system (Planner, Coder, Tester, Reviewer, Debugger, "
        "Coordinator) that autonomously plans, implements, tests, reviews, and improves code "
        "toward a stated goal, orchestrated with LangGraph and backed by MCP-style tool servers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tasks_router)
app.include_router(stream_router)

# Dashboard UI (static single-page app) — served at /app so it doesn't collide
# with the API's own root ("/") metadata endpoint.
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/app", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/", tags=["meta"])
async def root() -> dict:
    return {
        "service": "autonomous-coding-agent",
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "docs": "/docs",
        "dashboard": "/app",
    }


@app.get("/health", tags=["meta"])
async def health() -> dict:
    return {"status": "healthy"}
