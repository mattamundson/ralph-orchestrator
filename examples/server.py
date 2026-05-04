"""Minimal deployable FastAPI server exposing the ralph_orchestrator router.

Run locally:
    uvicorn examples.server:app --host 0.0.0.0 --port 8000

Or via Docker:
    docker compose up

Then hit:
    GET  http://localhost:8000/api/agents/health
    GET  http://localhost:8000/api/agents/token-stats?period=daily
"""
from fastapi import FastAPI

from ralph_orchestrator.fastapi_router import create_orchestration_router

app = FastAPI(
    title="ralph-orchestrator",
    description="Production patterns for multi-agent LLM systems.",
    version="0.1.0",
)

app.include_router(create_orchestration_router())


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "ralph-orchestrator",
        "docs": "/docs",
        "health": "/api/agents/health",
    }
