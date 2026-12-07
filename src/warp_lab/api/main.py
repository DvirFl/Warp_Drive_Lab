"""FastAPI app. Run with:  warp-lab api   (or: uvicorn warp_lab.api.main:app)

Exposes the same operations the CLI performs, over HTTP, for the UI (or
external tooling) to call. See routes/ for the actual endpoints; this
file just wires them together plus /health and startup DB init.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from warp_lab.api.routes import candidates, families, runs


@asynccontextmanager
async def lifespan(app: FastAPI):
    from warp_lab.db.session import init_db

    init_db()
    yield


app = FastAPI(
    title="Warp Metric Discovery Lab API",
    description=(
        "Not a claim that FTL is solved — see the /candidates/score endpoint's "
        "validation output and README.md for the caveats every result carries."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(families.router)
app.include_router(candidates.router)
app.include_router(runs.router)


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}
