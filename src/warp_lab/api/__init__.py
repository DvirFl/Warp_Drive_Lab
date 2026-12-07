"""FastAPI layer: `warp-lab api` (or `uvicorn warp_lab.api.main:app`).

Exposes the same operations the CLI performs (score/save/browse
candidates, launch+poll search runs, list families) over HTTP. See
main.py for the app, routes/ for endpoints, schemas.py for the Pydantic
contracts, and converters.py for domain-object -> schema translation.
"""
