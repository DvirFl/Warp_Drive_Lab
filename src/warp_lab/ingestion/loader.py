"""Load the known-metrics registry into the database.

``ingest_known_metrics`` always populates ``db.models.Paper`` (citation
metadata, useful on its own for browsing what's been considered).
``score_and_store_implemented`` additionally runs the metrics that DO
have a working ``MetricCandidate`` through the normal scoring pipeline
and stores them as ordinary ``Candidate``/``Score`` rows — so they show
up on the leaderboard right next to generated candidates, for direct
comparison.
"""

from __future__ import annotations

from sqlmodel import Session, select

from warp_lab.db.models import Candidate, Paper
from warp_lab.db.repositories import save_candidate_with_score
from warp_lab.ingestion.known_metrics import KNOWN_METRICS
from warp_lab.metrics.sampling import GridLike
from warp_lab.physics.scoring import score_candidate


def ingest_known_metrics(session: Session, skip_existing: bool = True) -> list[Paper]:
    """Populate the Paper table from KNOWN_METRICS. Idempotent by title
    when skip_existing=True (safe to call on every app startup)."""
    existing_titles = set(session.exec(select(Paper.title)).all()) if skip_existing else set()

    papers: list[Paper] = []
    for entry in KNOWN_METRICS.values():
        if entry.title in existing_titles:
            continue
        paper = Paper(
            title=entry.title, authors=entry.authors, year=entry.year,
            source_url=entry.source_url, abstract=entry.abstract,
            extracted_params=entry.extracted_params,
        )  # fmt: skip
        session.add(paper)
        papers.append(paper)

    if papers:
        session.commit()
        for p in papers:
            session.refresh(p)
    return papers


def score_and_store_implemented(
    session: Session, grid: GridLike | None = None
) -> list[tuple[str, Candidate]]:
    """Score every registry entry that has a candidate_factory and store
    it, labeled with its registry key so it's traceable back to the
    citation. Returns (registry_key, saved Candidate row) pairs."""
    results = []
    for key, entry in KNOWN_METRICS.items():
        if entry.candidate_factory is None:
            continue
        candidate = entry.candidate_factory()
        candidate.label = f"literature:{key}"
        score = score_candidate(candidate, grid=grid)
        row, _score_row, _descriptor_row = save_candidate_with_score(session, candidate, score)
        results.append((key, row))
    return results
