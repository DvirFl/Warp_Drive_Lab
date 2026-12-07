"""Shared FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Iterator

from sqlmodel import Session

from warp_lab.db import session as db_session


def get_db() -> Iterator[Session]:
    # Reference `db_session.engine` dynamically (not `from ... import
    # engine`) so tests can monkeypatch `warp_lab.db.session.engine` and
    # have it actually take effect here.
    with Session(db_session.engine) as session:
        yield session
