"""SQLAlchemy database engine and session management."""

from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _build_engine():
    settings = get_settings()
    db_url = settings.database_url
    # Normalize postgres:// or postgresql:// to SQLAlchemy 2 + psycopg3 driver
    # (Dockerfile installs psycopg[binary], not psycopg2).
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+psycopg://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)

    connect_args = {}
    if db_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    elif db_url.startswith("postgresql+psycopg") and ":6543" in db_url:
        # Supabase Transaction Pooler (PgBouncer) requires disabling server-side prepared statements
        connect_args = {"prepare_threshold": None}

    engine = create_engine(
        db_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if db_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, _record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _run_safe_migrations(target_engine) -> None:
    """
    Non-destructive schema migration compatible with both SQLite and PostgreSQL.
    Adds revision-tracking and unique normalized-title columns and backfills
    existing historical rows without deleting or overwriting original data.
    """
    import logging
    import re
    from sqlalchemy import inspect, text

    log = logging.getLogger("truepixel.migration")
    insp = inspect(target_engine)
    if "analysis_sessions" not in insp.get_table_names():
        return

    existing_cols = {c["name"] for c in insp.get_columns("analysis_sessions")}
    dialect = target_engine.dialect.name

    add_statements = []
    if "normalized_title" not in existing_cols:
        add_statements.append("ALTER TABLE analysis_sessions ADD COLUMN normalized_title VARCHAR(220)")
    if "parent_analysis_id" not in existing_cols:
        add_statements.append("ALTER TABLE analysis_sessions ADD COLUMN parent_analysis_id VARCHAR(32)")
    if "root_analysis_id" not in existing_cols:
        add_statements.append("ALTER TABLE analysis_sessions ADD COLUMN root_analysis_id VARCHAR(32)")
    if "revision_number" not in existing_cols:
        add_statements.append("ALTER TABLE analysis_sessions ADD COLUMN revision_number INTEGER NOT NULL DEFAULT 1")

    with target_engine.begin() as conn:
        for stmt in add_statements:
            log.info("Applying non-destructive migration: %s", stmt)
            conn.execute(text(stmt))

    # Backfill normalized_title, root_analysis_id, revision_number safely via ORM
    ws_re = re.compile(r"\s+")
    from app.database.models import AnalysisSession
    db = SessionLocal()
    try:
        rows = (
            db.query(AnalysisSession)
            .order_by(AnalysisSession.workspace_id.asc(), AnalysisSession.created_at.asc(), AnalysisSession.id.asc())
            .all()
        )
        seen_per_ws = {}
        changed = 0
        for row in rows:
            ws_seen = seen_per_ws.setdefault(row.workspace_id, set())
            base_norm = ws_re.sub(" ", (row.title or "").strip()).lower()[:220] or "analysis"

            # Keep first occurrence unchanged; append predictable suffix only on historical collisions
            if base_norm in ws_seen:
                orig_title = row.title
                stem = ws_re.sub(" ", (row.title or "").strip())[:185] or "Analysis"
                idx = 2
                while True:
                    cand = f"{stem} ({idx})"
                    cand_norm = ws_re.sub(" ", cand.strip()).lower()[:220]
                    if cand_norm not in ws_seen:
                        meta = dict(row.metadata_json or {})
                        meta.setdefault("original_title", orig_title)
                        row.metadata_json = meta
                        row.title = cand
                        row.normalized_title = cand_norm
                        ws_seen.add(cand_norm)
                        log.info("Deduplicated legacy title for %s: %r -> %r (original preserved in metadata_json)", row.id[:8], orig_title, cand)
                        changed += 1
                        break
                    idx += 1
            else:
                if row.normalized_title != base_norm:
                    row.normalized_title = base_norm
                    changed += 1
                ws_seen.add(base_norm)

            if not row.root_analysis_id:
                row.root_analysis_id = row.id
                changed += 1
            if not row.revision_number or row.revision_number < 1:
                row.revision_number = 1
                changed += 1

        if changed:
            db.commit()
            log.info("Migration backfill updated %d field(s) across historical records.", changed)
    finally:
        db.close()

    # Ensure unique index exists on both SQLite and PostgreSQL
    with target_engine.begin() as conn:
        if dialect == "sqlite":
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_analysis_ws_norm_title "
                    "ON analysis_sessions (workspace_id, normalized_title)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_analysis_sessions_root "
                    "ON analysis_sessions (root_analysis_id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_analysis_sessions_ws_media "
                    "ON analysis_sessions (workspace_id, media_type)"
                )
            )
        else:
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_analysis_ws_norm_title "
                    "ON analysis_sessions (workspace_id, normalized_title)"
                )
            )


def init_db() -> None:
    from app.database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    _run_safe_migrations(engine)
