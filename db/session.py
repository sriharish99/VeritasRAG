"""Create the SQLite engine and per-operation session factory.

Resolve DB_PATH from the environment or local .env at import time. Relative paths
use the working directory. Cross-thread connection access supports worker-thread
calls on all platforms; callers must still avoid sharing a session concurrently.
"""
import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker


try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_DB_PATH = Path(os.environ.get("DB_PATH", "data/veritasrag.db"))
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

DATABASE_URL = f"sqlite:///{_DB_PATH}"

# Disabling the connection thread check does not make SQLAlchemy sessions thread-safe.
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})


@event.listens_for(engine, "connect")
def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
    """Enforce parent-child relationships on each SQLite connection."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Yield a request-scoped session and close it, releasing any uncommitted transaction."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables() -> None:
    """Create missing tables after registering model metadata; this does not migrate existing tables."""
    import db.models  # noqa: F401 — importing registers all models on Base.metadata

    Base.metadata.create_all(bind=engine)
