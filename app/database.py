import os

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

# Production: set DATABASE_URL to a hosted Postgres database (e.g. Neon) so short
# links survive restarts. Render's free disk is wiped on every restart/redeploy,
# which is why a local SQLite file can't be used there.
# Local development: leave it unset to use a SQLite file next to the app.
SQLALCHEMY_DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./qrcodes.db").strip()

# Many hosts hand out "postgres://", which SQLAlchemy no longer accepts.
if SQLALCHEMY_DATABASE_URL.startswith("postgres://"):
    SQLALCHEMY_DATABASE_URL = "postgresql://" + SQLALCHEMY_DATABASE_URL[len("postgres://"):]

IS_SQLITE = SQLALCHEMY_DATABASE_URL.startswith("sqlite")

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False} if IS_SQLITE else {},
    # Hosted Postgres closes idle connections; check before reuse instead of erroring.
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def add_missing_columns() -> None:
    """Tiny migration: add columns introduced after a database was first created.

    create_all() only creates missing tables, never missing columns, so an existing
    database (like a local qrcodes.db) needs these added by hand.
    """
    blob = "BLOB" if IS_SQLITE else "BYTEA"
    wanted = {"qr_codes": {"photo_data": blob}}
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, columns in wanted.items():
            if not insp.has_table(table):
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            for name, sql_type in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))
