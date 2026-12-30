from collections.abc import Iterator
from sqlalchemy import create_engine, DDL
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.db.models import Base

url = make_url(settings.database_url).set(drivername="postgresql+psycopg")
engine = create_engine(url, pool_pre_ping=True)
SessionLocal = sessionmaker(engine)


def get_session() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session


def init_db() -> None:
    with engine.begin() as conn:
        conn.execute(DDL("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(conn)
