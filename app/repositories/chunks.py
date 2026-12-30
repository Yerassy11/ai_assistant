from sqlalchemy import select, inspect
from sqlalchemy.orm import Session
from app.db.models import Chunk


def has_documents(session: Session) -> bool:
    return (
        inspect(session.connection()).has_table(Chunk.__tablename__)
        and session.scalar(select(Chunk.id).limit(1)) is not None
    )


def existing_texts(session: Session, texts: list[str]) -> set[str]:
    return set(session.scalars(select(Chunk.content).where(Chunk.content.in_(texts))))


def add_documents(
    session: Session, texts: list[str], vectors: list[list[float]]
) -> None:
    session.add_all(
        Chunk(content=text, embedding=vector)
        for text, vector in zip(texts, vectors, strict=True)
    )


def search(session: Session, vector: list[float], top_k: int = 3) -> list[dict]:
    distance = Chunk.embedding.cosine_distance(vector)
    query = select(Chunk.id, Chunk.content).order_by(distance, Chunk.id).limit(top_k)
    return [dict(row) for row in session.execute(query).mappings()]
