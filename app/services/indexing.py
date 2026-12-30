from sqlalchemy.orm import Session
from app.ai.embeddings import embed, EmbeddingTaskType
from app.config import BASE_DIR
from app.repositories import chunks


def index_documents(session: Session) -> int:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = list(dict.fromkeys(p.read_text(encoding="utf-8") for p in paths))
    if not texts:
        raise SystemExit("В data/docs нет файлов Markdown.")
    with session.begin():
        existing = chunks.existing_texts(session, texts)
    new = [text for text in texts if text not in existing]
    if not new:
        return 0
    vectors = embed(new, EmbeddingTaskType.RETRIEVAL_DOCUMENT)
    with session.begin():
        chunks.add_documents(session, new, vectors)
    return len(new)
