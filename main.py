import argparse

from app.ai.llm import get_llm
from app.db.session import SessionLocal, init_db
from app.errors import REQUEST_ERRORS, error_info
from app.services.indexing import index_documents
from app.services.rag import answer


def main():
    parser = argparse.ArgumentParser(description="Поиск по документам из data/docs")
    parser.add_argument(
        "--index", action="store_true", help="Добавить документы в базу и выйти"
    )
    if parser.parse_args().index:
        init_db()
        with SessionLocal() as session:
            print(f"Добавлено документов: {index_documents(session)}")
        return

    llm = get_llm()
    while True:
        try:
            question = input("Вопрос (Enter для выхода): ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not question:
            return
        try:
            with SessionLocal() as session:
                print(answer(question, llm, session), "\n")
        except REQUEST_ERRORS as exc:
            print(error_info(exc)[1])


if __name__ == "__main__":
    try:
        main()
    except REQUEST_ERRORS as exc:
        raise SystemExit(error_info(exc)[1]) from None
