from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.orm import Session

from app.ai.llm import get_llm
from app.db.session import get_session
from app.errors import REQUEST_ERRORS, error_info
from app.schemas.ask import ChatRequest, ChatResponse
from app.services.rag import answer

router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[ChatGoogleGenerativeAI, Depends(get_llm)],
    session: Annotated[Session, Depends(get_session)],
) -> ChatResponse:
    try:
        return ChatResponse(answer=answer(payload.question, llm, session))
    except REQUEST_ERRORS as exc:
        status, detail = error_info(exc)
        raise HTTPException(status_code=status, detail=detail) from exc
