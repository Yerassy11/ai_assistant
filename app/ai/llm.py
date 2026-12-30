from langchain_google_genai import ChatGoogleGenerativeAI
from functools import cache
from app.config import settings


@cache
def get_llm():
    return ChatGoogleGenerativeAI(
        model=settings.chat_model,
        api_key=settings.gemini_api_key,
        max_retries=1,
    )
