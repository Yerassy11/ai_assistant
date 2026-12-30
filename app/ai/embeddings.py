from enum import StrEnum
from google import genai
from google.genai import types
from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(
        api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=30000)
    ) as client:
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=settings.embedding_dimensions
            ),
        )
    vectors = [item.values for item in response.embeddings or []]
    if len(vectors) != len(texts) or any(
        not v or len(v) != settings.embedding_dimensions for v in vectors
    ):
        raise ValueError("Gemini вернул неполный набор векторов")
    return vectors
