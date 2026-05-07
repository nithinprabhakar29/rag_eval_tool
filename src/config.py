"""
Application configuration loaded from environment variables / .env file.
"""
import logging
import sys
from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    google_api_key: str
    gemini_chat_model: str = "gemini-1.5-flash"
    gemini_embedding_model: str = "models/text-embedding-004"
    chroma_persist_path: str = "./chroma_db"
    data_dir: str = "./data"
    chunk_size: int = 500
    chunk_overlap: int = 50
    retriever_k: int = 3
    max_faithfulness_retries: int = 3
    context_relevance_threshold: float = 0.5
    # Set this higher to make the "Self-Correction" loop easier to trigger during testing
    faithfulness_threshold: float = 0.8
    answer_relevance_threshold: float = 0.5

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        # Don't let Pydantic claim the GEMINI_*  prefix and confuse anything else
        "extra": "ignore",
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a consistent format for the whole application."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.basicConfig(level=level, handlers=[handler], force=True)
