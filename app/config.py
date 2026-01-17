"""
LLaMA-2 RAG using LlamaIndex
Configuration module for LlamaIndex and LLaMA-2 setup.
"""

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings."""

    # Model Configuration
    model_id: str = os.getenv("MODEL_ID", "meta-llama/Llama-2-7b-hf")
    vector_db_type: str = os.getenv("VECTOR_DB_TYPE", "weaviate")
    weaviate_url: str = os.getenv("WEAVIATE_URL", "http://localhost:8080")

    # Application
    environment: str = os.getenv("ENVIRONMENT", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    class Config:
        """Pydantic config."""

        env_file = ".env"
        case_sensitive = False


settings = Settings()
