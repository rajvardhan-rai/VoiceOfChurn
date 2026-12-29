"""Configuration settings for VoiceOfChurn."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = Path(__file__).resolve().parents[2] / "data"

    # Processed artifacts
    raw_dir: Path = Path(__file__).resolve().parents[2] / "data" / "raw"
    processed_dir: Path = Path(__file__).resolve().parents[2] / "data" / "processed"
    sample_dir: Path = Path(__file__).resolve().parents[2] / "data" / "sample"

    # LLM configuration
    voiceofchurn_llm_provider: str = "auto"  # auto | gemini | openai | ollama | deterministic
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-flash-lite-latest"

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # Embedding backend: auto | fastembed | lsa
    voiceofchurn_embedding_backend: str = "auto"
    voiceofchurn_embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Retrieval defaults
    default_top_k: int = 8
    rrf_k: int = 60

    # Frontend / API
    voiceofchurn_api_url: str = "http://localhost:8000"


settings = Settings()
