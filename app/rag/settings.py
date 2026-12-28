"""Validated retrieval settings shared by API workers, import and evaluations."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="POLICY_", extra="ignore"
    )
    documents_only: bool = True
    pdf_dir: Path = Path(__file__).resolve().parents[3] / "files/all_policies"
    index_dir: Path = Path(__file__).resolve().parents[2] / ".document-cache"
    min_cosine: float = Field(default=0.34, ge=0, le=1)
    selection_min_cosine: float = Field(default=0.25, ge=0, le=1)
    hnsw: bool = False


settings = RetrievalSettings()
