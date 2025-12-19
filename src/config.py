"""실험 설정 모듈."""

import os
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class ExperimentConfig(BaseSettings):
    """실험 설정."""

    # API 키 (환경변수에서 로드)
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    google_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # 모델 설정
    openai_models: list[str] = Field(default_factory=lambda: ["gpt-4.1-mini"])
    anthropic_models: list[str] = Field(default_factory=lambda: ["claude-sonnet-4-20250514"])
    google_models: list[str] = Field(default_factory=lambda: ["gemini-2.5-flash"])

    # 실험 설정
    sample_size: Literal[20, 50, 164] = 20
    typo_rates: list[float] = Field(default_factory=lambda: [0.0, 0.02, 0.05, 0.10])
    trials_per_condition: int = 5
    timeout_seconds: int = 30
    random_seed: int = 42

    # 경로 설정
    data_dir: str = "data"
    results_dir: str = "results"

    class Config:
        env_file = ".env"
        extra = "ignore"

    def get_all_models(self) -> dict[str, list[str]]:
        """모든 모델 목록 반환."""
        return {
            "openai": self.openai_models,
            "anthropic": self.anthropic_models,
            "google": self.google_models,
        }


# 전역 설정 인스턴스
config = ExperimentConfig()


# 지원되는 모델 목록 (참고용, 2025년 12월 기준)
SUPPORTED_MODELS = {
    "openai": {
        # GPT-5.2 시리즈 (2025년 12월, 최신 flagship)
        "gpt-5.2": ["gpt-5.2", "gpt-5.2-pro"],
        # GPT-5.1 시리즈 (코딩 특화)
        "gpt-5.1": ["gpt-5.1", "gpt-5.1-codex", "gpt-5.1-codex-mini"],
        # GPT-5 시리즈 (2025년 8월)
        "gpt-5": ["gpt-5", "gpt-5-mini", "gpt-5-nano"],
        # GPT-4.1 시리즈 (2025년 4월)
        "gpt-4.1": ["gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"],
        # 레거시
        "gpt-4o": ["gpt-4o"],
        # 추론 모델 (o-series)
        "reasoning": ["o3", "o3-mini", "o4-mini"],
    },
    "anthropic": [
        "claude-opus-4-5-20251101",
        "claude-sonnet-4-20250514",
        "claude-haiku-4-5-20251015",
    ],
    "google": {
        # Gemini 3 시리즈 (2025년 12월, 최신)
        "gemini-3": ["gemini-3-pro-preview", "gemini-3-flash-preview"],
        # Gemini 2.5 시리즈 (stable)
        "gemini-2.5": ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"],
        # Gemini 2.0 시리즈
        "gemini-2.0": ["gemini-2.0-flash", "gemini-2.0-flash-lite"],
    },
}
