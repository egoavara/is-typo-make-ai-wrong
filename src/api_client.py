"""통합 AI API 클라이언트 모듈.

OpenAI, Anthropic, Google API를 통합 인터페이스로 제공합니다.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

import anthropic
import openai
from google import genai
from google.genai import types

from .config import config


class Provider(str, Enum):
    """AI 제공자."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"


@dataclass
class GenerationResult:
    """코드 생성 결과."""

    provider: Provider
    model: str
    prompt: str
    completion: str
    tokens_input: int
    tokens_output: int
    latency_ms: float
    error: str | None = None


class BaseClient(ABC):
    """AI 클라이언트 기본 클래스."""

    @abstractmethod
    def generate_code(self, prompt: str, model: str) -> GenerationResult:
        """코드 생성.

        Args:
            prompt: 프롬프트 (함수 시그니처 + docstring)
            model: 모델 이름

        Returns:
            생성 결과
        """
        pass


class OpenAIClient(BaseClient):
    """OpenAI API 클라이언트."""

    # GPT-5 계열 모델 (max_completion_tokens 사용 필요)
    GPT5_MODELS = {"gpt-5", "gpt-5.1", "gpt-5.2"}
    MAX_RETRIES = 5
    BASE_DELAY = 1.0

    def __init__(self, api_key: str | None = None):
        self.client = openai.OpenAI(api_key=api_key or config.openai_api_key)

    def _is_gpt5_model(self, model: str) -> bool:
        """GPT-5 계열 모델인지 확인."""
        model_lower = model.lower()
        return any(gpt5 in model_lower for gpt5 in self.GPT5_MODELS)

    def generate_code(self, prompt: str, model: str) -> GenerationResult:
        start_time = time.perf_counter()
        error = None
        completion = ""
        tokens_input = 0
        tokens_output = 0

        system_message = (
            "You are a Python coding assistant. "
            "Complete the given function by providing the full implementation. "
            "Output the complete function including the signature and docstring. "
            "Do not include markdown code blocks or explanations."
        )

        # max_tokens: 충분히 크게 설정
        max_tokens = 8192

        # Rate limit 재시도 (exponential backoff)
        for attempt in range(self.MAX_RETRIES):
            try:
                # GPT-5 계열은 max_completion_tokens 사용, temperature 미지원
                if self._is_gpt5_model(model):
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system_message},
                            {"role": "user", "content": prompt},
                        ],
                        max_completion_tokens=max_tokens,
                    )
                else:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system_message},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.0,
                        max_tokens=max_tokens,
                    )

                completion = response.choices[0].message.content or ""
                tokens_input = response.usage.prompt_tokens if response.usage else 0
                tokens_output = response.usage.completion_tokens if response.usage else 0
                error = None
                break

            except Exception as e:
                error = str(e)
                # Rate limit 에러인 경우 재시도
                if "429" in error or "rate_limit" in error.lower():
                    if attempt < self.MAX_RETRIES - 1:
                        delay = self.BASE_DELAY * (2 ** attempt)
                        time.sleep(delay)
                        continue
                break

        latency_ms = (time.perf_counter() - start_time) * 1000

        return GenerationResult(
            provider=Provider.OPENAI,
            model=model,
            prompt=prompt,
            completion=completion,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            latency_ms=latency_ms,
            error=error,
        )


class AnthropicClient(BaseClient):
    """Anthropic API 클라이언트."""

    def __init__(self, api_key: str | None = None):
        self.client = anthropic.Anthropic(api_key=api_key or config.anthropic_api_key)

    def generate_code(self, prompt: str, model: str) -> GenerationResult:
        start_time = time.perf_counter()
        error = None
        completion = ""
        tokens_input = 0
        tokens_output = 0

        try:
            system_message = (
                "You are a Python coding assistant. "
                "Complete the given function by providing the full implementation. "
                "Output the complete function including the signature and docstring. "
                "Do not include markdown code blocks or explanations."
            )

            response = self.client.messages.create(
                model=model,
                max_tokens=8192,
                system=system_message,
                messages=[{"role": "user", "content": prompt}],
            )

            if response.content and len(response.content) > 0:
                completion = response.content[0].text

            tokens_input = response.usage.input_tokens
            tokens_output = response.usage.output_tokens

        except Exception as e:
            error = str(e)

        latency_ms = (time.perf_counter() - start_time) * 1000

        return GenerationResult(
            provider=Provider.ANTHROPIC,
            model=model,
            prompt=prompt,
            completion=completion,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            latency_ms=latency_ms,
            error=error,
        )


class GoogleClient(BaseClient):
    """Google Gemini API 클라이언트."""

    MAX_RETRIES = 5
    BASE_DELAY = 2.0  # 초기 대기 시간 (초)

    def __init__(self, api_key: str | None = None):
        self.client = genai.Client(api_key=api_key or config.google_api_key)

    def _is_pro_model(self, model: str) -> bool:
        """Pro 모델인지 확인 (thinking 토큰 사용)."""
        return "pro" in model.lower()

    def generate_code(self, prompt: str, model: str) -> GenerationResult:
        start_time = time.perf_counter()
        error = None
        completion = ""
        tokens_input = 0
        tokens_output = 0

        system_instruction = (
            "You are a Python coding assistant. "
            "Complete the given function by providing the full implementation. "
            "Output the complete function including the signature and docstring. "
            "Do not include markdown code blocks or explanations."
        )

        # 충분히 크게 설정
        max_tokens = 8192

        # Rate limit 재시도 (exponential backoff)
        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.0,
                        max_output_tokens=max_tokens,
                    ),
                )

                # 응답 내용 추출
                if response.candidates:
                    candidate = response.candidates[0]
                    # content.parts에서 텍스트 추출
                    if hasattr(candidate, 'content') and candidate.content:
                        parts = candidate.content.parts
                        if parts:
                            completion = "".join(
                                p.text for p in parts if hasattr(p, 'text') and p.text
                            )

                    # finish_reason 확인
                    if hasattr(candidate, 'finish_reason') and candidate.finish_reason:
                        reason = str(candidate.finish_reason)
                        # SAFETY, RECITATION 등 실제 차단만 에러 처리
                        if 'SAFETY' in reason or 'RECITATION' in reason or 'BLOCKLIST' in reason:
                            error = f"Blocked: {reason}"
                        elif 'MAX_TOKENS' in reason and not completion:
                            error = f"Max tokens reached with no content"

                # response.text fallback
                if not completion and response.text:
                    completion = response.text

                if not completion and not error:
                    error = "Empty response from API"

                if response.usage_metadata:
                    tokens_input = response.usage_metadata.prompt_token_count or 0
                    tokens_output = response.usage_metadata.candidates_token_count or 0

                break  # 루프 종료

            except Exception as e:
                error = str(e)
                # Rate limit 에러인 경우 재시도
                if "429" in error or "RESOURCE_EXHAUSTED" in error:
                    if attempt < self.MAX_RETRIES - 1:
                        delay = self.BASE_DELAY * (2 ** attempt)  # 2, 4, 8, 16, 32초
                        time.sleep(delay)
                        continue
                # 다른 에러는 바로 종료
                break

        latency_ms = (time.perf_counter() - start_time) * 1000

        return GenerationResult(
            provider=Provider.GOOGLE,
            model=model,
            prompt=prompt,
            completion=completion,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            latency_ms=latency_ms,
            error=error,
        )


class UnifiedAIClient:
    """통합 AI 클라이언트.

    여러 AI 제공자를 통합 인터페이스로 사용할 수 있습니다.
    """

    def __init__(self):
        self._clients: dict[Provider, BaseClient] = {}

    def _get_client(self, provider: Provider) -> BaseClient:
        """제공자별 클라이언트 반환 (지연 초기화)."""
        if provider not in self._clients:
            if provider == Provider.OPENAI:
                self._clients[provider] = OpenAIClient()
            elif provider == Provider.ANTHROPIC:
                self._clients[provider] = AnthropicClient()
            elif provider == Provider.GOOGLE:
                self._clients[provider] = GoogleClient()
        return self._clients[provider]

    def get_provider_for_model(self, model: str) -> Provider:
        """모델 이름에서 제공자 추론.

        Args:
            model: 모델 이름

        Returns:
            AI 제공자
        """
        model_lower = model.lower()

        if any(
            prefix in model_lower
            for prefix in ["gpt-", "o1", "o3", "o4", "text-", "davinci"]
        ):
            return Provider.OPENAI
        elif "claude" in model_lower:
            return Provider.ANTHROPIC
        elif "gemini" in model_lower:
            return Provider.GOOGLE
        else:
            raise ValueError(f"Unknown model provider for: {model}")

    def generate_code(self, prompt: str, model: str) -> GenerationResult:
        """코드 생성.

        Args:
            prompt: 프롬프트
            model: 모델 이름 (자동으로 제공자 추론)

        Returns:
            생성 결과
        """
        provider = self.get_provider_for_model(model)
        client = self._get_client(provider)
        return client.generate_code(prompt, model)


def create_ai_client() -> UnifiedAIClient:
    """통합 AI 클라이언트 팩토리 함수."""
    return UnifiedAIClient()


if __name__ == "__main__":
    # 테스트
    client = create_ai_client()

    test_prompt = '''def add_two_numbers(a: int, b: int) -> int:
    """두 정수를 더한 결과를 반환합니다.

    Args:
        a: 첫 번째 정수
        b: 두 번째 정수

    Returns:
        두 정수의 합
    """
'''

    # 환경변수에 API 키가 있으면 테스트 실행
    if config.openai_api_key:
        print("Testing OpenAI...")
        result = client.generate_code(test_prompt, "gpt-4o-mini")
        print(f"  Completion: {result.completion[:100]}...")
        print(f"  Latency: {result.latency_ms:.0f}ms")
        print(f"  Error: {result.error}")
