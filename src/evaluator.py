"""코드 평가기 모듈.

생성된 코드를 안전하게 실행하고 pass@1 메트릭을 계산합니다.
"""

import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from .benchmark_loader import Problem
from .config import config


@dataclass
class EvaluationResult:
    """평가 결과."""

    task_id: str
    passed: bool
    error_message: str | None = None
    execution_time_ms: float = 0.0


def clean_completion(completion: str) -> str:
    """AI 응답에서 코드 블록 마커 및 불필요한 텍스트 제거.

    Args:
        completion: AI가 생성한 응답

    Returns:
        정제된 코드
    """
    import re

    # 마크다운 코드 블록 제거 (```python ... ``` 또는 ``` ... ```)
    # 여러 개의 코드 블록이 있을 수 있으므로 정규식 사용
    code_block_pattern = r"```(?:python)?\s*\n?(.*?)```"
    matches = re.findall(code_block_pattern, completion, re.DOTALL)
    if matches:
        # 가장 긴 코드 블록 사용 (보통 전체 함수가 포함된 것)
        completion = max(matches, key=len)
    elif "```" in completion:
        # fallback: 단순 분리
        parts = completion.split("```")
        if len(parts) >= 2:
            completion = parts[1]
            lines = completion.split("\n")
            if lines and lines[0].strip() in ["python", "py", ""]:
                completion = "\n".join(lines[1:])

    return completion.strip()


def validate_syntax(code: str) -> tuple[bool, str | None]:
    """Python 코드 구문 검증.

    Args:
        code: 검증할 코드

    Returns:
        (유효 여부, 에러 메시지)
    """
    try:
        compile(code, "<string>", "exec")
        return True, None
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"
    except Exception as e:
        return False, str(e)


def build_full_code(problem: Problem, completion: str) -> str:
    """AI가 생성한 전체 함수와 테스트 코드를 결합.

    Args:
        problem: 벤치마크 문제
        completion: AI가 생성한 전체 함수 코드

    Returns:
        실행 가능한 전체 코드
    """
    # 마크다운 코드 블록 제거
    completion = clean_completion(completion)

    # typing import 자동 추가 (AI가 List, Dict 등 사용 시)
    typing_imports = []
    typing_types = ["List", "Dict", "Tuple", "Set", "Optional", "Union", "Any", "Callable"]
    for t in typing_types:
        # 타입 힌트로 사용된 경우만 (예: List[str], -> List)
        if f"{t}[" in completion or f"-> {t}" in completion or f": {t}" in completion:
            typing_imports.append(t)

    import_line = ""
    if typing_imports:
        # 이미 import가 있는지 확인
        if "from typing import" not in completion and "import typing" not in completion:
            import_line = f"from typing import {', '.join(sorted(set(typing_imports)))}\n\n"

    # AI 출력을 그대로 사용하고 테스트 코드만 추가
    full_code = f"{import_line}{completion}\n\n{problem.test}\n\ncheck({problem.entry_point})"

    return full_code


class CodeEvaluator:
    """코드 평가기.

    생성된 코드를 격리된 환경에서 실행하고 테스트 결과를 반환합니다.
    """

    def __init__(self, timeout_seconds: int | None = None):
        """평가기 초기화.

        Args:
            timeout_seconds: 실행 타임아웃 (초)
        """
        self.timeout = timeout_seconds or config.timeout_seconds

    def evaluate(self, problem: Problem, completion: str) -> EvaluationResult:
        """코드 평가.

        Args:
            problem: 벤치마크 문제
            completion: AI가 생성한 코드

        Returns:
            평가 결과
        """
        import time

        start_time = time.perf_counter()

        try:
            # 전체 코드 생성
            full_code = build_full_code(problem, completion)

            # 구문 검증: 실행 전 SyntaxError/IndentationError 조기 감지
            is_valid, syntax_error = validate_syntax(full_code)
            if not is_valid:
                return EvaluationResult(
                    task_id=problem.task_id,
                    passed=False,
                    error_message=syntax_error,
                    execution_time_ms=(time.perf_counter() - start_time) * 1000,
                )

            # 임시 파일에 코드 저장
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                delete=False,
                encoding="utf-8",
            ) as f:
                f.write(full_code)
                temp_path = f.name

            try:
                # 격리된 환경에서 실행
                result = subprocess.run(
                    [sys.executable, temp_path],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=tempfile.gettempdir(),
                )

                execution_time_ms = (time.perf_counter() - start_time) * 1000

                if result.returncode == 0:
                    return EvaluationResult(
                        task_id=problem.task_id,
                        passed=True,
                        execution_time_ms=execution_time_ms,
                    )
                else:
                    # 에러 메시지 추출
                    error_msg = result.stderr or result.stdout
                    # 에러 메시지가 너무 길면 자르기
                    if len(error_msg) > 500:
                        error_msg = error_msg[:500] + "..."

                    return EvaluationResult(
                        task_id=problem.task_id,
                        passed=False,
                        error_message=error_msg,
                        execution_time_ms=execution_time_ms,
                    )

            finally:
                # 임시 파일 삭제
                Path(temp_path).unlink(missing_ok=True)

        except subprocess.TimeoutExpired:
            return EvaluationResult(
                task_id=problem.task_id,
                passed=False,
                error_message=f"Timeout after {self.timeout} seconds",
                execution_time_ms=self.timeout * 1000,
            )
        except Exception as e:
            return EvaluationResult(
                task_id=problem.task_id,
                passed=False,
                error_message=str(e),
                execution_time_ms=(time.perf_counter() - start_time) * 1000,
            )

    def evaluate_batch(
        self, problems: list[Problem], completions: list[str]
    ) -> list[EvaluationResult]:
        """여러 문제 일괄 평가.

        Args:
            problems: 문제 리스트
            completions: 완성 코드 리스트

        Returns:
            평가 결과 리스트
        """
        results = []
        for problem, completion in zip(problems, completions):
            result = self.evaluate(problem, completion)
            results.append(result)
        return results


def calculate_pass_at_1(results: list[EvaluationResult]) -> float:
    """pass@1 메트릭 계산.

    Args:
        results: 평가 결과 리스트

    Returns:
        pass@1 (0.0 ~ 1.0)
    """
    if not results:
        return 0.0
    passed = sum(1 for r in results if r.passed)
    return passed / len(results)


def create_evaluator(timeout_seconds: int | None = None) -> CodeEvaluator:
    """코드 평가기 팩토리 함수."""
    return CodeEvaluator(timeout_seconds)


if __name__ == "__main__":
    from .benchmark_loader import create_benchmark_loader

    # 테스트
    loader = create_benchmark_loader()
    problems = loader.sample(5)
    evaluator = create_evaluator()

    print("테스트 실행:")
    for problem in problems:
        # 정답으로 테스트
        result = evaluator.evaluate(problem, problem.canonical_solution)
        status = "PASS" if result.passed else "FAIL"
        print(f"  [{status}] {problem.task_id} ({result.execution_time_ms:.0f}ms)")
        if not result.passed:
            print(f"       Error: {result.error_message}")
