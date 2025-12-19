"""벤치마크 로더 모듈.

HumanEval 데이터셋을 로드하고 난이도별로 분류합니다.
"""

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

from datasets import load_dataset


class Difficulty(str, Enum):
    """문제 난이도."""

    EASY = "easy"
    HARD = "hard"


@dataclass
class Problem:
    """벤치마크 문제."""

    task_id: str
    prompt: str  # 원본 영어 프롬프트
    prompt_ko: str | None  # 한글 번역 프롬프트
    canonical_solution: str
    test: str
    entry_point: str
    difficulty: Difficulty

    @property
    def code_lines(self) -> int:
        """정답 코드의 줄 수."""
        return len([line for line in self.canonical_solution.split("\n") if line.strip()])


def classify_difficulty(solution: str) -> Difficulty:
    """코드 복잡도를 기반으로 난이도 분류.

    Args:
        solution: 정답 코드

    Returns:
        난이도 (EASY 또는 HARD)

    분류 기준:
    - EASY: 코드 줄 수 < 5, 반복문/재귀 없음
    - HARD: 코드 줄 수 >= 10, 또는 복잡한 로직 포함
    """
    lines = [line for line in solution.split("\n") if line.strip()]
    line_count = len(lines)

    # 복잡한 패턴 검사
    complex_patterns = ["for ", "while ", "def ", "class ", "lambda", "recursion"]
    has_complex = any(pattern in solution for pattern in complex_patterns)

    # 줄 수가 적고 복잡한 패턴이 없으면 EASY
    if line_count < 5 and not has_complex:
        return Difficulty.EASY
    # 줄 수가 많거나 복잡한 패턴이 있으면 HARD
    elif line_count >= 10 or (has_complex and line_count >= 5):
        return Difficulty.HARD
    else:
        # 중간 지대는 줄 수로 판단
        return Difficulty.EASY if line_count < 7 else Difficulty.HARD


class BenchmarkLoader:
    """HumanEval 벤치마크 로더."""

    def __init__(self, data_dir: str = "data"):
        """로더 초기화.

        Args:
            data_dir: 데이터 디렉토리 경로
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._problems: list[Problem] | None = None

    def _load_korean_translations(self) -> dict[str, str]:
        """한글 번역 로드.

        Returns:
            {task_id: 한글 프롬프트} 딕셔너리
        """
        ko_file = self.data_dir / "humaneval_ko.jsonl"
        if not ko_file.exists():
            return {}

        translations = {}
        with open(ko_file, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                translations[data["task_id"]] = data["prompt_ko"]
        return translations

    def load(self, force_reload: bool = False) -> list[Problem]:
        """HumanEval 데이터셋 로드.

        Args:
            force_reload: 강제 재로드 여부

        Returns:
            문제 리스트
        """
        if self._problems is not None and not force_reload:
            return self._problems

        # HuggingFace에서 데이터셋 로드
        dataset = load_dataset("openai/openai_humaneval", split="test")

        # 한글 번역 로드
        translations = self._load_korean_translations()

        problems = []
        for item in dataset:
            task_id = item["task_id"]
            solution = item["canonical_solution"]

            problem = Problem(
                task_id=task_id,
                prompt=item["prompt"],
                prompt_ko=translations.get(task_id),
                canonical_solution=solution,
                test=item["test"],
                entry_point=item["entry_point"],
                difficulty=classify_difficulty(solution),
            )
            problems.append(problem)

        self._problems = problems
        return problems

    def get_by_difficulty(
        self, difficulty: Difficulty, limit: int | None = None
    ) -> list[Problem]:
        """난이도별 문제 반환.

        Args:
            difficulty: 난이도
            limit: 최대 개수

        Returns:
            해당 난이도의 문제 리스트
        """
        problems = self.load()
        filtered = [p for p in problems if p.difficulty == difficulty]
        if limit:
            filtered = filtered[:limit]
        return filtered

    def sample(
        self,
        size: Literal[20, 50, 164] = 20,
        balanced: bool = True,
        seed: int = 42,
    ) -> list[Problem]:
        """문제 샘플링.

        Args:
            size: 샘플 크기 (20, 50, 164)
            balanced: 난이도 균형 맞춤 여부
            seed: 랜덤 시드

        Returns:
            샘플링된 문제 리스트
        """
        import random

        rng = random.Random(seed)
        problems = self.load()

        if size == 164:
            return problems

        if balanced:
            easy = [p for p in problems if p.difficulty == Difficulty.EASY]
            hard = [p for p in problems if p.difficulty == Difficulty.HARD]

            half = size // 2
            rng.shuffle(easy)
            rng.shuffle(hard)

            sampled = easy[:half] + hard[:half]
            # 홀수인 경우 하나 더 추가
            if len(sampled) < size:
                remaining = [p for p in problems if p not in sampled]
                sampled.append(rng.choice(remaining))

            return sampled
        else:
            rng.shuffle(problems)
            return problems[:size]

    def get_statistics(self) -> dict:
        """데이터셋 통계 반환."""
        problems = self.load()

        easy_count = sum(1 for p in problems if p.difficulty == Difficulty.EASY)
        hard_count = sum(1 for p in problems if p.difficulty == Difficulty.HARD)
        translated_count = sum(1 for p in problems if p.prompt_ko is not None)

        avg_lines_easy = sum(p.code_lines for p in problems if p.difficulty == Difficulty.EASY)
        avg_lines_hard = sum(p.code_lines for p in problems if p.difficulty == Difficulty.HARD)

        return {
            "total": len(problems),
            "easy": easy_count,
            "hard": hard_count,
            "translated": translated_count,
            "avg_lines_easy": avg_lines_easy / easy_count if easy_count else 0,
            "avg_lines_hard": avg_lines_hard / hard_count if hard_count else 0,
        }


def create_benchmark_loader(data_dir: str = "data") -> BenchmarkLoader:
    """벤치마크 로더 팩토리 함수."""
    return BenchmarkLoader(data_dir)


if __name__ == "__main__":
    loader = create_benchmark_loader()
    stats = loader.get_statistics()
    print("HumanEval 통계:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n샘플 20개:")
    samples = loader.sample(20)
    for p in samples[:5]:
        print(f"  [{p.difficulty.value}] {p.task_id}: {p.entry_point}")
