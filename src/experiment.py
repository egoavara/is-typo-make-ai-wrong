"""실험 루프 모듈.

전체 실험을 조율하고 결과를 수집합니다.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from tqdm import tqdm

from .api_client import GenerationResult, Provider, create_ai_client
from .benchmark_loader import Difficulty, Problem, create_benchmark_loader
from .config import config
from .evaluator import EvaluationResult, calculate_pass_at_1, create_evaluator
from .typo_generator import TypoResult, create_typo_generator


# 모델별 Rate Limit 설정
MODEL_RATE_CONFIG = {
    # Pro 모델들 (낮은 rate limit)
    "gemini-3-pro-preview": {"max_workers": 4, "delay_between_requests": 2.5},
    "gemini-2.5-pro": {"max_workers": 4, "delay_between_requests": 2.5},
    "gpt-5.2-pro": {"max_workers": 8, "delay_between_requests": 0.5},
    "gpt-5.2": {"max_workers": 8, "delay_between_requests": 0.3},
    "gpt-5": {"max_workers": 12, "delay_between_requests": 0.2},
    "gpt-5-mini": {"max_workers": 16, "delay_between_requests": 0.1},
    # Flash/Mini 모델들 (높은 rate limit)
    "gemini-3-flash-preview": {"max_workers": 16, "delay_between_requests": 0.1},
    "gemini-2.5-flash": {"max_workers": 24, "delay_between_requests": 0.05},
    "gemini-2.5-flash-lite": {"max_workers": 32, "delay_between_requests": 0.0},
    "gpt-4.1": {"max_workers": 16, "delay_between_requests": 0.1},
    "gpt-4.1-mini": {"max_workers": 24, "delay_between_requests": 0.05},
    "gpt-4.1-nano": {"max_workers": 32, "delay_between_requests": 0.0},
    "gpt-4o": {"max_workers": 24, "delay_between_requests": 0.05},
    # Claude (일반적으로 rate limit 여유)
    "claude-opus-4-5-20251101": {"max_workers": 8, "delay_between_requests": 0.5},
    "claude-sonnet-4-20250514": {"max_workers": 16, "delay_between_requests": 0.1},
    "claude-haiku-4-5-20251015": {"max_workers": 24, "delay_between_requests": 0.05},
}

# 기본 설정 (알려지지 않은 모델용)
DEFAULT_RATE_CONFIG = {"max_workers": 16, "delay_between_requests": 0.1}


def get_model_rate_config(model: str) -> dict:
    """모델에 맞는 rate limit 설정 반환."""
    # 정확히 일치하는 설정 확인
    if model in MODEL_RATE_CONFIG:
        return MODEL_RATE_CONFIG[model]

    # 부분 일치 확인 (pro, flash, mini 등)
    model_lower = model.lower()
    if "pro" in model_lower:
        return {"max_workers": 4, "delay_between_requests": 2.0}
    elif "flash" in model_lower or "mini" in model_lower:
        return {"max_workers": 20, "delay_between_requests": 0.1}
    elif "nano" in model_lower or "lite" in model_lower:
        return {"max_workers": 32, "delay_between_requests": 0.0}

    return DEFAULT_RATE_CONFIG


@dataclass
class TrialResult:
    """단일 시행 결과."""

    # 실험 조건
    model: str
    provider: str
    difficulty: str
    typo_rate: float
    trial_num: int

    # 문제 정보
    task_id: str

    # 오타 정보
    original_prompt: str
    modified_prompt: str
    typo_count: int
    typo_positions: list[int]

    # 생성 결과
    completion: str
    tokens_input: int
    tokens_output: int
    generation_latency_ms: float
    generation_error: str | None

    # 평가 결과
    passed: bool
    evaluation_error: str | None
    execution_time_ms: float

    # 타임스탬프
    timestamp: str


@dataclass
class ExperimentSummary:
    """실험 요약."""

    # 설정
    models: list[str]
    sample_size: int
    typo_rates: list[float]
    trials_per_condition: int

    # 결과
    total_trials: int
    passed_trials: int
    overall_pass_rate: float

    # 조건별 pass@1
    pass_rates_by_model: dict[str, float]
    pass_rates_by_difficulty: dict[str, float]
    pass_rates_by_typo_rate: dict[float, float]

    # 시간 정보
    start_time: str
    end_time: str
    duration_seconds: float


class Experiment:
    """실험 실행기."""

    def __init__(
        self,
        models: list[str] | None = None,
        sample_size: Literal[20, 50, 164] = 20,
        typo_rates: list[float] | None = None,
        trials_per_condition: int = 5,
        results_dir: str = "results",
        data_dir: str = "data",
        seed: int = 42,
        realtime_output: str | None = "output.json",
        max_workers: int = 32,
    ):
        """실험 초기화.

        Args:
            models: 테스트할 모델 리스트
            sample_size: 샘플 크기
            typo_rates: 오타 확률 리스트
            trials_per_condition: 조건당 반복 횟수
            results_dir: 결과 저장 디렉토리
            data_dir: 데이터 디렉토리
            seed: 랜덤 시드
            realtime_output: 실시간 결과 저장 파일 경로 (None이면 비활성화)
            max_workers: 병렬 처리 워커 수 (기본: 32)
        """
        self.models = models or self._get_default_models()
        self.sample_size = sample_size
        self.typo_rates = typo_rates or config.typo_rates
        self.trials_per_condition = trials_per_condition
        self.results_dir = Path(results_dir)
        self.seed = seed
        self.realtime_output = Path(realtime_output) if realtime_output else None
        self.max_workers = max_workers

        # 컴포넌트 초기화
        self.benchmark_loader = create_benchmark_loader(data_dir)
        self.ai_client = create_ai_client()
        self.evaluator = create_evaluator()
        self.typo_generator = create_typo_generator(seed)

        # 결과 저장
        self.results: list[TrialResult] = []

        # 스레드 안전을 위한 락
        self._results_lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._progress_counter = 0

        # 실시간 출력 파일 초기화
        if self.realtime_output:
            self._init_realtime_output()

    def _get_default_models(self) -> list[str]:
        """기본 모델 리스트 반환."""
        all_models = config.get_all_models()
        models = []
        for provider_models in all_models.values():
            models.extend(provider_models)
        return models

    def _init_realtime_output(self):
        """실시간 출력 파일 초기화."""
        if self.realtime_output:
            with open(self.realtime_output, "w", encoding="utf-8") as f:
                json.dump({
                    "status": "running",
                    "config": {
                        "models": self.models,
                        "sample_size": self.sample_size,
                        "typo_rates": self.typo_rates,
                        "trials_per_condition": self.trials_per_condition,
                    },
                    "started_at": datetime.now().isoformat(),
                    "progress": {"current": 0, "total": 0},
                    "results": [],
                }, f, ensure_ascii=False, indent=2)

    def _result_to_compact(self, result: TrialResult) -> dict:
        """TrialResult를 간결한 dict로 변환 (큰 필드 제외)."""
        return {
            "model": result.model,
            "provider": result.provider,
            "difficulty": result.difficulty,
            "typo_rate": result.typo_rate,
            "trial_num": result.trial_num,
            "task_id": result.task_id,
            "typo_count": result.typo_count,
            "tokens_input": result.tokens_input,
            "tokens_output": result.tokens_output,
            "generation_latency_ms": result.generation_latency_ms,
            "generation_error": result.generation_error,
            "passed": result.passed,
            "evaluation_error": result.evaluation_error,
            "execution_time_ms": result.execution_time_ms,
            "timestamp": result.timestamp,
        }

    def _save_realtime_result(self, result: TrialResult, current: int, total: int):
        """실시간으로 결과 저장 (스레드 안전)."""
        if not self.realtime_output:
            return

        with self._file_lock:
            # 기존 데이터 로드
            with open(self.realtime_output, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 새 결과 추가 (간결한 형태로)
            data["results"].append(self._result_to_compact(result))
            data["progress"] = {"current": current, "total": total}
            data["updated_at"] = datetime.now().isoformat()

            # 실시간 통계 계산
            results = data["results"]
            if results:
                passed_count = sum(1 for r in results if r["passed"])
                data["stats"] = {
                    "pass_rate": passed_count / len(results),
                    "passed": passed_count,
                    "failed": len(results) - passed_count,
                    "by_model": self._calc_stats_by_key(results, "model"),
                    "by_typo_rate": self._calc_stats_by_key(results, "typo_rate"),
                    "by_difficulty": self._calc_stats_by_key(results, "difficulty"),
                }

            # 저장
            with open(self.realtime_output, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def _calc_stats_by_key(self, results: list[dict], key: str) -> dict:
        """키별 통계 계산."""
        stats: dict = {}
        for r in results:
            k = str(r[key])
            if k not in stats:
                stats[k] = {"passed": 0, "total": 0}
            stats[k]["total"] += 1
            if r["passed"]:
                stats[k]["passed"] += 1
        # pass_rate 계산
        for k, v in stats.items():
            v["pass_rate"] = v["passed"] / v["total"] if v["total"] > 0 else 0
        return stats

    def _get_prompt(self, problem: Problem, use_korean: bool = True) -> str:
        """문제에서 프롬프트 추출.

        Args:
            problem: 벤치마크 문제
            use_korean: 한글 프롬프트 사용 여부

        Returns:
            프롬프트 텍스트
        """
        if use_korean and problem.prompt_ko:
            return problem.prompt_ko
        return problem.prompt

    def run_single_trial(
        self,
        problem: Problem,
        model: str,
        typo_rate: float,
        trial_num: int,
    ) -> TrialResult:
        """단일 시행 실행.

        Args:
            problem: 문제
            model: 모델
            typo_rate: 오타 확률
            trial_num: 시행 번호

        Returns:
            시행 결과
        """
        # 프롬프트 가져오기 (한글 번역이 있으면 사용)
        original_prompt = self._get_prompt(problem, use_korean=True)

        # 오타 적용
        typo_result = self.typo_generator.generate_typos(original_prompt, typo_rate)

        # 코드 생성
        generation_result = self.ai_client.generate_code(
            typo_result.modified, model
        )

        # 평가
        evaluation_result = self.evaluator.evaluate(
            problem, generation_result.completion
        )

        return TrialResult(
            model=model,
            provider=generation_result.provider.value,
            difficulty=problem.difficulty.value,
            typo_rate=typo_rate,
            trial_num=trial_num,
            task_id=problem.task_id,
            original_prompt=original_prompt,
            modified_prompt=typo_result.modified,
            typo_count=typo_result.typo_count,
            typo_positions=typo_result.typo_positions,
            completion=generation_result.completion,
            tokens_input=generation_result.tokens_input,
            tokens_output=generation_result.tokens_output,
            generation_latency_ms=generation_result.latency_ms,
            generation_error=generation_result.error,
            passed=evaluation_result.passed,
            evaluation_error=evaluation_result.error_message,
            execution_time_ms=evaluation_result.execution_time_ms,
            timestamp=datetime.now().isoformat(),
        )

    def _run_trial_wrapper(
        self,
        problem: Problem,
        model: str,
        typo_rate: float,
        trial_num: int,
        total_trials: int,
        pbar: tqdm,
        delay: float = 0.0,
    ) -> TrialResult | None:
        """병렬 처리를 위한 단일 시행 래퍼."""
        try:
            # 요청 전 딜레이 (rate limit 회피)
            if delay > 0:
                time.sleep(delay)

            result = self.run_single_trial(problem, model, typo_rate, trial_num)

            # 스레드 안전하게 결과 추가
            with self._results_lock:
                self.results.append(result)
                self._progress_counter += 1
                current = self._progress_counter

            # 실시간 저장
            self._save_realtime_result(result, current, total_trials)

            # 진행률 업데이트
            pbar.update(1)

            return result
        except Exception as e:
            pbar.update(1)
            with self._results_lock:
                self._progress_counter += 1
            print(f"\n오류: {model}/{problem.task_id}/{typo_rate}/{trial_num}: {e}")
            return None

    def _run_model_trials(
        self,
        model: str,
        problems: list[Problem],
        total_trials: int,
        pbar: tqdm,
    ):
        """특정 모델의 모든 시행을 병렬 처리."""
        rate_config = get_model_rate_config(model)
        model_workers = min(rate_config["max_workers"], self.max_workers)
        model_delay = rate_config["delay_between_requests"]

        # 해당 모델의 모든 태스크 생성
        tasks = []
        for problem in problems:
            for typo_rate in self.typo_rates:
                for trial_num in range(self.trials_per_condition):
                    tasks.append((problem, model, typo_rate, trial_num))

        # 모델별 ThreadPoolExecutor로 병렬 처리
        with ThreadPoolExecutor(max_workers=model_workers) as executor:
            futures = [
                executor.submit(
                    self._run_trial_wrapper,
                    problem, model, typo_rate, trial_num, total_trials, pbar, model_delay
                )
                for problem, model, typo_rate, trial_num in tasks
            ]

            # 모든 작업 완료 대기
            for future in as_completed(futures):
                pass

    def run(self, progress: bool = True) -> ExperimentSummary:
        """전체 실험 실행 (모델별 병렬 처리).

        Args:
            progress: 진행률 표시 여부

        Returns:
            실험 요약
        """
        start_time = datetime.now()
        self.results = []
        self._progress_counter = 0

        # 문제 샘플링
        problems = self.benchmark_loader.sample(self.sample_size, balanced=True, seed=self.seed)

        # 전체 시행 수 계산
        total_trials = (
            len(self.models)
            * len(problems)
            * len(self.typo_rates)
            * self.trials_per_condition
        )

        if progress:
            print(f"\n실험 시작: {total_trials} 시행")
            print(f"  모델: {self.models}")
            print(f"  문제 수: {len(problems)}")
            print(f"  오타율: {self.typo_rates}")
            print(f"  반복: {self.trials_per_condition}회")
            print(f"\n모델별 Rate Limit 설정:")
            for model in self.models:
                cfg = get_model_rate_config(model)
                print(f"  {model}: workers={cfg['max_workers']}, delay={cfg['delay_between_requests']}s")
            print()

        # 진행률 바
        pbar = tqdm(total=total_trials, disable=not progress, desc="전체 진행률")

        # 모델별로 별도 스레드에서 병렬 실행
        model_threads = []
        for model in self.models:
            thread = threading.Thread(
                target=self._run_model_trials,
                args=(model, problems, total_trials, pbar),
                name=f"model-{model}"
            )
            model_threads.append(thread)
            thread.start()

        # 모든 모델 스레드 완료 대기
        for thread in model_threads:
            thread.join()

        pbar.close()

        # 실시간 출력 파일 완료 상태로 업데이트
        if self.realtime_output and self.realtime_output.exists():
            with self._file_lock:
                with open(self.realtime_output, "r", encoding="utf-8") as f:
                    data = json.load(f)
                data["status"] = "completed"
                data["completed_at"] = datetime.now().isoformat()
                with open(self.realtime_output, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        # 결과 저장
        self._save_results()

        # 요약 생성
        summary = self._create_summary(start_time, end_time, duration)
        self._save_summary(summary)

        return summary

    def _save_results(self):
        """결과를 JSONL 파일로 저장."""
        self.results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.results_dir / f"results_{timestamp}.jsonl"

        with open(results_file, "w", encoding="utf-8") as f:
            for result in self.results:
                f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")

        print(f"\n결과 저장: {results_file}")

    def _create_summary(
        self, start_time: datetime, end_time: datetime, duration: float
    ) -> ExperimentSummary:
        """실험 요약 생성."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)

        # 조건별 pass rate
        pass_by_model: dict[str, list[bool]] = {}
        pass_by_difficulty: dict[str, list[bool]] = {}
        pass_by_typo: dict[float, list[bool]] = {}

        for r in self.results:
            pass_by_model.setdefault(r.model, []).append(r.passed)
            pass_by_difficulty.setdefault(r.difficulty, []).append(r.passed)
            pass_by_typo.setdefault(r.typo_rate, []).append(r.passed)

        def calc_rate(results: list[bool]) -> float:
            return sum(results) / len(results) if results else 0.0

        return ExperimentSummary(
            models=self.models,
            sample_size=self.sample_size,
            typo_rates=self.typo_rates,
            trials_per_condition=self.trials_per_condition,
            total_trials=total,
            passed_trials=passed,
            overall_pass_rate=passed / total if total else 0.0,
            pass_rates_by_model={k: calc_rate(v) for k, v in pass_by_model.items()},
            pass_rates_by_difficulty={k: calc_rate(v) for k, v in pass_by_difficulty.items()},
            pass_rates_by_typo_rate={k: calc_rate(v) for k, v in pass_by_typo.items()},
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
            duration_seconds=duration,
        )

    def _save_summary(self, summary: ExperimentSummary):
        """요약을 JSON 파일로 저장."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_file = self.results_dir / f"summary_{timestamp}.json"

        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(asdict(summary), f, ensure_ascii=False, indent=2)

        print(f"요약 저장: {summary_file}")


def create_experiment(**kwargs) -> Experiment:
    """실험 팩토리 함수."""
    return Experiment(**kwargs)


def print_summary(summary: ExperimentSummary):
    """요약 출력."""
    print("\n" + "=" * 60)
    print("실험 결과 요약")
    print("=" * 60)

    print(f"\n전체 pass@1: {summary.overall_pass_rate:.2%}")
    print(f"  ({summary.passed_trials}/{summary.total_trials} 성공)")
    print(f"\n실행 시간: {summary.duration_seconds:.1f}초")

    print("\n모델별 pass@1:")
    for model, rate in sorted(summary.pass_rates_by_model.items()):
        print(f"  {model}: {rate:.2%}")

    print("\n난이도별 pass@1:")
    for diff, rate in sorted(summary.pass_rates_by_difficulty.items()):
        print(f"  {diff}: {rate:.2%}")

    print("\n오타율별 pass@1:")
    for typo_rate, rate in sorted(summary.pass_rates_by_typo_rate.items()):
        print(f"  {typo_rate*100:.0f}%: {rate:.2%}")

    print("=" * 60)
