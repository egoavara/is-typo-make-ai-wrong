#!/usr/bin/env python3
"""실험 실행 스크립트.

이 스크립트는 오타 내성 실험을 실행합니다.
"""

import argparse
import sys
from pathlib import Path
from typing import Literal

# 프로젝트 루트를 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.experiment import create_experiment, print_summary
from src.config import config, SUPPORTED_MODELS


def parse_models(models_str: str) -> list[str]:
    """모델 문자열 파싱.

    Args:
        models_str: 쉼표로 구분된 모델 이름 또는 'all'

    Returns:
        모델 리스트
    """
    if models_str == "all":
        all_models = config.get_all_models()
        models = []
        for provider_models in all_models.values():
            models.extend(provider_models)
        return models

    return [m.strip() for m in models_str.split(",")]


def main():
    parser = argparse.ArgumentParser(
        description="AI 오타 내성 실험 실행",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 기본 실행 (설정 파일의 모델 사용)
  uv run python scripts/run_experiment.py

  # 특정 모델로 실행
  uv run python scripts/run_experiment.py --models gpt-4.1-mini,claude-sonnet-4-20250514

  # 모든 설정된 모델로 실행
  uv run python scripts/run_experiment.py --models all

  # 샘플 크기 변경
  uv run python scripts/run_experiment.py --sample-size 50

지원 모델:
  OpenAI: o3, o3-mini, o4-mini, gpt-4.1, gpt-4.1-mini, gpt-4o
  Anthropic: claude-opus-4-5-20251101, claude-sonnet-4-20250514, claude-haiku-4-5-20251015
  Google: gemini-3-flash, gemini-2.5-pro, gemini-2.5-flash, gemini-2.5-flash-lite
        """,
    )

    parser.add_argument(
        "--models",
        default="all",
        help="사용할 모델 (쉼표 구분 또는 'all')",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        choices=[20, 50, 164],
        default=20,
        help="샘플 크기 (기본: 20)",
    )
    parser.add_argument(
        "--typo-rates",
        default="0.0,0.02,0.05,0.10",
        help="오타 확률 (쉼표 구분, 기본: 0.0,0.02,0.05,0.10)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="조건당 반복 횟수 (기본: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="랜덤 시드 (기본: 42)",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="결과 저장 디렉토리 (기본: results)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="데이터 디렉토리 (기본: data)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="진행률 표시 비활성화",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="병렬 처리 워커 수 (기본: 32)",
    )
    parser.add_argument(
        "--output",
        default="output.json",
        help="실시간 결과 출력 파일 (기본: output.json)",
    )

    args = parser.parse_args()

    # 모델 파싱
    models = parse_models(args.models)

    # 오타 확률 파싱
    typo_rates = [float(r.strip()) for r in args.typo_rates.split(",")]

    print("=" * 60)
    print("AI 오타 내성 실험")
    print("=" * 60)
    print(f"\n설정:")
    print(f"  모델: {models}")
    print(f"  샘플 크기: {args.sample_size}")
    print(f"  오타율: {typo_rates}")
    print(f"  반복: {args.trials}회")
    print(f"  시드: {args.seed}")
    print(f"  워커 수: {args.workers}")
    print(f"  실시간 출력: {args.output}")

    # 실험 생성 및 실행
    experiment = create_experiment(
        models=models,
        sample_size=args.sample_size,
        typo_rates=typo_rates,
        trials_per_condition=args.trials,
        results_dir=args.results_dir,
        data_dir=args.data_dir,
        seed=args.seed,
        max_workers=args.workers,
        realtime_output=args.output,
    )

    summary = experiment.run(progress=not args.no_progress)

    # 결과 출력
    print_summary(summary)


if __name__ == "__main__":
    main()
