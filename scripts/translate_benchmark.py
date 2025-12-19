#!/usr/bin/env python3
"""HumanEval 벤치마크 한글 번역 스크립트.

이 스크립트는 HumanEval 문제의 docstring을 한글로 번역합니다.
번역은 한 번만 실행하고 결과를 재사용합니다.
"""

import argparse
import json
import sys
from pathlib import Path

# 프로젝트 루트를 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.api_client import create_ai_client
from src.benchmark_loader import create_benchmark_loader
from src.config import config

from tqdm import tqdm


def translate_prompt(prompt: str, model: str, client) -> str:
    """프롬프트를 한글로 번역.

    Args:
        prompt: 영어 프롬프트
        model: 번역에 사용할 모델
        client: AI 클라이언트

    Returns:
        한글 번역된 프롬프트
    """
    translation_prompt = f"""Translate the following Python function docstring from English to Korean.
Keep the function signature and code structure exactly the same.
Only translate the docstring content (the text between triple quotes).
Do not add any explanations or markdown formatting.

```python
{prompt}
```

Output the translated Python code only:"""

    result = client.generate_code(translation_prompt, model)

    if result.error:
        print(f"  번역 오류: {result.error}")
        return prompt

    translated = result.completion.strip()

    # 마크다운 코드 블록 제거
    if "```python" in translated:
        translated = translated.split("```python")[1].split("```")[0].strip()
    elif "```" in translated:
        translated = translated.split("```")[1].split("```")[0].strip()

    return translated


def main():
    parser = argparse.ArgumentParser(description="HumanEval 벤치마크 한글 번역")
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="번역에 사용할 모델 (기본: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--output",
        default="data/humaneval_ko.jsonl",
        help="출력 파일 경로",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="번역할 문제 수 제한 (테스트용)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="이미 번역된 문제 건너뛰기",
    )
    args = parser.parse_args()

    # 출력 디렉토리 생성
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 기존 번역 로드
    existing_translations = {}
    if args.skip_existing and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                existing_translations[data["task_id"]] = data

    # 벤치마크 로드
    loader = create_benchmark_loader()
    problems = loader.load()

    if args.limit:
        problems = problems[:args.limit]

    # AI 클라이언트 초기화
    client = create_ai_client()

    print(f"번역 시작: {len(problems)} 문제")
    print(f"모델: {args.model}")
    print(f"출력: {args.output}")

    if existing_translations:
        print(f"기존 번역: {len(existing_translations)}개")

    translations = []

    for problem in tqdm(problems, desc="번역 중"):
        if problem.task_id in existing_translations:
            translations.append(existing_translations[problem.task_id])
            continue

        translated_prompt = translate_prompt(problem.prompt, args.model, client)

        translation = {
            "task_id": problem.task_id,
            "prompt": problem.prompt,
            "prompt_ko": translated_prompt,
            "entry_point": problem.entry_point,
        }
        translations.append(translation)

        # 진행 상황 저장 (중단 시 복구 가능)
        with open(output_path, "w", encoding="utf-8") as f:
            for t in translations:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"\n번역 완료: {len(translations)} 문제")
    print(f"저장 위치: {output_path}")


if __name__ == "__main__":
    main()
