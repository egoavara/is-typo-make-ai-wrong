"""한글 오타 생성기 모듈.

한글 자모를 분리/조합하여 자연스러운 오타를 생성합니다.
오타 유형:
1. 자모 누락: "안녕" → "아ㄴ녕" (초성이 분리됨)
2. 인접 키 오타: 키보드상 인접한 키로 교체
3. 쌍자음/겹받침 오류: "짧은" → "짭은"
4. 자모 순서 바뀜: "안녕" → "난영"
"""

import random
from dataclasses import dataclass

# 한글 유니코드 범위
HANGUL_START = 0xAC00
HANGUL_END = 0xD7A3

# 자모 목록
CHOSUNG = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
JUNGSUNG = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
JONGSUNG = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

# 키보드 인접 키 매핑 (2벌식)
ADJACENT_KEYS = {
    # 자음
    "ㄱ": ["ㄴ", "ㄷ", "ㅋ"],
    "ㄴ": ["ㄱ", "ㄷ", "ㅁ", "ㅂ"],
    "ㄷ": ["ㄱ", "ㄴ", "ㅌ"],
    "ㄹ": ["ㅁ", "ㅂ", "ㅍ"],
    "ㅁ": ["ㄴ", "ㄹ", "ㅂ"],
    "ㅂ": ["ㄴ", "ㄹ", "ㅁ", "ㅍ"],
    "ㅅ": ["ㄷ", "ㅈ", "ㅎ"],
    "ㅇ": ["ㅎ", "ㅈ", "ㅊ"],
    "ㅈ": ["ㅅ", "ㅇ", "ㅊ"],
    "ㅊ": ["ㅇ", "ㅈ", "ㅋ"],
    "ㅋ": ["ㄱ", "ㅊ", "ㅌ"],
    "ㅌ": ["ㄷ", "ㅋ", "ㅍ"],
    "ㅍ": ["ㄹ", "ㅂ", "ㅌ"],
    "ㅎ": ["ㅅ", "ㅇ"],
    # 쌍자음
    "ㄲ": ["ㄱ"],
    "ㄸ": ["ㄷ"],
    "ㅃ": ["ㅂ"],
    "ㅆ": ["ㅅ"],
    "ㅉ": ["ㅈ"],
    # 모음
    "ㅏ": ["ㅓ", "ㅑ", "ㅐ"],
    "ㅐ": ["ㅏ", "ㅔ"],
    "ㅑ": ["ㅏ", "ㅕ"],
    "ㅒ": ["ㅑ", "ㅖ"],
    "ㅓ": ["ㅏ", "ㅕ", "ㅔ"],
    "ㅔ": ["ㅓ", "ㅐ"],
    "ㅕ": ["ㅓ", "ㅑ", "ㅖ"],
    "ㅖ": ["ㅕ", "ㅒ"],
    "ㅗ": ["ㅜ", "ㅛ"],
    "ㅛ": ["ㅗ", "ㅠ"],
    "ㅜ": ["ㅗ", "ㅠ"],
    "ㅠ": ["ㅜ", "ㅛ"],
    "ㅡ": ["ㅜ", "ㅣ"],
    "ㅣ": ["ㅡ", "ㅢ"],
}

# 쌍자음 ↔ 단자음 매핑
DOUBLE_CONSONANT_MAP = {
    "ㄱ": "ㄲ",
    "ㄲ": "ㄱ",
    "ㄷ": "ㄸ",
    "ㄸ": "ㄷ",
    "ㅂ": "ㅃ",
    "ㅃ": "ㅂ",
    "ㅅ": "ㅆ",
    "ㅆ": "ㅅ",
    "ㅈ": "ㅉ",
    "ㅉ": "ㅈ",
}


def is_hangul_syllable(char: str) -> bool:
    """문자가 완성형 한글인지 확인."""
    if len(char) != 1:
        return False
    code = ord(char)
    return HANGUL_START <= code <= HANGUL_END


def decompose(char: str) -> tuple[str, str, str] | None:
    """한글 음절을 초성, 중성, 종성으로 분해.

    Args:
        char: 단일 한글 문자

    Returns:
        (초성, 중성, 종성) 튜플 또는 None (한글이 아닌 경우)
    """
    if not is_hangul_syllable(char):
        return None

    code = ord(char) - HANGUL_START
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28

    return (CHOSUNG[cho], JUNGSUNG[jung], JONGSUNG[jong])


def compose(cho: str, jung: str, jong: str = "") -> str:
    """초성, 중성, 종성을 조합하여 한글 음절 생성.

    Args:
        cho: 초성
        jung: 중성
        jong: 종성 (선택)

    Returns:
        조합된 한글 음절
    """
    cho_idx = CHOSUNG.index(cho) if cho in CHOSUNG else 0
    jung_idx = JUNGSUNG.index(jung) if jung in JUNGSUNG else 0
    jong_idx = JONGSUNG.index(jong) if jong in JONGSUNG else 0

    code = HANGUL_START + (cho_idx * 21 * 28) + (jung_idx * 28) + jong_idx
    return chr(code)


@dataclass
class TypoResult:
    """오타 생성 결과."""

    original: str
    modified: str
    typo_count: int
    typo_positions: list[int]


class KoreanTypoGenerator:
    """한글 오타 생성기."""

    def __init__(self, seed: int | None = None):
        """오타 생성기 초기화.

        Args:
            seed: 랜덤 시드 (재현성을 위해)
        """
        self.rng = random.Random(seed)

    def _apply_typo_to_syllable(self, char: str) -> str:
        """단일 음절에 오타 적용.

        Args:
            char: 한글 음절

        Returns:
            오타가 적용된 문자 (또는 분리된 자모)
        """
        decomposed = decompose(char)
        if decomposed is None:
            return char

        cho, jung, jong = decomposed
        typo_type = self.rng.choice(["adjacent", "double", "split", "swap"])

        if typo_type == "adjacent":
            # 인접 키 오타
            target = self.rng.choice(["cho", "jung"])
            if target == "cho" and cho in ADJACENT_KEYS:
                new_cho = self.rng.choice(ADJACENT_KEYS[cho])
                return compose(new_cho, jung, jong)
            elif target == "jung" and jung in ADJACENT_KEYS:
                new_jung = self.rng.choice(ADJACENT_KEYS[jung])
                return compose(cho, new_jung, jong)

        elif typo_type == "double":
            # 쌍자음 ↔ 단자음 오류
            if cho in DOUBLE_CONSONANT_MAP:
                new_cho = DOUBLE_CONSONANT_MAP[cho]
                return compose(new_cho, jung, jong)

        elif typo_type == "split":
            # 자모 분리 (예: "안" → "아ㄴ")
            if jong:
                # 종성이 있으면 종성을 분리
                base = compose(cho, jung, "")
                return base + jong
            else:
                # 종성이 없으면 초성을 분리
                base = compose("ㅇ", jung, "")  # 'ㅇ'을 초성으로 사용
                return cho + base

        elif typo_type == "swap":
            # 초성/종성 위치 바꿈 (의미가 약간 다른 오타)
            if jong and jong in CHOSUNG:
                # 종성을 다음 글자의 초성처럼 분리
                base = compose(cho, jung, "")
                return base + jong

        # 적용 불가시 원래 문자 반환
        return char

    def generate_typos(self, text: str, typo_rate: float) -> TypoResult:
        """텍스트에 오타를 생성.

        Args:
            text: 원본 텍스트
            typo_rate: 오타 확률 (0.0 ~ 1.0)

        Returns:
            오타 생성 결과
        """
        if typo_rate <= 0:
            return TypoResult(
                original=text, modified=text, typo_count=0, typo_positions=[]
            )

        result = []
        typo_positions = []
        typo_count = 0

        for i, char in enumerate(text):
            if is_hangul_syllable(char) and self.rng.random() < typo_rate:
                modified_char = self._apply_typo_to_syllable(char)
                if modified_char != char:
                    typo_count += 1
                    typo_positions.append(i)
                result.append(modified_char)
            else:
                result.append(char)

        return TypoResult(
            original=text,
            modified="".join(result),
            typo_count=typo_count,
            typo_positions=typo_positions,
        )


def create_typo_generator(seed: int | None = None) -> KoreanTypoGenerator:
    """오타 생성기 팩토리 함수."""
    return KoreanTypoGenerator(seed)


if __name__ == "__main__":
    # 테스트
    generator = create_typo_generator(seed=42)

    test_texts = [
        "안녕하세요",
        "함수를 만들어주세요",
        "다음 프로그래밍 문제를 풀어주세요",
        "두 정수의 합을 구하는 함수를 작성하세요",
    ]

    for text in test_texts:
        print(f"\n원본: {text}")
        for rate in [0.02, 0.05, 0.10]:
            result = generator.generate_typos(text, rate)
            print(f"  {rate*100:.0f}%: {result.modified} (오타 {result.typo_count}개)")
