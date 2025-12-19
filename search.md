# 오타와 AI 모델 정확도 관련 연구 논문 조사

## 영어 논문 (주요 연구)

### 1. Reasoning Robustness of LLMs to Adversarial Typographical Errors (EMNLP 2024)
- **링크**: https://arxiv.org/html/2411.05345v1
- **핵심 발견**:
  - 1글자 수정만으로 Mistral-7B 정확도 43.7% → 38.6% 하락
  - 8글자 수정 시 19.2%까지 성능 저하
  - Adversarial Typo Attack (ATA) 알고리즘 제안
  - 작은 모델에서 생성된 적대적 프롬프트가 Vicuna-13B, Vicuna-33B, Mixtral-8×7B 등 큰 모델에도 영향

### 2. Resilience of Large Language Models for Noisy Instructions (2024.04)
- **링크**: https://arxiv.org/html/2404.09754v1
- **핵심 발견**:
  - 사용자 입력의 40% 이상이 오타/문법 오류 포함
  - Word-Error-Rate (WER) 증가에 따라 성능 정확도 비례 하락
  - ChatGPT-3.5도 Mistral, Llama 등 오픈소스 모델만큼 취약
  - 문법 오류보다 오타에 더 취약

### 3. Evaluating Robustness of LLMs Against Multilingual Typographical Errors (2025.10)
- **링크**: https://arxiv.org/html/2510.09536
- **핵심 발견**:
  - 다국어 오타 연구 (Gemma, Qwen, OLMo 모델 패밀리)
  - 5개 다국어 태스크에서 0%, 10%, 40%, 70% 오타율 테스트
  - 영어 중심 연구의 한계를 지적하고 다국어 환경에서의 오타 영향 분석

### 4. Large Language Models Robustness Against Perturbation (Scientific Reports, 2025.12)
- **링크**: https://www.nature.com/articles/s41598-025-29770-0
- **핵심 발견**:
  - GPT-4o, LLaMA3.3-70B 등 6개 SOTA 모델 평가
  - 오타와 단어 치환 두 가지 perturbation 유형 테스트
  - LLM이 오류 없는 정제된 데이터로 학습되어 실제 사용자 오류에 취약

### 5. Exploring Robustness of Multilingual LLMs on Real-World Noisy Data (2025.01)
- **링크**: https://arxiv.org/abs/2501.08322
- **핵심 발견**:
  - 6개 언어, 9개 모델 (0.2B ~ 13B 파라미터) 테스트
  - NLI, NER, Intent Classification 3가지 태스크
  - Wikipedia 편집 기록으로 실제 오타 사전 구축
  - 클린/노이즈 데이터 간 2.3~4.3% 절대 성능 차이
  - mT5 모델이 BLOOM, Falcon, BERT보다 더 견고함

### 6. Investigating the Impact of Linguistic Errors of Prompts on LLM Accuracy (2023)
- **링크**: https://www.researchgate.net/publication/387172737_Investigating_the_Impact_of_Linguistic_Errors_of_Prompts_on_LLM_Accuracy
- **핵심 발견**:
  - 철자 오류, 문법 오류가 LLM 정확도에 미치는 체계적 분석
  - 적대적 입력 위협 완화 메커니즘 필요성 강조
  - 소스 코드: github.com/Pro-GenAI/PromptSpell

### 7. Robustness of LLMs to Perturbations in Text (2024.07)
- **링크**: https://arxiv.org/html/2407.08989v1
- **핵심 발견**:
  - 형태학적 변이에 대한 LLM 견고성 연구
  - 다양한 수준의 노이즈를 인위적으로 주입하여 평가

### 8. MIT 연구: LLMs in Medical Context (2025)
- **링크**: https://news.mit.edu/2025/llms-factor-unrelated-information-when-recommending-medical-treatments-0623
- **핵심 발견**:
  - 오타나 성별 중립 대명사가 포함된 메시지에서 LLM이 다르게 응답
  - 포맷팅 오류(여분의 공백 등)도 LLM 응답에 유의미한 변화 유발
  - **인간 임상의는 이러한 변화에 영향받지 않음** - "LLM은 인간이 영향받지 않는 변화에 취약"

---

## 추가 영어 자료

### 오픈소스 프로젝트
- **GitHub: llm-typos**: https://github.com/cx0/llm-typos
  - 오타와 일반적인 철자 오류가 LLM 태스크 성능에 미치는 영향 측정

### 벤치마크/프레임워크
- **PromptRobust**: https://www.researchgate.net/publication/385968699_PromptRobust_Towards_Evaluating_the_Robustness_of_Large_Language_Models_on_Adversarial_Prompts
  - 적대적 프롬프트에 대한 LLM 견고성 평가 벤치마크
  - 다양한 수준의 적대적 텍스트 공격 사용

### 서베이 논문
- **Evaluating and Improving Robustness in LLMs: A Survey** (2025.06): https://arxiv.org/html/2506.11111v2
  - 실제 사용자 프롬프트의 다양한 노이즈(철자 오류, 문법 오류, 모호성, 유도 편향) 분석
  - PromptBench 참조

### 메커니즘 해석 연구
- **Tracing Typos in LLMs** (LessWrong): https://www.lesswrong.com/posts/523bkuMjSjKjG8jn6/tracing-typos-in-llms-my-attempt-at-understanding-how-models
  - Llama-3.2-1B의 첫 번째 레이어에서 "subword merging head" 발견
  - 오타 처리에 특화된 뉴런/어텐션 헤드 존재 가설

---

## 한국어 논문

**직접적인 "한글 오타 + AI 성능" 연구는 거의 전무함**

### 관련 연구

| 주제 | 출처 | 내용 |
|------|------|------|
| 한국어 형태소 분석기 오타 교정 | [공개SW 포털](https://www.oss.kr/oss_guide/show/abc5db40-c9e1-4f52-8d3a-262c178318a0) | Kiwi 형태소 분석기: 오타 자동 교정 기능 (v0.13.0+), 웹 텍스트 87%, 문어 텍스트 94% 정확도 |
| 한국어 데이터 증강 | [MDPI: Text Data Augmentation for Korean](https://www.mdpi.com/2076-3417/12/7/3425) | 한국어 NLP 모델의 데이터 증강 기법 연구, 영어 외 언어의 데이터 증강 어려움 지적 |
| 한국어 LLM 평가 표준화 | [HRET (Haerae Evaluation Toolkit)](https://arxiv.org/html/2503.22968) | 한국어 LLM 평가의 재현성/비교 가능성 프레임워크 |
| LLM 오류 탐지 | [대한영상의학회지](https://jksronline.org/DOIx.php?id=10.3348/jksr.2024.0080) | GPT-4의 판독문 오류 발견율 82.7% (의사 6명 중 중간 수준) |

### 검색 제안
한글 오타와 AI 성능에 대한 더 구체적인 연구를 찾으려면:
- RISS (학술연구정보서비스)
- DBpia
- Google Scholar

키워드: "한국어 노이즈", "한국어 텍스트 오류", "Korean typo robustness", "한국어 NLP 견고성"

---

## 핵심 시사점

1. **오타 1개만으로도 성능 5~10% 하락** 가능
2. **오타율 10% 수준**에서 대부분 모델이 유의미한 성능 저하
3. **한국어 오타 연구는 거의 전무** → 본 실험이 선구적 연구가 될 수 있음
4. MIT 연구에 따르면 **인간은 오타에 영향받지 않지만 LLM은 취약**
5. 문법 오류보다 **철자 오류(오타)에 더 취약**한 경향

---

## 본 실험과의 연관성

| 기존 연구 | 본 실험 |
|-----------|---------|
| 주로 영어 중심 | **한국어** 프롬프트 |
| 일반 NLP 태스크 | **코드 생성** (HumanEval) |
| 단일 모델 또는 동일 계열 | **다중 프로바이더** (OpenAI, Google, Anthropic) |
| 적대적 오타 공격 위주 | **자연스러운 한글 오타** (자모 분리, 인접키 등) |

**연구 공백**: 한국어 오타가 코드 생성 AI에 미치는 영향은 아직 연구되지 않은 영역

---

*조사일: 2025-12-19*
