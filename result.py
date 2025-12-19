# %% [markdown]
# # AI 오타 내성 실험 결과 분석
#
# 이 노트북은 AI 모델에서 한글 프롬프트의 오타가 코드 생성 품질에 미치는 영향을 분석합니다.

# %% 라이브러리 임포트
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정 (macOS)
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# %% 데이터 로드
def load_results(results_dir: str = "results") -> pd.DataFrame:
    """가장 최근 실험 결과 로드."""
    results_path = Path(results_dir)

    # 가장 최근 결과 파일 찾기
    result_files = sorted(results_path.glob("results_*.jsonl"), reverse=True)

    if not result_files:
        raise FileNotFoundError("결과 파일이 없습니다. 먼저 실험을 실행하세요.")

    latest_file = result_files[0]
    print(f"로드 중: {latest_file}")

    # JSONL 파일 로드
    records = []
    with open(latest_file, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    df = pd.DataFrame(records)
    print(f"총 {len(df)} 건의 결과 로드됨")
    return df

# 데이터 로드
df = load_results()
df.head()

# %% 기본 통계
print("=" * 60)
print("실험 결과 요약")
print("=" * 60)

print(f"\n전체 pass@1: {df['passed'].mean():.2%}")
print(f"총 시행 수: {len(df)}")

print("\n모델별 pass@1:")
for model, group in df.groupby("model"):
    print(f"  {model}: {group['passed'].mean():.2%}")

print("\n난이도별 pass@1:")
for diff, group in df.groupby("difficulty"):
    print(f"  {diff}: {group['passed'].mean():.2%}")

print("\n오타율별 pass@1:")
for rate, group in df.groupby("typo_rate"):
    print(f"  {rate*100:.0f}%: {group['passed'].mean():.2%}")

# %% [markdown]
# ## 1. 모델별 pass@1 비교

# %% 모델별 pass@1 차트
fig, ax = plt.subplots(figsize=(10, 6))

model_stats = df.groupby("model")["passed"].mean().sort_values(ascending=False)
colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0'][:len(model_stats)]

bars = ax.bar(model_stats.index, model_stats.values, color=colors, edgecolor='black')
ax.set_ylabel("Pass@1", fontsize=12)
ax.set_xlabel("모델", fontsize=12)
ax.set_title("모델별 코드 생성 성공률 (Pass@1)", fontsize=14, fontweight='bold')
# Y축 범위 자동 조정 (여유 10%)
y_min = max(0, model_stats.min() - 0.1)
y_max = min(1, model_stats.max() + 0.1)
ax.set_ylim(y_min, y_max)

# 막대 위에 값 표시
for bar, val in zip(bars, model_stats.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.1%}', ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. 오타율에 따른 pass@1 변화 (모델별 + 전체 평균)

# %% 오타율별 pass@1 차트 (모델별 + 전체 평균)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 모델별로 오타율에 따른 pass@1 계산
pivot = df.pivot_table(values="passed", index="typo_rate", columns="model", aggfunc="mean")
overall = df.groupby("typo_rate")["passed"].mean()

markers = ['o', 's', '^', 'D', 'v', 'p']
colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#E91E63', '#00BCD4']
typo_rates = sorted(df["typo_rate"].unique())

# 차트 1: 모델별 Pass@1
ax = axes[0]
for i, model in enumerate(pivot.columns):
    ax.plot(pivot.index * 100, pivot[model],
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            linewidth=2, markersize=8, label=model)

ax.set_xlabel("오타율 (%)", fontsize=12)
ax.set_ylabel("Pass@1", fontsize=12)
ax.set_title("모델별 Pass@1 변화", fontsize=14, fontweight='bold')
# Y축 범위 자동 조정
all_values = pivot.values.flatten()
y_min = max(0, all_values.min() - 0.05)
y_max = min(1, all_values.max() + 0.05)
ax.set_ylim(y_min, y_max)
ax.set_xticks([r * 100 for r in typo_rates])
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)

# 차트 2: 전체 평균
ax = axes[1]
ax.plot(overall.index * 100, overall.values,
        marker='o', color='#333333', linewidth=3, markersize=10, label='전체 평균')
ax.fill_between(overall.index * 100, overall.values, alpha=0.3, color='#333333')

ax.set_xlabel("오타율 (%)", fontsize=12)
ax.set_ylabel("Pass@1", fontsize=12)
ax.set_title("전체 평균 Pass@1 변화", fontsize=14, fontweight='bold')
# Y축 범위 자동 조정
y_min = max(0, overall.min() - 0.05)
y_max = min(1, overall.max() + 0.05)
ax.set_ylim(y_min, y_max)
ax.set_xticks([r * 100 for r in typo_rates])
ax.grid(True, alpha=0.3)

# 값 표시
for x, y in zip(overall.index * 100, overall.values):
    ax.annotate(f'{y:.1%}', (x, y), textcoords="offset points", xytext=(0, 10),
                ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. 난이도별 × 오타율별 분석

# %% 난이도별 오타율 영향 차트
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for idx, difficulty in enumerate(["easy", "hard"]):
    ax = axes[idx]
    subset = df[df["difficulty"] == difficulty]
    pivot = subset.pivot_table(values="passed", index="typo_rate", columns="model", aggfunc="mean")

    for i, model in enumerate(pivot.columns):
        ax.plot(pivot.index * 100, pivot[model],
                marker=markers[i % len(markers)],
                color=colors[i % len(colors)],
                linewidth=2, markersize=8, label=model)

    ax.set_xlabel("오타율 (%)", fontsize=12)
    ax.set_ylabel("Pass@1", fontsize=12)
    ax.set_title(f"{'쉬운' if difficulty == 'easy' else '어려운'} 문제", fontsize=13, fontweight='bold')
    # Y축 범위 자동 조정
    if len(pivot) > 0:
        all_vals = pivot.values.flatten()
        y_min = max(0, all_vals.min() - 0.05)
        y_max = min(1, all_vals.max() + 0.05)
        ax.set_ylim(y_min, y_max)
    ax.set_xticks([r * 100 for r in typo_rates])
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle("난이도별 오타율 영향 분석", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. 오타율 증가에 따른 성능 저하율 (모델별 + 전체 평균)

# %% 성능 저하율 계산
print("=" * 60)
print("오타율 증가에 따른 성능 저하 분석")
print("=" * 60)

# 기준점: 0% 오타
baseline = df[df["typo_rate"] == 0.0].groupby("model")["passed"].mean()
baseline_overall = df[df["typo_rate"] == 0.0]["passed"].mean()
typo_rates = sorted([r for r in df["typo_rate"].unique() if r > 0])

print("\n기준점 (0% 오타):")
for model, rate in baseline.items():
    print(f"  {model}: {rate:.2%}")
print(f"  [전체 평균]: {baseline_overall:.2%}")

print("\n오타율별 성능 저하율:")
for typo_rate in typo_rates:
    print(f"\n  오타율 {typo_rate*100:.0f}%:")
    current = df[df["typo_rate"] == typo_rate].groupby("model")["passed"].mean()
    current_overall = df[df["typo_rate"] == typo_rate]["passed"].mean()
    for model in baseline.index:
        if model in current.index:
            degradation = (baseline[model] - current[model]) / baseline[model] * 100 if baseline[model] > 0 else 0
            print(f"    {model}: {degradation:+.1f}% 저하")
    deg_overall = (baseline_overall - current_overall) / baseline_overall * 100 if baseline_overall > 0 else 0
    print(f"    [전체 평균]: {deg_overall:+.1f}% 저하")

# %% 성능 저하율 차트 (모델별 + 전체 평균)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

typo_rate_labels = ["0%"] + [f"{r*100:.0f}%" for r in typo_rates]
all_typo_rates = [0.0] + typo_rates

# 모델별 저하율 데이터 계산
degradation_by_model = {}
for model in baseline.index:
    model_baseline = baseline[model]
    degradation_by_model[model] = []
    for typo_rate in all_typo_rates:
        current = df[(df["typo_rate"] == typo_rate) & (df["model"] == model)]["passed"].mean()
        if typo_rate == 0:
            degradation = 0
        else:
            degradation = (model_baseline - current) / model_baseline * 100 if model_baseline > 0 else 0
        degradation_by_model[model].append(degradation)

# 전체 평균 저하율
degradation_overall = []
for typo_rate in all_typo_rates:
    current = df[df["typo_rate"] == typo_rate]["passed"].mean()
    if typo_rate == 0:
        degradation = 0
    else:
        degradation = (baseline_overall - current) / baseline_overall * 100 if baseline_overall > 0 else 0
    degradation_overall.append(degradation)

# 차트 1: 모델별 저하율 라인 차트
ax = axes[0]
for i, (model, degs) in enumerate(degradation_by_model.items()):
    ax.plot(typo_rate_labels, degs,
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            linewidth=2, markersize=8, label=model)

ax.set_xlabel("오타율", fontsize=12)
ax.set_ylabel("성능 저하율 (%)", fontsize=12)
ax.set_title("모델별 성능 저하율", fontsize=14, fontweight='bold')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)

# 차트 2: 전체 평균 저하율 막대 + 라인
ax = axes[1]
bar_colors = ['#4CAF50' if d <= 0 else '#F44336' for d in degradation_overall]
bars = ax.bar(typo_rate_labels, degradation_overall, color=bar_colors, edgecolor='black', alpha=0.7)
ax.plot(typo_rate_labels, degradation_overall, marker='o', color='#333333', linewidth=2, markersize=8)

ax.set_xlabel("오타율", fontsize=12)
ax.set_ylabel("성능 저하율 (%)", fontsize=12)
ax.set_title("전체 평균 성능 저하율", fontsize=14, fontweight='bold')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.grid(True, alpha=0.3, axis='y')

# 값 표시
for bar, val in zip(bars, degradation_overall):
    ypos = bar.get_height() + 1 if val >= 0 else bar.get_height() - 3
    ax.text(bar.get_x() + bar.get_width()/2, ypos,
            f'{val:.1f}%', ha='center', va='bottom' if val >= 0 else 'top',
            fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

# %% 성능 저하율 히트맵 (모델별 상세)
fig, ax = plt.subplots(figsize=(12, 6))

# 저하율 데이터 준비
degradation_data = []
for model in baseline.index:
    model_baseline = baseline[model]
    for typo_rate in all_typo_rates:
        current = df[(df["typo_rate"] == typo_rate) & (df["model"] == model)]["passed"].mean()
        if typo_rate == 0:
            degradation = 0
        else:
            degradation = (model_baseline - current) / model_baseline * 100 if model_baseline > 0 else 0
        degradation_data.append({
            "model": model,
            "typo_rate": f"{typo_rate*100:.0f}%",
            "degradation": degradation
        })

# 전체 평균 행 추가
for i, typo_rate in enumerate(all_typo_rates):
    degradation_data.append({
        "model": "[전체 평균]",
        "typo_rate": f"{typo_rate*100:.0f}%",
        "degradation": degradation_overall[i]
    })

deg_df = pd.DataFrame(degradation_data)
pivot_deg = deg_df.pivot(index="model", columns="typo_rate", values="degradation")
pivot_deg = pivot_deg[typo_rate_labels]  # 순서 정렬

# 히트맵
im = ax.imshow(pivot_deg.values, cmap="RdYlGn_r", aspect="auto", vmin=-10, vmax=50)

ax.set_xticks(range(len(pivot_deg.columns)))
ax.set_xticklabels(pivot_deg.columns)
ax.set_yticks(range(len(pivot_deg.index)))
ax.set_yticklabels(pivot_deg.index)

ax.set_xlabel("오타율", fontsize=12)
ax.set_ylabel("모델", fontsize=12)
ax.set_title("오타율별 성능 저하율 히트맵 (%)", fontsize=14, fontweight='bold')

# 값 표시
for i in range(len(pivot_deg.index)):
    for j in range(len(pivot_deg.columns)):
        val = pivot_deg.values[i, j]
        color = "white" if abs(val) > 20 else "black"
        ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=10)

plt.colorbar(im, ax=ax, label="성능 저하율 (%)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. 통계적 요약

# %% 최종 요약
print("=" * 60)
print("최종 분석 결과")
print("=" * 60)

# 전체 요약
overall_by_typo = df.groupby("typo_rate")["passed"].mean()
print("\n[전체 오타율별 Pass@1]")
for rate, val in overall_by_typo.items():
    print(f"  {rate*100:.0f}%: {val:.2%}")

# 모델별 오타 내성 순위
print("\n[모델별 오타 내성 순위]")
print("(10% 오타율 기준 성능 저하율이 낮을수록 좋음)")

resistance = {}
for model in baseline.index:
    base = baseline[model]
    at_10 = df[(df["typo_rate"] == 0.10) & (df["model"] == model)]["passed"].mean()
    deg = (base - at_10) / base * 100 if base > 0 else 0
    resistance[model] = deg

for rank, (model, deg) in enumerate(sorted(resistance.items(), key=lambda x: x[1]), 1):
    print(f"  {rank}. {model}: {deg:.1f}% 저하")

print("\n" + "=" * 60)
