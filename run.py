# %% [markdown]
# # AI 오타 내성 실험 실행 및 실시간 모니터링
#
# 이 노트북은 실험을 실행하고 실시간으로 결과를 시각화합니다.
# VSCode에서 `# %%` 셀 단위로 실행하세요.

# %% 라이브러리 임포트
import json
import sys
import time
import threading
from pathlib import Path
from datetime import datetime
from IPython.display import display, clear_output, HTML

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 프로젝트 루트를 경로에 추가
sys.path.insert(0, str(Path.cwd()))

from src.experiment import create_experiment, print_summary
from src.config import config

# 한글 폰트 설정 (macOS)
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

print("라이브러리 로드 완료")


# %% 실험 설정
# 테스트할 모델 (원하는 모델로 수정)
MODELS = [
    # GPT-5.2 시리즈 (2025년 12월, 최신 flagship)
    "gpt-5.2",
    # GPT-5 시리즈 (2025년 8월)
    "gpt-5-mini",
    # GPT-4.1 시리즈 (2025년 4월)
    "gpt-4.1",
    "gpt-4.1-mini",
    # Gemini 3 시리즈 (2025년 12월, 최신)
    # "gemini-3-pro-preview",
    "gemini-3-flash-preview",
    # Gemini 2.5 시리즈 (stable)
    # "gemini-2.5-pro",
    "gemini-2.5-flash",
    # Claude (API 키 필요시 주석 해제)
    # "claude-sonnet-4-20250514",
]

# 실험 파라미터
# SAMPLE_SIZE = 20       # 문제 수: 20, 50, 164
SAMPLE_SIZE = 50       # 문제 수: 20, 50, 164
TYPO_RATES = [0.0, 0.02, 0.15, 0.30]  # 오타율
# TYPO_RATES = [0.0]  # 오타율
TRIALS = 5             # 조건당 반복 횟수
# TRIALS = 1             # 조건당 반복 횟수
SEED = 42              # 랜덤 시드
MAX_WORKERS = 32       # 병렬 처리 워커 수

# 출력 파일
OUTPUT_FILE = "output.json"

print("=" * 50)
print("실험 설정")
print("=" * 50)
print(f"모델: {MODELS}")
print(f"샘플 크기: {SAMPLE_SIZE}")
print(f"오타율: {TYPO_RATES}")
print(f"반복: {TRIALS}회")
print(f"병렬 워커: {MAX_WORKERS}")
print(f"총 시행: {len(MODELS) * SAMPLE_SIZE * len(TYPO_RATES) * TRIALS}회")
print(f"출력 파일: {OUTPUT_FILE}")

# %% 실험 실행

experiment = None
experiment_thread = None
experiment_running = False

def run_experiment_background():
    """백그라운드에서 실험 실행 (출력 없이)."""
    global experiment, experiment_running
    experiment_running = True
    try:
        experiment = create_experiment(
            models=MODELS,
            sample_size=SAMPLE_SIZE,
            typo_rates=TYPO_RATES,
            trials_per_condition=TRIALS,
            seed=SEED,
            realtime_output=OUTPUT_FILE,
            max_workers=MAX_WORKERS,
        )
        # progress=False: LiveMonitor가 실시간 뷰 제공하므로 stdout 출력 비활성화
        experiment.run(progress=False)
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        experiment_running = False

def start_experiment():
    """실험 시작."""
    global experiment_thread
    if experiment_running:
        print("이미 실험이 진행 중입니다.")
        return
    experiment_thread = threading.Thread(target=run_experiment_background)
    experiment_thread.start()
    print("실험이 백그라운드에서 시작되었습니다.")
    print(f"결과는 {OUTPUT_FILE}에 실시간으로 저장됩니다.")

def stop_experiment():
    """실험 중지 (현재는 프로세스 종료만 가능)."""
    print("실험을 중지하려면 커널을 재시작하세요.")

# 실험 시작!
start_experiment()

def load_output(max_retries: int = 3, retry_delay: float = 0.5) -> dict | None:
    """output.json 로드 (파일 쓰기 중 충돌 시 재시도)."""
    output_path = Path(OUTPUT_FILE)
    if not output_path.exists():
        return None

    for attempt in range(max_retries):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            return None
    return None

def show_status():
    """현재 상태 출력."""
    data = load_output()
    if not data:
        print("아직 결과가 없습니다.")
        return

    progress = data.get("progress", {})
    current = progress.get("current", 0)
    total = progress.get("total", 0)
    pct = (current / total * 100) if total > 0 else 0

    print("=" * 50)
    print(f"상태: {data.get('status', 'unknown')}")
    print(f"진행률: {current}/{total} ({pct:.1f}%)")

    if "stats" in data:
        stats = data["stats"]
        print(f"\n전체 Pass@1: {stats['pass_rate']:.2%}")
        print(f"  성공: {stats['passed']}, 실패: {stats['failed']}")

        if "by_model" in stats:
            print("\n모델별 Pass@1:")
            for model, s in stats["by_model"].items():
                print(f"  {model}: {s['pass_rate']:.2%} ({s['passed']}/{s['total']})")

        if "by_typo_rate" in stats:
            print("\n오타율별 Pass@1:")
            for rate, s in sorted(stats["by_typo_rate"].items(), key=lambda x: float(x[0])):
                print(f"  {float(rate)*100:.0f}%: {s['pass_rate']:.2%} ({s['passed']}/{s['total']})")

    print("=" * 50)

# 상태 확인
show_status()

class LiveMonitor:
    """Plotly 기반 실시간 모니터링 대시보드.

    IPython display로 차트를 주기적으로 갱신합니다.
    """

    COLORS = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#E91E63', '#00BCD4', '#795548', '#607D8B']

    def __init__(self):
        self.running = False

    def create_figure(self, data: dict | None) -> go.Figure:
        """현재 데이터로 Figure 생성."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "모델별 Pass@1",
                "모델별 오타율 변화",
                "전체 평균 Pass@1",
                "진행 상황"
            ),
            specs=[
                [{"type": "bar"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "indicator"}]
            ],
            vertical_spacing=0.15,
            horizontal_spacing=0.1,
        )

        if data and "stats" in data:
            stats = data["stats"]
            results = data.get("results", [])
            progress = data.get("progress", {})

            # 1. 모델별 Pass@1 (막대)
            if "by_model" in stats:
                models = list(stats["by_model"].keys())
                rates = [stats["by_model"][m]["pass_rate"] for m in models]
                fig.add_trace(
                    go.Bar(
                        x=models, y=rates,
                        text=[f"{r:.1%}" for r in rates],
                        textposition="outside",
                        marker_color=self.COLORS[:len(models)],
                        name="모델별"
                    ),
                    row=1, col=1
                )

            # 2. 모델별 오타율 변화 (선)
            if results:
                df = pd.DataFrame(results)
                if "typo_rate" in df.columns and "model" in df.columns:
                    pivot = df.pivot_table(values="passed", index="typo_rate", columns="model", aggfunc="mean")
                    for i, model in enumerate(pivot.columns):
                        fig.add_trace(
                            go.Scatter(
                                x=pivot.index * 100,
                                y=pivot[model],
                                mode='lines+markers',
                                name=model,
                                line=dict(width=2, color=self.COLORS[i % len(self.COLORS)]),
                                marker=dict(size=8),
                            ),
                            row=1, col=2
                        )

            # 3. 전체 평균 (선)
            if "by_typo_rate" in stats:
                typo_data = stats["by_typo_rate"]
                rates_sorted = sorted(typo_data.items(), key=lambda x: float(x[0]))
                x = [float(r[0]) * 100 for r in rates_sorted]
                y = [r[1]["pass_rate"] for r in rates_sorted]
                fig.add_trace(
                    go.Scatter(
                        x=x, y=y,
                        mode='lines+markers+text',
                        text=[f"{yi:.1%}" for yi in y],
                        textposition="top center",
                        line=dict(width=3, color='#333'),
                        marker=dict(size=10),
                        name="전체 평균"
                    ),
                    row=2, col=1
                )

            # 4. 진행률 (인디케이터)
            current = progress.get("current", 0)
            total = progress.get("total", 1)
            pct = (current / total * 100) if total > 0 else 0
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=pct,
                    title={'text': f"완료: {current}/{total}"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#4CAF50"},
                        'steps': [
                            {'range': [0, 50], 'color': "#E8F5E9"},
                            {'range': [50, 80], 'color': "#C8E6C9"},
                            {'range': [80, 100], 'color': "#A5D6A7"},
                        ],
                    },
                ),
                row=2, col=2
            )
        else:
            # 데이터 없을 때 빈 인디케이터
            fig.add_trace(
                go.Indicator(mode="gauge+number", value=0, title={'text': "대기 중..."}),
                row=2, col=2
            )

        # 레이아웃 설정
        fig.update_layout(
            height=600,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            title_text="AI 오타 내성 실험 - 실시간 대시보드",
            title_x=0.5,
        )

        fig.update_xaxes(title_text="모델", row=1, col=1)
        fig.update_yaxes(title_text="Pass@1", range=[0, 1], row=1, col=1)
        fig.update_xaxes(title_text="오타율 (%)", row=1, col=2)
        fig.update_yaxes(title_text="Pass@1", range=[0, 1], row=1, col=2)
        fig.update_xaxes(title_text="오타율 (%)", row=2, col=1)
        fig.update_yaxes(title_text="Pass@1", range=[0, 1], row=2, col=1)

        return fig

    def start(self, interval: float = 2.0, max_iterations: int = 10000):
        """실시간 모니터링 시작."""
        from IPython.display import display, clear_output

        self.running = True
        print(f"실시간 모니터링 시작 (갱신 간격: {interval}초)")

        try:
            for i in range(max_iterations):
                if not self.running:
                    break

                data = load_output()
                fig = self.create_figure(data)

                clear_output(wait=True)
                display(fig)

                # 완료 체크
                if data and data.get("status") == "completed":
                    print(f"실험 완료! (총 {i+1}회 갱신)")
                    break

                time.sleep(interval)
        except KeyboardInterrupt:
            print("모니터링 중지됨")
        finally:
            self.running = False

    def stop(self):
        """모니터링 중지."""
        self.running = False


# 실시간 모니터 인스턴스
live_monitor = LiveMonitor()
live_monitor.start(interval=1, max_iterations=20000)

# %% [markdown]
# ## 5. 최종 결과 분석

# %% 최종 결과 로드
def load_final_results() -> pd.DataFrame | None:
    """최종 결과를 DataFrame으로 로드."""
    data = load_output()
    if not data or not data.get("results"):
        print("결과가 없습니다.")
        return None

    df = pd.DataFrame(data["results"])
    print(f"총 {len(df)} 건의 결과 로드됨")
    return df

df = load_final_results()
if df is not None:
    df.head()

# %% 모델별 × 오타율별 상세 분석
def plot_detailed_analysis(df: pd.DataFrame):
    """상세 분석 차트."""
    if df is None or len(df) == 0:
        print("데이터가 없습니다.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 모델별 Pass@1 (전체 평균 포함)
    ax = axes[0, 0]
    model_stats = df.groupby("model")["passed"].mean().sort_values(ascending=False)
    overall_avg = df["passed"].mean()

    # 모델 + 전체평균
    labels = list(model_stats.index) + ["전체 평균"]
    values = list(model_stats.values) + [overall_avg]
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0'][:len(model_stats)] + ['#333333']

    bars = ax.bar(labels, values, color=colors, edgecolor='black')
    ax.set_ylabel("Pass@1")
    ax.set_title("모델별 Pass@1 (전체 평균 포함)", fontsize=13, fontweight='bold')

    # Y축 자동 조정
    if values:
        y_min = max(0, min(values) - 0.1)
        y_max = min(1, max(values) + 0.1)
        ax.set_ylim(y_min, y_max)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 2. 오타율에 따른 Pass@1 (모델별 + 전체 평균)
    ax = axes[0, 1]
    pivot = df.pivot_table(values="passed", index="typo_rate", columns="model", aggfunc="mean")
    overall_by_typo = df.groupby("typo_rate")["passed"].mean()

    markers = ['o', 's', '^', 'D']
    colors_model = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0']

    all_values = []
    for i, model in enumerate(pivot.columns):
        ax.plot(pivot.index * 100, pivot[model],
                marker=markers[i % len(markers)],
                color=colors_model[i % len(colors_model)],
                linewidth=2, markersize=8, label=model, alpha=0.7)
        all_values.extend(pivot[model].tolist())

    # 전체 평균 (굵은 검정선)
    ax.plot(overall_by_typo.index * 100, overall_by_typo.values,
            marker='*', color='#333333', linewidth=4, markersize=12,
            label='전체 평균', zorder=10)
    all_values.extend(overall_by_typo.values.tolist())

    ax.set_xlabel("오타율 (%)")
    ax.set_ylabel("Pass@1")
    ax.set_title("오타율별 Pass@1 (모델별 + 전체 평균)", fontsize=13, fontweight='bold')

    # Y축 자동 조정
    if all_values:
        y_min = max(0, min(all_values) - 0.05)
        y_max = min(1, max(all_values) + 0.05)
        ax.set_ylim(y_min, y_max)

    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # 3. 오타율별 성능 저하량 (모델별 + 전체 평균)
    ax = axes[1, 0]
    baseline = df[df["typo_rate"] == 0.0].groupby("model")["passed"].mean()
    overall_baseline = df[df["typo_rate"] == 0.0]["passed"].mean()

    typo_rates = sorted([r for r in df["typo_rate"].unique() if r > 0])

    all_deg_values = []
    for i, model in enumerate(baseline.index):
        model_baseline = baseline[model]
        degradations = []
        for tr in typo_rates:
            current = df[(df["typo_rate"] == tr) & (df["model"] == model)]["passed"].mean()
            deg = (model_baseline - current) * 100  # 절대 저하량
            degradations.append(deg)
        ax.plot([r * 100 for r in typo_rates], degradations,
                marker=markers[i % len(markers)],
                color=colors_model[i % len(colors_model)],
                linewidth=2, markersize=8, label=model, alpha=0.7)
        all_deg_values.extend(degradations)

    # 전체 평균 저하량
    overall_degradations = []
    for tr in typo_rates:
        current = df[df["typo_rate"] == tr]["passed"].mean()
        deg = (overall_baseline - current) * 100
        overall_degradations.append(deg)
    ax.plot([r * 100 for r in typo_rates], overall_degradations,
            marker='*', color='#333333', linewidth=4, markersize=12,
            label='전체 평균', zorder=10)
    all_deg_values.extend(overall_degradations)

    ax.set_xlabel("오타율 (%)")
    ax.set_ylabel("Pass@1 저하량 (%p)")
    ax.set_title("오타율별 Pass@1 저하량", fontsize=13, fontweight='bold')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    # Y축 자동 조정
    if all_deg_values:
        y_min = min(all_deg_values) - 2
        y_max = max(all_deg_values) + 2
        ax.set_ylim(y_min, y_max)

    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # 4. 성능 저하율 히트맵 (전체 평균 포함)
    ax = axes[1, 1]
    degradation_data = []

    # 모델별 저하율
    for model in baseline.index:
        model_baseline = baseline[model]
        for typo_rate in sorted(df["typo_rate"].unique()):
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

    # 전체 평균 저하율
    for typo_rate in sorted(df["typo_rate"].unique()):
        current = df[df["typo_rate"] == typo_rate]["passed"].mean()
        if typo_rate == 0:
            degradation = 0
        else:
            degradation = (overall_baseline - current) / overall_baseline * 100 if overall_baseline > 0 else 0
        degradation_data.append({
            "model": "전체 평균",
            "typo_rate": f"{typo_rate*100:.0f}%",
            "degradation": degradation
        })

    if degradation_data:
        deg_df = pd.DataFrame(degradation_data)
        pivot_deg = deg_df.pivot(index="model", columns="typo_rate", values="degradation")
        # 컬럼 순서 정렬
        sorted_cols = sorted(pivot_deg.columns, key=lambda x: float(x.replace('%', '')))
        pivot_deg = pivot_deg[sorted_cols]

        # 전체 평균을 맨 아래로
        if "전체 평균" in pivot_deg.index:
            idx_order = [m for m in pivot_deg.index if m != "전체 평균"] + ["전체 평균"]
            pivot_deg = pivot_deg.reindex(idx_order)

        im = ax.imshow(pivot_deg.values, cmap="RdYlGn_r", aspect="auto", vmin=-10, vmax=50)
        ax.set_xticks(range(len(pivot_deg.columns)))
        ax.set_xticklabels(pivot_deg.columns)
        ax.set_yticks(range(len(pivot_deg.index)))
        ax.set_yticklabels(pivot_deg.index)
        ax.set_xlabel("오타율")
        ax.set_ylabel("모델")
        ax.set_title("오타율별 성능 저하율 (%) - 전체 평균 포함", fontsize=13, fontweight='bold')

        for i in range(len(pivot_deg.index)):
            for j in range(len(pivot_deg.columns)):
                val = pivot_deg.values[i, j]
                color = "white" if abs(val) > 20 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=10, fontweight='bold')

        plt.colorbar(im, ax=ax, label="성능 저하율 (%)")

    plt.tight_layout()
    plt.show()

if df is not None:
    plot_detailed_analysis(df)

# %% 최종 통계 출력
def print_final_stats(df: pd.DataFrame):
    """최종 통계 출력."""
    if df is None or len(df) == 0:
        print("데이터가 없습니다.")
        return

    print("=" * 60)
    print("최종 실험 결과")
    print("=" * 60)

    print(f"\n전체 Pass@1: {df['passed'].mean():.2%}")
    print(f"총 시행 수: {len(df)}")

    print("\n[모델별 Pass@1]")
    for model, group in df.groupby("model"):
        print(f"  {model}: {group['passed'].mean():.2%} ({group['passed'].sum()}/{len(group)})")

    print("\n[오타율별 Pass@1]")
    for rate, group in sorted(df.groupby("typo_rate")):
        print(f"  {rate*100:.0f}%: {group['passed'].mean():.2%}")

    if "difficulty" in df.columns:
        print("\n[난이도별 Pass@1]")
        for diff, group in df.groupby("difficulty"):
            print(f"  {diff}: {group['passed'].mean():.2%}")

    # 오타 내성 순위
    print("\n[오타 내성 순위] (10% 오타 시 성능 저하율 기준)")
    baseline = df[df["typo_rate"] == 0.0].groupby("model")["passed"].mean()
    resistance = {}
    for model in baseline.index:
        base = baseline[model]
        at_10 = df[(df["typo_rate"] == 0.10) & (df["model"] == model)]["passed"].mean()
        deg = (base - at_10) / base * 100 if base > 0 else 0
        resistance[model] = deg

    for rank, (model, deg) in enumerate(sorted(resistance.items(), key=lambda x: x[1]), 1):
        print(f"  {rank}. {model}: {deg:.1f}% 저하")

    print("=" * 60)

if df is not None:
    print_final_stats(df)

# %% [markdown]
# ## 6. 결과 저장

# %% 결과를 results 폴더에 저장
def save_results_to_folder(df: pd.DataFrame, folder: str = "results"):
    """결과를 results 폴더에 저장."""
    if df is None:
        print("저장할 데이터가 없습니다.")
        return

    results_dir = Path(folder)
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSONL로 저장
    jsonl_path = results_dir / f"results_{timestamp}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(row.to_dict(), ensure_ascii=False, default=str) + "\n")
    print(f"JSONL 저장: {jsonl_path}")

    # CSV로도 저장
    csv_path = results_dir / f"results_{timestamp}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"CSV 저장: {csv_path}")

# 저장 (원하면 아래 주석 해제)
# if df is not None:
#     save_results_to_folder(df)
