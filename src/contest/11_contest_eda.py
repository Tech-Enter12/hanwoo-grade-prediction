"""
T1. 대회 제공 데이터 EDA
- LAST_GRADE 클래스 분포
- 결측치(-99) 비율
- stn 매칭률 (train ↔ weather)
- FARM_UNIQUE_NO 매칭률 (train ↔ area, death)
- 수치 변수 기술통계 및 이상치
출력: output/tables/contest_eda_summary.csv, output/figures/eda_*.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
OUT_FIG = ROOT / 'output' / 'figures'
OUT_TBL = ROOT / 'output' / 'tables'
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)

MISSING_VAL = -99  # 대회 결측치 표기값

# ── 1. 데이터 로드 (dtype 다운캐스팅으로 메모리 절약) ──────────────────────
print("데이터 로드 중...")

train = pd.read_csv(
    DATA / 'hanwoo_train.csv',
    dtype={
        'stn': 'int32',
        'WEIGHT': 'float32',
        'BACKFAT': 'float32',
        'REA': 'float32',
        'WINDEX': 'float32',
        'INSFAT': 'float32',
        'YUKSAK': 'float32',
        'FATSAK': 'float32',
        'TISSUE': 'float32',
        'GROWTH': 'float32',
        'COST_AMT': 'float32',
        'AGE': 'int32',
    },
    parse_dates=['ABATT_DATE', 'BIRTH_YMD'],
    encoding='utf-8-sig',
)
weather = pd.read_csv(
    DATA / 'hanwoo_weather.csv',
    dtype={'stn': 'int32'},
    parse_dates=['date'],
    encoding='utf-8-sig',
)
area = pd.read_csv(DATA / 'hanwoo_area.csv', encoding='utf-8-sig')
death = pd.read_csv(DATA / 'hanwoo_death.csv', encoding='utf-8-sig')

print(f"train: {train.shape}, weather: {weather.shape}, area: {area.shape}, death: {death.shape}")

# ── 2. LAST_GRADE 클래스 분포 ─────────────────────────────────────────────
print("\n[LAST_GRADE 분포]")
grade_order = [
    '1++A', '1++B', '1++C',
    '1+A', '1+B', '1+C',
    '1A', '1B', '1C',
    '2A', '2B', '2C',
    '3A', '3B', '3C', '등외',
]
grade_counts = train['LAST_GRADE'].value_counts()
grade_counts = grade_counts.reindex([g for g in grade_order if g in grade_counts.index])
grade_pct = (grade_counts / len(train) * 100).round(2)

grade_df = pd.DataFrame({'count': grade_counts, 'pct': grade_pct})
print(grade_df.to_string())
grade_df.to_csv(OUT_TBL / 'grade_distribution.csv', encoding='utf-8-sig')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# 절대수
axes[0].bar(grade_df.index, grade_df['count'], color='steelblue')
axes[0].set_title('LAST_GRADE 클래스별 건수')
axes[0].set_xlabel('등급')
axes[0].set_ylabel('건수')
axes[0].tick_params(axis='x', rotation=45)
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
# 비율
axes[1].bar(grade_df.index, grade_df['pct'], color='coral')
axes[1].set_title('LAST_GRADE 클래스별 비율 (%)')
axes[1].set_xlabel('등급')
axes[1].set_ylabel('비율 (%)')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(OUT_FIG / 'eda_grade_distribution.png', dpi=300)
plt.close()
print("  → eda_grade_distribution.png 저장")

# ── 3. 결측치(-99) 비율 ──────────────────────────────────────────────────
print("\n[결측치(-99) 비율]")
num_cols = ['WEIGHT', 'BACKFAT', 'REA', 'WINDEX', 'INSFAT',
            'YUKSAK', 'FATSAK', 'TISSUE', 'GROWTH', 'COST_AMT', 'AGE']
missing_rows = {}
for col in num_cols:
    n_miss = (train[col] == MISSING_VAL).sum()
    missing_rows[col] = {
        'missing_count': n_miss,
        'missing_pct': round(n_miss / len(train) * 100, 2),
    }
missing_df = pd.DataFrame(missing_rows).T
print(missing_df.to_string())
missing_df.to_csv(OUT_TBL / 'missing_summary.csv', encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(10, 4))
missing_df['missing_pct'].plot(kind='bar', ax=ax, color='tomato')
ax.set_title('수치 변수 결측치(-99) 비율')
ax.set_ylabel('결측 비율 (%)')
ax.set_xlabel('')
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(OUT_FIG / 'eda_missing.png', dpi=300)
plt.close()
print("  → eda_missing.png 저장")

# ── 4. stn 매칭률 ─────────────────────────────────────────────────────────
print("\n[stn 매칭률]")
weather_stns = set(weather['stn'].unique())
train_stns = set(train['stn'].unique())
matched_stns = train_stns & weather_stns
unmatched_stns = train_stns - weather_stns

n_matched_rows = train['stn'].isin(matched_stns).sum()
stn_match_rate = n_matched_rows / len(train) * 100

print(f"  train 고유 stn: {len(train_stns)}")
print(f"  weather 고유 stn: {len(weather_stns)}")
print(f"  매칭된 stn: {len(matched_stns)}")
print(f"  미매칭 stn: {unmatched_stns}")
print(f"  stn 매칭 행 비율: {stn_match_rate:.2f}%")

stn_summary = {
    'train_unique_stns': len(train_stns),
    'weather_unique_stns': len(weather_stns),
    'matched_stns': len(matched_stns),
    'unmatched_stns': str(unmatched_stns),
    'row_match_rate_pct': round(stn_match_rate, 2),
}

# ── 5. FARM_UNIQUE_NO 매칭률 ──────────────────────────────────────────────
print("\n[FARM_UNIQUE_NO 매칭률]")
train_farms = set(train['FARM_UNIQUE_NO'].unique())
area_farms = set(area['FARM_UNIQUE_NO'].unique())
death_farms = set(death['FARM_UNIQUE_NO'].unique())

area_match_rows = train['FARM_UNIQUE_NO'].isin(area_farms).sum()
death_match_rows = train['FARM_UNIQUE_NO'].isin(death_farms).sum()

farm_summary = {
    'train_unique_farms': len(train_farms),
    'area_unique_farms': len(area_farms),
    'death_unique_farms': len(death_farms),
    'area_match_rows': area_match_rows,
    'area_match_pct': round(area_match_rows / len(train) * 100, 2),
    'death_match_rows': death_match_rows,
    'death_match_pct': round(death_match_rows / len(train) * 100, 2),
}
for k, v in farm_summary.items():
    print(f"  {k}: {v}")

# ── 6. 수치 변수 기술통계 (결측치 제외) ──────────────────────────────────
print("\n[수치 변수 기술통계 (결측치 제외)]")
desc_data = {}
for col in num_cols:
    valid = train.loc[train[col] != MISSING_VAL, col]
    desc_data[col] = valid.describe()
desc_df = pd.DataFrame(desc_data).T
print(desc_df.round(2).to_string())
desc_df.to_csv(OUT_TBL / 'numeric_stats.csv', encoding='utf-8-sig')

# 박스플롯 (결측치 제외)
key_cols = ['WEIGHT', 'BACKFAT', 'REA', 'AGE', 'INSFAT']
fig, axes = plt.subplots(1, len(key_cols), figsize=(16, 5))
for ax, col in zip(axes, key_cols):
    valid = train.loc[train[col] != MISSING_VAL, col]
    ax.boxplot(valid.sample(min(50000, len(valid)), random_state=42))
    ax.set_title(col)
    ax.set_xticks([])
plt.suptitle('주요 수치 변수 분포 (결측치 제외, n=50k 샘플)')
plt.tight_layout()
plt.savefig(OUT_FIG / 'eda_numeric_boxplot.png', dpi=300)
plt.close()
print("  → eda_numeric_boxplot.png 저장")

# ── 7. 도축연월별·시도별 분포 ─────────────────────────────────────────────
print("\n[도축연월별 건수]")
train['abatt_ym'] = train['ABATT_DATE'].dt.to_period('M').astype(str)
monthly = train.groupby('abatt_ym').size()

fig, ax = plt.subplots(figsize=(14, 4))
monthly.plot(kind='bar', ax=ax, color='mediumseagreen', width=0.8)
ax.set_title('도축연월별 건수')
ax.set_xlabel('')
ax.set_ylabel('건수')
# x축 레이블 간격 조정
ticks = range(0, len(monthly), 3)
ax.set_xticks(list(ticks))
ax.set_xticklabels([monthly.index[i] for i in ticks], rotation=45, ha='right')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(OUT_FIG / 'eda_monthly.png', dpi=300)
plt.close()
print("  → eda_monthly.png 저장")

print("\n[시도별 건수]")
sido_counts = train['sido'].value_counts()
print(sido_counts.to_string())

fig, ax = plt.subplots(figsize=(12, 4))
sido_counts.plot(kind='bar', ax=ax, color='mediumpurple')
ax.set_title('시도별 도축 건수')
ax.set_ylabel('건수')
ax.tick_params(axis='x', rotation=45)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(OUT_FIG / 'eda_sido.png', dpi=300)
plt.close()
print("  → eda_sido.png 저장")

# ── 8. EDA 요약 CSV ──────────────────────────────────────────────────────
summary_rows = []

# 데이터 크기
summary_rows.append({'구분': '데이터 크기', '항목': 'train 행수', '값': len(train)})
summary_rows.append({'구분': '데이터 크기', '항목': 'weather 행수', '값': len(weather)})
summary_rows.append({'구분': '데이터 크기', '항목': 'area 행수', '값': len(area)})
summary_rows.append({'구분': '데이터 크기', '항목': 'death 행수', '값': len(death)})

# 클래스 수
summary_rows.append({'구분': 'LAST_GRADE', '항목': '클래스 수', '값': len(grade_counts)})
summary_rows.append({'구분': 'LAST_GRADE', '항목': '최다 클래스', '값': grade_counts.idxmax()})
summary_rows.append({'구분': 'LAST_GRADE', '항목': '최소 클래스', '값': grade_counts.idxmin()})
summary_rows.append({'구분': 'LAST_GRADE', '항목': '최다 클래스 비율(%)', '값': grade_pct.max()})
summary_rows.append({'구분': 'LAST_GRADE', '항목': '최소 클래스 비율(%)', '값': grade_pct.min()})

# 매칭률
for k, v in stn_summary.items():
    summary_rows.append({'구분': 'stn 매칭', '항목': k, '값': v})
for k, v in farm_summary.items():
    summary_rows.append({'구분': 'FARM 매칭', '항목': k, '값': v})

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_TBL / 'contest_eda_summary.csv', index=False, encoding='utf-8-sig')
print("\n→ contest_eda_summary.csv 저장")
print("\nEDA 완료.")
