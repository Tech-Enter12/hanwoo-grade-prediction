"""
T2. 기상 특성 공학
- 일별 THI 계산 (stn별)
- 도축일 기준 30/90/180일 lag 기상 집계
  · thi_mean, thi_max, thi_std
  · heat_days (ta_max >= 33)
  · tropical_nights (ta_min >= 25)
  · consecutive_tropical_max (최장 연속 열대야)
  · precip_sum
  · csi (시나리오 B_standard)
  · ws_max
전략: weather → 일별 THI 계산 → stn별 rolling 집계 테이블 생성 → train과 (stn, ABATT_DATE) join
출력: data/processed/weather_lag.parquet
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
PROCESSED.mkdir(parents=True, exist_ok=True)

with open(ROOT / 'config.yaml', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# CSI 시나리오 B (standard)
csi = cfg['csi_scenarios']['B_standard']
ALPHA = csi['alpha']
BETA  = csi['beta']
GAMMA = csi['gamma']

WINDOWS = [30, 90, 180]
HEAT_THRESH = 33.0    # 폭염 기준 최고기온
TROPICAL_THRESH = 25.0  # 열대야 기준 최저기온

# ── 1. 데이터 로드 ────────────────────────────────────────────────────────
print("데이터 로드 중...")
weather = pd.read_csv(
    DATA / 'hanwoo_weather.csv',
    dtype={'stn': 'int32', 'ta_max': 'float32', 'ta_min': 'float32',
           'rn_day': 'float32', 'rhm_avg': 'float32', 'ws_davg': 'float32'},
    parse_dates=['date'],
    encoding='utf-8-sig',
)
train = pd.read_csv(
    DATA / 'hanwoo_train.csv',
    usecols=['CATTLE_NO', 'stn', 'ABATT_DATE'],
    dtype={'stn': 'int32'},
    parse_dates=['ABATT_DATE'],
    encoding='utf-8-sig',
)
print(f"  weather: {weather.shape}, train: {train.shape}")

# ── 2. 일별 THI 계산 ─────────────────────────────────────────────────────
# THI = 0.8*T + (RH/100)*(T - 14.4) + 46.4
# T = (ta_max + ta_min) / 2
print("THI 계산 중...")
weather['T'] = ((weather['ta_max'] + weather['ta_min']) / 2).astype('float32')
weather['RH'] = weather['rhm_avg'].astype('float32')
weather['thi'] = (0.8 * weather['T'] + (weather['RH'] / 100) * (weather['T'] - 14.4) + 46.4).astype('float32')

# 파생 컬럼
weather['heat_day'] = (weather['ta_max'] >= HEAT_THRESH).astype('int8')
weather['tropical_night'] = (weather['ta_min'] >= TROPICAL_THRESH).astype('int8')
weather = weather.sort_values(['stn', 'date']).reset_index(drop=True)

# ── 3. stn별 rolling 집계 함수 ───────────────────────────────────────────
def compute_consecutive_max(series: pd.Series) -> pd.Series:
    """각 날짜 기준 직전 N일 내 최장 연속 열대야 수 (rolling 방식으로 근사)"""
    # 단순 누적 스트릭 계산 (rolling window 내에서 활용)
    streak = np.zeros(len(series), dtype='int32')
    arr = series.values
    for i in range(len(arr)):
        if arr[i] == 1:
            streak[i] = streak[i - 1] + 1 if i > 0 else 1
        else:
            streak[i] = 0
    return pd.Series(streak, index=series.index)

def rolling_agg_per_stn(df_stn: pd.DataFrame, window: int) -> pd.DataFrame:
    """단일 stn에 대해 window일 rolling 집계"""
    df = df_stn.set_index('date').sort_index()
    roll = df.rolling(f'{window}D', min_periods=1)

    agg = pd.DataFrame(index=df.index)
    agg[f'thi_mean_{window}d'] = roll['thi'].mean().astype('float32')
    agg[f'thi_max_{window}d']  = roll['thi'].max().astype('float32')
    agg[f'thi_std_{window}d']  = roll['thi'].std().astype('float32')
    agg[f'heat_days_{window}d']       = roll['heat_day'].sum().astype('int16')
    agg[f'tropical_nights_{window}d'] = roll['tropical_night'].sum().astype('int16')
    agg[f'precip_sum_{window}d']      = roll['rn_day'].sum().astype('float32')
    agg[f'ws_max_{window}d']          = roll['ws_davg'].max().astype('float32')

    # 최장 연속 열대야 (rolling 내 max streak 근사)
    streak = compute_consecutive_max(df['tropical_night'])
    streak_roll = streak.rolling(window, min_periods=1).max()
    agg[f'consecutive_tropical_max_{window}d'] = streak_roll.values.astype('int16')

    # CSI (시나리오 B)
    # precip_norm: precip_sum / window (일평균 강수 비율)
    precip_mean = roll['rn_day'].mean().fillna(0).astype('float32')
    precip_norm = (precip_mean * window).astype('float32')  # window 내 총 강수
    # CSI = α*thi_mean*(heat_days/window) + β*streak + γ*(window - precip_norm).clip(0)
    agg[f'csi_{window}d'] = (
        ALPHA * agg[f'thi_mean_{window}d'] * (agg[f'heat_days_{window}d'] / window)
        + BETA * agg[f'consecutive_tropical_max_{window}d']
        + GAMMA * (window - precip_norm).clip(lower=0)
    ).astype('float32')

    return agg.reset_index()

# ── 4. stn별 rolling 집계 (전체) ─────────────────────────────────────────
print("stn별 rolling 집계 중 (30/90/180일)...")
stns = weather['stn'].unique()
n_stns = len(stns)
all_agg_list = []

for i, stn in enumerate(stns):
    if i % 50 == 0:
        print(f"  {i}/{n_stns} stn 처리 중...")
    df_stn = weather[weather['stn'] == stn][['date', 'thi', 'heat_day', 'tropical_night',
                                              'rn_day', 'ws_davg']].reset_index(drop=True).copy()
    # 각 window 집계를 가로로 합치기 (agg_w 기준으로 merge)
    base = rolling_agg_per_stn(df_stn, WINDOWS[0])  # date 컬럼 포함
    for w in WINDOWS[1:]:
        agg_w = rolling_agg_per_stn(df_stn, w).drop(columns='date')
        base = pd.concat([base, agg_w], axis=1)
    base.insert(0, 'stn', stn)
    all_agg_list.append(base)

print("  집계 완료, 합치는 중...")
weather_agg = pd.concat(all_agg_list, ignore_index=True)
weather_agg['stn'] = weather_agg['stn'].astype('int32')
print(f"  weather_agg shape: {weather_agg.shape}")

# ── 5. train과 join ───────────────────────────────────────────────────────
print("train과 join 중...")
train_merged = train.merge(
    weather_agg,
    left_on=['stn', 'ABATT_DATE'],
    right_on=['stn', 'date'],
    how='left',
).drop(columns='date')

# 매칭률 확인
n_matched = train_merged.filter(like='thi_mean').notna().any(axis=1).sum()
print(f"  기상 lag 매칭 행: {n_matched:,} / {len(train_merged):,} ({n_matched/len(train_merged)*100:.2f}%)")

# ── 6. 저장 ──────────────────────────────────────────────────────────────
out_path = PROCESSED / 'weather_lag.parquet'
train_merged.to_parquet(out_path, index=False)
print(f"  → {out_path} 저장 완료 ({out_path.stat().st_size / 1024**2:.1f} MB)")

print("\n컬럼 목록:")
print([c for c in train_merged.columns])
print("\n기상 특성 공학 완료.")
