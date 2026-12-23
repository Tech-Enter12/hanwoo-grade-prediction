"""
테스트 데이터 기상 lag 보완
- test_hanwoo.csv의 (stn, ABATT_DATE) 중 weather_lag에 없는 조합을 재계산
- 출력: data/processed/weather_lag_test.parquet (test 전용 lookup)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA_HANWOO = ROOT / 'data' / 'hanwoo'
PROCESSED   = ROOT / 'data' / 'processed'

with open(ROOT / 'config.yaml', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

csi = cfg['csi_scenarios']['B_standard']
ALPHA, BETA, GAMMA = csi['alpha'], csi['beta'], csi['gamma']
WINDOWS = [30, 90, 180]
HEAT_THRESH     = 33.0
TROPICAL_THRESH = 25.0

# ── 1. 테스트 데이터의 (stn, ABATT_DATE) 확인 ────────────────────────────────
print("테스트 데이터 로드 중...")
test = pd.read_csv(
    ROOT / 'test_hanwoo.csv',
    usecols=['stn', 'ABATT_DATE'],
    dtype={'stn': 'int32'},
    parse_dates=['ABATT_DATE'],
    encoding='utf-8-sig',
)
test_pairs = test.drop_duplicates()
print(f"  테스트 고유 (stn, ABATT_DATE): {len(test_pairs):,}개")

# ── 2. 기존 weather_lag에서 이미 있는 조합 확인 ──────────────────────────────
print("기존 weather_lag 확인 중...")
existing = pd.read_parquet(
    PROCESSED / 'weather_lag.parquet',
    columns=['stn', 'ABATT_DATE'],
)
existing['ABATT_DATE'] = pd.to_datetime(existing['ABATT_DATE'])
existing_pairs = existing.drop_duplicates()

missing = test_pairs.merge(existing_pairs, on=['stn','ABATT_DATE'], how='left', indicator=True)
missing = missing[missing['_merge'] == 'left_only'][['stn','ABATT_DATE']]
print(f"  기존에 없는 조합: {len(missing):,}개 (계산 필요)")

if len(missing) == 0:
    print("  모두 커버됨. 종료.")
    import sys; sys.exit(0)

# ── 3. 기상 데이터 로드 ──────────────────────────────────────────────────────
print("기상 데이터 로드 중...")
weather = pd.read_csv(
    DATA_HANWOO / 'hanwoo_weather.csv',
    dtype={'stn':'int32','ta_max':'float32','ta_min':'float32',
           'rn_day':'float32','rhm_avg':'float32','ws_davg':'float32'},
    parse_dates=['date'],
    encoding='utf-8-sig',
)
weather['T']   = ((weather['ta_max'] + weather['ta_min']) / 2).astype('float32')
weather['thi'] = (0.8*weather['T'] + (weather['rhm_avg']/100)*(weather['T']-14.4) + 46.4).astype('float32')
weather['heat_day']      = (weather['ta_max'] >= HEAT_THRESH).astype('int8')
weather['tropical_night'] = (weather['ta_min'] >= TROPICAL_THRESH).astype('int8')
weather = weather.sort_values(['stn','date']).reset_index(drop=True)
print(f"  기상 데이터: {weather.shape}")

# ── 4. rolling 집계 함수 (12_weather_features.py 동일) ───────────────────────
def compute_consecutive_max(series):
    streak = np.zeros(len(series), dtype='int32')
    arr = series.values
    for i in range(len(arr)):
        if arr[i] == 1:
            streak[i] = streak[i-1] + 1 if i > 0 else 1
        else:
            streak[i] = 0
    return pd.Series(streak, index=series.index)

def rolling_agg_per_stn(df_stn, window):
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
    streak = compute_consecutive_max(df['tropical_night'])
    agg[f'consecutive_tropical_max_{window}d'] = streak.rolling(window, min_periods=1).max().values.astype('int16')
    precip_mean = roll['rn_day'].mean().fillna(0).astype('float32')
    precip_norm = (precip_mean * window).astype('float32')
    agg[f'csi_{window}d'] = (
        ALPHA * agg[f'thi_mean_{window}d'] * (agg[f'heat_days_{window}d'] / window)
        + BETA  * agg[f'consecutive_tropical_max_{window}d']
        + GAMMA * (window - precip_norm).clip(lower=0)
    ).astype('float32')
    return agg.reset_index()

# ── 5. 누락 stn에 대해 rolling 계산 ─────────────────────────────────────────
missing_stns = missing['stn'].unique()
print(f"\n누락 stn {len(missing_stns)}개 rolling 계산 중...")

result_list = []
for i, stn in enumerate(missing_stns):
    if i % 20 == 0:
        print(f"  {i}/{len(missing_stns)}...")
    df_stn = weather[weather['stn'] == stn][
        ['date','thi','heat_day','tropical_night','rn_day','ws_davg']
    ].reset_index(drop=True).copy()

    if len(df_stn) == 0:
        continue

    # 해당 stn의 누락 날짜만 필터
    target_dates = set(missing[missing['stn'] == stn]['ABATT_DATE'].dt.normalize())

    base = rolling_agg_per_stn(df_stn, WINDOWS[0])
    for w in WINDOWS[1:]:
        agg_w = rolling_agg_per_stn(df_stn, w).drop(columns='date')
        base = pd.concat([base, agg_w], axis=1)
    base.insert(0, 'stn', stn)

    # 필요한 날짜만 추출
    base = base[base['date'].isin(target_dates)]
    result_list.append(base)

if not result_list:
    print("  계산된 결과 없음 (해당 stn 기상 데이터 없음)")
    import sys; sys.exit(0)

new_agg = pd.concat(result_list, ignore_index=True)
new_agg = new_agg.rename(columns={'date': 'ABATT_DATE'})
new_agg['stn'] = new_agg['stn'].astype('int32')
print(f"  새로 계산된 (stn, ABATT_DATE): {len(new_agg):,}개")

# ── 6. 기존 lookup + 새 lookup 합치기 ────────────────────────────────────────
existing_full = pd.read_parquet(PROCESSED / 'weather_lag.parquet')
existing_full['ABATT_DATE'] = pd.to_datetime(existing_full['ABATT_DATE'])
lag_cols = [c for c in existing_full.columns if c not in ('CATTLE_NO','stn','ABATT_DATE')]
existing_lookup = existing_full[['stn','ABATT_DATE'] + lag_cols].drop_duplicates(['stn','ABATT_DATE'])

combined = pd.concat([existing_lookup, new_agg], ignore_index=True)
combined = combined.drop_duplicates(['stn','ABATT_DATE'])

out_path = PROCESSED / 'weather_lag_test.parquet'
combined.to_parquet(out_path, index=False)
print(f"\n→ {out_path} 저장 완료 ({len(combined):,}행)")

# 커버리지 확인
test2 = test.merge(combined[['stn','ABATT_DATE']], on=['stn','ABATT_DATE'], how='left', indicator=True)
covered = (test2['_merge'] == 'both').sum()
print(f"  테스트 커버리지: {covered:,} / {len(test):,} ({covered/len(test)*100:.1f}%)")
print("\n[완료]")
