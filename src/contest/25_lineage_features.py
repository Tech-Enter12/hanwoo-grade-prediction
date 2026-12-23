"""
25. Lineage sire OOF target encoding → features_full_lineage.parquet

변경점 vs features_full.parquet:
  - area groupby 수정 (91896→86703 unique, 중복 제거)
  - sire(부) OOF target encoding 4종 추가
  - CATTLE_NO는 sire 조인에만 사용 후 최종 drop

출력:
  data/processed/features_full_lineage.parquet  (기존 features_full 덮어쓰기 금지)
  data/processed/sire_stats_global.csv           (test 조인용)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

ROOT      = Path(__file__).resolve().parents[2]
DATA      = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
PROCESSED.mkdir(parents=True, exist_ok=True)

MISSING_VAL = -99
SMOOTHING_K = 10

GRADE_ORDER = [
    '1++A','1++B','1++C',
    '1+A', '1+B', '1+C',
    '1A',  '1B',  '1C',
    '2A',  '2B',  '2C',
    '3A',  '3B',  '3C', '등외',
]
grade_map = {g: i for i, g in enumerate(GRADE_ORDER)}

# ── 1. train 로드 ─────────────────────────────────────────────────────────────
print("="*60)
print("Step 1. train 로드")
print("="*60)
train = pd.read_csv(
    DATA / 'hanwoo_train.csv',
    dtype={
        'stn': 'int32', 'WEIGHT': 'float32', 'BACKFAT': 'float32',
        'REA': 'float32', 'WINDEX': 'float32', 'INSFAT': 'float32',
        'YUKSAK': 'float32', 'FATSAK': 'float32', 'TISSUE': 'float32',
        'GROWTH': 'float32', 'COST_AMT': 'float32', 'AGE': 'int32',
    },
    parse_dates=['ABATT_DATE', 'BIRTH_YMD', 'JUDGE_DATE'],
    encoding='utf-8-sig',
)
print(f"  train: {train.shape}")

# ── 2. 결측치(-99) → NaN ─────────────────────────────────────────────────────
num_cols = ['WEIGHT','BACKFAT','REA','WINDEX','INSFAT',
            'YUKSAK','FATSAK','TISSUE','GROWTH','COST_AMT','AGE']
for col in num_cols:
    train.loc[train[col] == MISSING_VAL, col] = np.nan
train['AGE'] = train['AGE'].clip(lower=1, upper=120)

# ── 3. 파생 변수 ─────────────────────────────────────────────────────────────
train['rearing_months'] = (
    (train['ABATT_DATE'] - train['BIRTH_YMD']).dt.days / 30.44
).astype('float32')
train.loc[train['rearing_months'] < 0,   'rearing_months'] = np.nan
train.loc[train['rearing_months'] > 200, 'rearing_months'] = np.nan

train['abatt_year']   = train['ABATT_DATE'].dt.year.astype('int16')
train['abatt_month']  = train['ABATT_DATE'].dt.month.astype('int8')
train['abatt_season'] = train['abatt_month'].map(
    lambda m: 0 if m in [3,4,5] else 1 if m in [6,7,8] else 2 if m in [9,10,11] else 3
).astype('int8')
train['birth_year'] = train['BIRTH_YMD'].dt.year.astype('float32')

sex_map = {'암': 0, '숫': 1, '거세': 2}
train['JUDGE_SEX_ENC'] = train['JUDGE_SEX'].map(sex_map).fillna(-1).astype('int8')

sido_list   = sorted(train['sido'].unique())
sido_map    = {v: i for i, v in enumerate(sido_list)}
sigungu_list = sorted(train['sigungu'].dropna().unique())
sigungu_map  = {v: i for i, v in enumerate(sigungu_list)}
train['sido_enc']    = train['sido'].map(sido_map).fillna(-1).astype('int8')
train['sigungu_enc'] = train['sigungu'].map(sigungu_map).fillna(-1).astype('int16')

# LAST_GRADE_ENC
train['LAST_GRADE_ENC'] = train['LAST_GRADE'].map(grade_map).astype('int8')
print(f"  파생 변수 완료, 클래스 분포: {dict(train.LAST_GRADE_ENC.value_counts().sort_index())}")

# ── 4. 농장 특성 (area groupby 수정) ─────────────────────────────────────────
print("\nStep 2. 농장 특성 조인 (area groupby fix)")
area = pd.read_csv(DATA / 'hanwoo_area.csv', encoding='utf-8-sig',
                   dtype={'C2023':'float32','C2024':'float32','C2025':'float32','AREA':'float32'})
for c in ['C2023','C2024','C2025','AREA']:
    area.loc[area[c] == -99, c] = np.nan
area_agg = area.groupby('FARM_UNIQUE_NO', as_index=False).agg(
    C2023=('C2023','mean'), C2024=('C2024','mean'), C2025=('C2025','mean'), AREA=('AREA','mean')
)
area_agg['farm_size']    = area_agg[['C2023','C2024','C2025']].mean(axis=1).astype('float32')
area_agg['farm_density'] = (area_agg['C2024'] / area_agg['AREA'].replace(0, np.nan)).astype('float32')
area_agg = area_agg[['FARM_UNIQUE_NO','farm_size','farm_density','AREA']]
train = train.merge(area_agg, on='FARM_UNIQUE_NO', how='left')
print(f"  area 매칭: {train.farm_size.notna().sum():,} / {len(train):,}")

death = pd.read_csv(DATA / 'hanwoo_death.csv', encoding='utf-8-sig')
death_cnt = death.groupby('FARM_UNIQUE_NO').size().reset_index(name='death_count')
train = train.merge(death_cnt, on='FARM_UNIQUE_NO', how='left')
train['death_count']     = train['death_count'].fillna(0).astype('int32')
train['farm_death_rate'] = (train['death_count'] / train['farm_size'].replace(0, np.nan)).astype('float32')

# ── 5. 기상 lag 조인 ─────────────────────────────────────────────────────────
print("\nStep 3. 기상 lag 조인")
weather_lag = pd.read_parquet(PROCESSED / 'weather_lag.parquet')
weather_lag = weather_lag.drop(columns=['stn','ABATT_DATE'])
train = train.merge(weather_lag, on='CATTLE_NO', how='left')
print(f"  기상 매칭: {train.thi_mean_30d.notna().sum():,} / {len(train):,}")
print(f"  현재 행 수: {len(train):,}  (area groupby fix 후, 기대 ~2.4M)")

# ── 6. Lineage sire 조인 ─────────────────────────────────────────────────────
print("\nStep 4. Lineage sire 조인")
lineage = pd.read_csv(DATA / 'hanwoo_lineage.csv', encoding='utf-8-sig',
                      usecols=['CATTLE_NO','FATHER_CATTLE_NO'])
train = train.merge(lineage, on='CATTLE_NO', how='left')
has_sire = train['FATHER_CATTLE_NO'].notna().sum()
print(f"  sire 매칭: {has_sire:,} / {len(train):,} ({has_sire/len(train)*100:.1f}%)")

# ── 7. Sire OOF target encoding (fold-aware) ─────────────────────────────────
print("\nStep 5. Sire OOF target encoding (5-fold, k=10)")
y = train['LAST_GRADE_ENC'].values
sire = train['FATHER_CATTLE_NO'].values
global_mean = y.mean()
global_top  = (y == 0).mean()  # 1++A rate

n = len(train)
sire_mean_smooth = np.full(n, global_mean, dtype='float32')
sire_std         = np.zeros(n, dtype='float32')
sire_count       = np.zeros(n, dtype='float32')
sire_top_rate    = np.full(n, global_top, dtype='float32')

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n), y)):
    tr_sire = sire[tr_idx]
    tr_y    = y[tr_idx]
    va_sire = sire[va_idx]

    tr_df = pd.DataFrame({'sire': tr_sire, 'y': tr_y})
    tr_df = tr_df[tr_df['sire'].notna()]

    stats = tr_df.groupby('sire')['y'].agg(['mean','std','count']).reset_index()
    stats.columns = ['sire','mean','std','count']
    stats['smooth_mean'] = (
        (stats['count'] * stats['mean'] + SMOOTHING_K * global_mean) /
        (stats['count'] + SMOOTHING_K)
    ).astype('float32')
    stats['std']   = stats['std'].fillna(0).astype('float32')
    stats['count'] = stats['count'].astype('float32')

    top_df = tr_df.copy()
    top_df['is_top'] = (top_df['y'] == 0).astype('float32')
    top_stats = top_df.groupby('sire').agg(
        top_cnt=('is_top','sum'), total=('is_top','count')
    ).reset_index()
    top_stats['top_rate'] = top_stats['top_cnt'] / top_stats['total']
    top_stats = top_stats[['sire','top_rate']]

    stats = stats.merge(top_stats, on='sire', how='left')
    stats['top_rate'] = stats['top_rate'].fillna(global_top).astype('float32')

    sire_map_mean  = dict(zip(stats['sire'], stats['smooth_mean']))
    sire_map_std   = dict(zip(stats['sire'], stats['std']))
    sire_map_count = dict(zip(stats['sire'], stats['count']))
    sire_map_top   = dict(zip(stats['sire'], stats['top_rate']))

    for i, s in zip(va_idx, va_sire):
        if pd.notna(s) and s in sire_map_mean:
            sire_mean_smooth[i] = sire_map_mean[s]
            sire_std[i]         = sire_map_std[s]
            sire_count[i]       = sire_map_count[s]
            sire_top_rate[i]    = sire_map_top[s]

    print(f"  Fold {fold+1} 완료")

train['sire_grade_mean_smooth'] = sire_mean_smooth
train['sire_grade_std']         = sire_std
train['sire_count']             = sire_count
train['sire_top_grade_rate']    = sire_top_rate

# ── 8. 전체 train 기준 sire stats 저장 (test용) ───────────────────────────────
print("\nStep 6. Global sire stats 저장 (test 조인용)")
tr_df_full = pd.DataFrame({'sire': sire, 'y': y})
tr_df_full = tr_df_full[tr_df_full['sire'].notna()]
g_stats = tr_df_full.groupby('sire')['y'].agg(['mean','std','count']).reset_index()
g_stats.columns = ['FATHER_CATTLE_NO','mean','std','count']
g_stats['smooth_mean'] = (
    (g_stats['count'] * g_stats['mean'] + SMOOTHING_K * global_mean) /
    (g_stats['count'] + SMOOTHING_K)
).astype('float32')
g_stats['std']   = g_stats['std'].fillna(0).astype('float32')

top_df_full = tr_df_full.copy()
top_df_full['is_top'] = (top_df_full['y'] == 0).astype('float32')
top_g = top_df_full.groupby('sire').agg(
    top_cnt=('is_top','sum'), total=('is_top','count')
).reset_index()
top_g['top_rate'] = top_g['top_cnt'] / top_g['total']
top_g = top_g.rename(columns={'sire':'FATHER_CATTLE_NO'})[['FATHER_CATTLE_NO','top_rate']]
g_stats = g_stats.merge(top_g, on='FATHER_CATTLE_NO', how='left')
g_stats['global_mean'] = global_mean
g_stats['global_top']  = global_top

g_stats.to_csv(PROCESSED / 'sire_stats_global.csv', index=False, encoding='utf-8-sig')
print(f"  sire_stats_global.csv 저장 ({len(g_stats)} sires)")

# ── 9. 불필요 컬럼 제거 및 저장 ──────────────────────────────────────────────
drop_cols = [
    'JUDGE_DATE','WGRADE','BIRTH_YMD','ABATT_DATE',
    'JUDGE_SEX','sido','sigungu','eupmyeondong',
    'CATTLE_NO','FARM_UNIQUE_NO','LAST_GRADE','FATHER_CATTLE_NO',
]
train = train.drop(columns=[c for c in drop_cols if c in train.columns])

print(f"\n최종: {train.shape[0]:,}행 × {train.shape[1]}컬럼")
print(f"  sire 피처: {[c for c in train.columns if 'sire' in c]}")

out = PROCESSED / 'features_full_lineage.parquet'
train.to_parquet(out, index=False)
print(f"\n→ {out} 저장 ({out.stat().st_size/1024**2:.1f} MB)")
print("\n[완료]")
