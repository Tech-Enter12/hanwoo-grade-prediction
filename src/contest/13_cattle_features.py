"""
T3. 개체·농장·계절 특성 생성
- train 결측치(-99) → NaN 변환
- 사육개월수 파생 (ABATT_DATE - BIRTH_YMD)
- 도축 계절·연월 파생
- JUDGE_SEX one-hot
- 시도 label encoding (target enc은 T4에서)
- 농장 특성 조인 (area, death)
- weather_lag 조인
출력: data/processed/features_full.parquet, train_features.parquet
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'

MISSING_VAL = -99

# ── 1. train 로드 ─────────────────────────────────────────────────────────
print("train 로드 중...")
train = pd.read_csv(
    DATA / 'hanwoo_train.csv',
    dtype={
        'stn': 'int32',
        'WEIGHT': 'float32', 'BACKFAT': 'float32', 'REA': 'float32',
        'WINDEX': 'float32', 'INSFAT': 'float32', 'YUKSAK': 'float32',
        'FATSAK': 'float32', 'TISSUE': 'float32', 'GROWTH': 'float32',
        'COST_AMT': 'float32', 'AGE': 'int32',
    },
    parse_dates=['ABATT_DATE', 'BIRTH_YMD', 'JUDGE_DATE'],
    encoding='utf-8-sig',
)
print(f"  train: {train.shape}")

# ── 2. 결측치(-99) → NaN ─────────────────────────────────────────────────
num_cols = ['WEIGHT', 'BACKFAT', 'REA', 'WINDEX', 'INSFAT',
            'YUKSAK', 'FATSAK', 'TISSUE', 'GROWTH', 'COST_AMT', 'AGE']
for col in num_cols:
    train.loc[train[col] == MISSING_VAL, col] = np.nan

# AGE 이상치 클리핑 (1개월~100개월 범위 밖은 신뢰 불가)
train['AGE'] = train['AGE'].clip(lower=1, upper=120)

print(f"  결측치 처리 완료")

# ── 3. 파생 변수 ─────────────────────────────────────────────────────────
print("파생 변수 생성 중...")

# 사육개월수
train['rearing_months'] = (
    (train['ABATT_DATE'] - train['BIRTH_YMD']).dt.days / 30.44
).astype('float32')
# 비정상값 처리 (음수 또는 과도하게 큰 값)
train.loc[train['rearing_months'] < 0, 'rearing_months'] = np.nan
train.loc[train['rearing_months'] > 200, 'rearing_months'] = np.nan

# 도축 연도·월·계절
train['abatt_year']  = train['ABATT_DATE'].dt.year.astype('int16')
train['abatt_month'] = train['ABATT_DATE'].dt.month.astype('int8')

def month_to_season(m):
    if m in [3, 4, 5]:   return 0  # 봄
    if m in [6, 7, 8]:   return 1  # 여름
    if m in [9, 10, 11]: return 2  # 가을
    return 3                        # 겨울

train['abatt_season'] = train['abatt_month'].map(month_to_season).astype('int8')

# 출생 연도
train['birth_year'] = train['BIRTH_YMD'].dt.year.astype('float32')

print(f"  파생 변수 완료: rearing_months, abatt_year, abatt_month, abatt_season, birth_year")

# ── 4. JUDGE_SEX 인코딩 ──────────────────────────────────────────────────
sex_map = {'암': 0, '숫': 1, '거세': 2}
train['JUDGE_SEX_ENC'] = train['JUDGE_SEX'].map(sex_map).fillna(-1).astype('int8')

# ── 5. 시도 label encoding ────────────────────────────────────────────────
sido_list = sorted(train['sido'].unique())
sido_map = {v: i for i, v in enumerate(sido_list)}
train['sido_enc'] = train['sido'].map(sido_map).astype('int8')

sigungu_list = sorted(train['sigungu'].dropna().unique())
sigungu_map = {v: i for i, v in enumerate(sigungu_list)}
train['sigungu_enc'] = train['sigungu'].map(sigungu_map).astype('int16')

print(f"  sido: {len(sido_list)}개, sigungu: {len(sigungu_list)}개 label encoding 완료")

# ── 6. 농장 특성 조인 (area) ──────────────────────────────────────────────
print("area 조인 중...")
area = pd.read_csv(DATA / 'hanwoo_area.csv', encoding='utf-8-sig',
                   dtype={'C2023': 'float32', 'C2024': 'float32', 'C2025': 'float32', 'AREA': 'float32'})

# 3년 평균 농장 규모
area['farm_size'] = area[['C2023', 'C2024', 'C2025']].mean(axis=1).astype('float32')
# 밀도: 사육두수 / 면적
area['farm_density'] = (area['C2024'] / area['AREA'].replace(0, np.nan)).astype('float32')
area = area[['FARM_UNIQUE_NO', 'farm_size', 'farm_density', 'AREA']]

train = train.merge(area, on='FARM_UNIQUE_NO', how='left')
area_match = train['farm_size'].notna().sum()
print(f"  area 매칭: {area_match:,} / {len(train):,} ({area_match/len(train)*100:.2f}%)")

# ── 7. 농장 폐사율 조인 (death) ───────────────────────────────────────────
print("death 조인 중...")
death = pd.read_csv(DATA / 'hanwoo_death.csv', encoding='utf-8-sig')

# 농장별 폐사 건수 집계
death_cnt = death.groupby('FARM_UNIQUE_NO').size().reset_index(name='death_count')
death_cnt['death_count'] = death_cnt['death_count'].astype('int32')

train = train.merge(death_cnt, on='FARM_UNIQUE_NO', how='left')
train['death_count'] = train['death_count'].fillna(0).astype('int32')

# 폐사율: death_count / farm_size
train['farm_death_rate'] = (train['death_count'] / train['farm_size'].replace(0, np.nan)).astype('float32')

death_match = (train['death_count'] > 0).sum()
print(f"  death 매칭 (폐사 있는 농장): {death_match:,} ({death_match/len(train)*100:.2f}%)")

# ── 8. 기상 lag 조인 ──────────────────────────────────────────────────────
print("weather_lag 조인 중...")
weather_lag = pd.read_parquet(PROCESSED / 'weather_lag.parquet')
# CATTLE_NO 기준 join (stn + ABATT_DATE로 이미 매칭됨)
weather_lag = weather_lag.drop(columns=['stn', 'ABATT_DATE'])

train = train.merge(weather_lag, on='CATTLE_NO', how='left')
weather_matched = train['thi_mean_30d'].notna().sum()
print(f"  weather_lag 매칭: {weather_matched:,} / {len(train):,} ({weather_matched/len(train)*100:.2f}%)")

# ── 9. LAST_GRADE 숫자 인코딩 ──────────────────────────────────────────────
grade_order = [
    '1++A', '1++B', '1++C',
    '1+A',  '1+B',  '1+C',
    '1A',   '1B',   '1C',
    '2A',   '2B',   '2C',
    '3A',   '3B',   '3C', '등외',
]
grade_map = {g: i for i, g in enumerate(grade_order)}
existing_grades = [g for g in grade_order if g in train['LAST_GRADE'].unique()]
# 없는 클래스는 그냥 -1
train['LAST_GRADE_ENC'] = train['LAST_GRADE'].map(grade_map).astype('int8')
print(f"  LAST_GRADE 클래스: {sorted(train['LAST_GRADE_ENC'].unique())}")

# ── 10. 불필요 컬럼 제거 및 저장 ─────────────────────────────────────────
drop_cols = ['JUDGE_DATE', 'WGRADE', 'BIRTH_YMD', 'ABATT_DATE',
             'JUDGE_SEX', 'sido', 'sigungu', 'eupmyeondong',
             'CATTLE_NO', 'FARM_UNIQUE_NO', 'LAST_GRADE']
train = train.drop(columns=[c for c in drop_cols if c in train.columns])

print(f"\n최종 feature 수: {train.shape[1]}")
print(f"컬럼: {list(train.columns)}")

# features_full: 전체 저장
out_full = PROCESSED / 'features_full.parquet'
train.to_parquet(out_full, index=False)
print(f"\n→ {out_full} 저장 ({out_full.stat().st_size/1024**2:.1f} MB)")

# train_features: 모델 학습용 (결측치 및 통계 요약)
print(f"\n[특성별 결측 비율 상위 10개]")
miss_pct = (train.isna().sum() / len(train) * 100).sort_values(ascending=False)
print(miss_pct.head(10).round(2).to_string())

print("\n개체·농장 특성 공학 완료.")
