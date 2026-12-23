"""
34. test 예측 → 제출 CSV (GroupKFold 3대 족보 모델, OOF 0.1506)

test 전처리 후 32번과 같은 족보 인코딩을 적용.
조상 통계는 전체 train으로 산출(글로벌)해 test에 매핑 → 5-fold 평균 → argmax(16클래스).

모델: models/lgbm_16class_gkf_pedigree_tuned_fold{1-5}.pkl (53 features)
입력: test_hanwoo.csv (루트), data/hanwoo/*, data/processed/weather_lag_test.parquet
출력: submission/gkf_pedigree.csv (UTF-8 BOM)
실행: python src/contest/34_predict_pedigree.py
"""
import pickle, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
MODELS = ROOT / 'models'
SUBMIT = ROOT / 'submission'; SUBMIT.mkdir(exist_ok=True)

TEST_CSV = ROOT / 'test_hanwoo.csv'
OUT_CSV = SUBMIT / 'gkf_pedigree.csv'

SLAUGHTER_COLS = ['BACKFAT','REA','WINDEX','INSFAT','YUKSAK','FATSAK',
                  'TISSUE','WEIGHT','GROWTH','COST_AMT','stn']
PRECOMP_SIRE = ['sire_grade_mean_smooth','sire_grade_std','sire_count','sire_top_grade_rate']
TARGET = 'LAST_GRADE_ENC'
GRADE_ORDER = ['1++A','1++B','1++C','1+A','1+B','1+C','1A','1B','1C',
               '2A','2B','2C','3A','3B','3C','등외']
NUM_CLASS = 16
MISSING_VAL = -99
EXTRA_ANCESTORS = [('KPN_NO','kpn',10), ('F_GFATHER_CATTLE_NO','fgs',20),
                   ('M_GFATHER_CATTLE_NO','mgs',10), ('F_GMOTHER_ANIMAL_NO','fgd',10)]


# ── 인코딩 함수 (32번과 동일, key_tr=전체train / key_all=test) ──────────────────
def sire_full(key_tr, y_tr, key_all, k, gmean, gtop):
    d = pd.DataFrame({'k': key_tr, 'y': y_tr}); d = d[d['k'].notna()]
    g = d.groupby('k')['y'].agg(['mean','std','count'])
    g['sm'] = (g['count']*g['mean'] + k*gmean)/(g['count']+k); g['std'] = g['std'].fillna(0.0)
    d['t'] = (d['y']==0).astype('float32'); topm = d.groupby('k')['t'].mean()
    ka = pd.Series(key_all); notna = ka.notna()
    return (ka.map(g['sm']).where(notna).fillna(gmean).to_numpy('float32'),
            ka.map(g['std']).fillna(0.0).to_numpy('float32'),
            ka.map(g['count']).fillna(0.0).to_numpy('float32'),
            ka.map(topm).where(notna).fillna(gtop).to_numpy('float32'))


def mean_top(key_tr, y_tr, key_all, k, gmean, gtop):
    d = pd.DataFrame({'k': key_tr, 'y': y_tr}); d = d[d['k'].notna()]
    g = d.groupby('k')['y'].agg(['mean','count'])
    g['sm'] = (g['count']*g['mean'] + k*gmean)/(g['count']+k)
    d['t'] = (d['y']==0).astype('float32'); topm = d.groupby('k')['t'].mean()
    ka = pd.Series(key_all); notna = ka.notna()
    return (ka.map(g['sm']).where(notna).fillna(gmean).to_numpy('float32'),
            ka.map(topm).where(notna).fillna(gtop).to_numpy('float32'))


# ── 1. test base 피처 ────────────────────────────────
print("="*60); print(f"Step 1. test 로드: {TEST_CSV}"); print("="*60)
test = pd.read_csv(TEST_CSV, encoding='utf-8-sig',
                   dtype={'stn':'int32','WEIGHT':'float32','AGE':'int32','BIRTH_YMD':'str'},
                   parse_dates=['ABATT_DATE','JUDGE_DATE'])
test['BIRTH_YMD'] = pd.to_datetime(test['BIRTH_YMD'].astype(str), format='%Y%m%d', errors='coerce')
print(f"  shape: {test.shape}")
original_test = test.copy()
if 'LAST_GRADE' in test.columns:
    test = test.drop(columns=['LAST_GRADE'])

print("Step 2. 전처리")
for col in ['WEIGHT','AGE']:
    if col in test.columns:
        test.loc[test[col]==MISSING_VAL, col] = np.nan
if 'AGE' in test.columns:
    test['AGE'] = test['AGE'].clip(lower=1, upper=120)
test['rearing_months'] = ((test['ABATT_DATE']-test['BIRTH_YMD']).dt.days/30.44).astype('float32')
test.loc[test['rearing_months']<0,'rearing_months'] = np.nan
test.loc[test['rearing_months']>200,'rearing_months'] = np.nan
test['abatt_year']  = test['ABATT_DATE'].dt.year.astype('int16')
test['abatt_month'] = test['ABATT_DATE'].dt.month.astype('int8')
test['abatt_season'] = test['abatt_month'].map(
    lambda m: 0 if m in [3,4,5] else 1 if m in [6,7,8] else 2 if m in [9,10,11] else 3).astype('int8')
test['birth_year'] = test['BIRTH_YMD'].dt.year.astype('float32')
test['JUDGE_SEX_ENC'] = test['JUDGE_SEX'].map({'암':0,'숫':1,'거세':2}).fillna(-1).astype('int8')

train_loc = pd.read_csv(DATA/'hanwoo_train.csv', usecols=['sido','sigungu'], encoding='utf-8-sig')
sido_map = {v:i for i,v in enumerate(sorted(train_loc['sido'].unique()))}
sigungu_map = {v:i for i,v in enumerate(sorted(train_loc['sigungu'].dropna().unique()))}
test['sido_enc'] = test['sido'].map(sido_map).fillna(-1).astype('int8')
test['sigungu_enc'] = test['sigungu'].map(sigungu_map).fillna(-1).astype('int16')

area = pd.read_csv(DATA/'hanwoo_area.csv', encoding='utf-8-sig',
                   dtype={'C2023':'float32','C2024':'float32','C2025':'float32','AREA':'float32'})
for c in ['C2023','C2024','C2025','AREA']:
    area.loc[area[c]==-99, c] = np.nan
area = area.groupby('FARM_UNIQUE_NO', as_index=False)[['C2023','C2024','C2025','AREA']].mean()
area['farm_size'] = area[['C2023','C2024','C2025']].mean(axis=1).astype('float32')
area['farm_density'] = (area['C2024']/area['AREA'].replace(0,np.nan)).astype('float32')
area = area[['FARM_UNIQUE_NO','farm_size','farm_density','AREA']]
test = test.merge(area, on='FARM_UNIQUE_NO', how='left')

death = pd.read_csv(DATA/'hanwoo_death.csv', encoding='utf-8-sig')
death_cnt = death.groupby('FARM_UNIQUE_NO').size().reset_index(name='death_count')
test = test.merge(death_cnt, on='FARM_UNIQUE_NO', how='left')
test['death_count'] = test['death_count'].fillna(0).astype('int32')
test['farm_death_rate'] = (test['death_count']/test['farm_size'].replace(0,np.nan)).astype('float32')
print(f"  농장 매칭 farm_size: {test['farm_size'].notna().sum():,}")

print("Step 3. 기상 lag 조인")
lag_path = PROCESSED/'weather_lag_test.parquet'
if not lag_path.exists():
    lag_path = PROCESSED/'weather_lag.parquet'; print("  weather_lag_test 없음 → weather_lag")
weather_lag = pd.read_parquet(lag_path)
weather_lag['ABATT_DATE'] = pd.to_datetime(weather_lag['ABATT_DATE'])
lag_cols = [c for c in weather_lag.columns if c not in ('CATTLE_NO','stn','ABATT_DATE')]
wlook = weather_lag[['stn','ABATT_DATE']+lag_cols].drop_duplicates(['stn','ABATT_DATE'])
test = test.merge(wlook, on=['stn','ABATT_DATE'], how='left')
print(f"  기상 매칭: {test['thi_mean_30d'].notna().sum():,}/{len(test):,}")

# ── 2. 글로벌 족보 인코딩 (전체 train 통계 → test 매핑) ──────────────────────
print("Step 4. 족보 인코딩 (글로벌 train 통계)")
df_tr = pd.read_parquet(PROCESSED/'features_full_lineage.parquet', columns=[TARGET])
y_train = df_tr[TARGET].astype('int32').to_numpy()
gmean = float(y_train.mean()); gtop = float((y_train==0).mean())

keycols = ['CATTLE_NO','FATHER_CATTLE_NO'] + [c for c,_,_ in EXTRA_ANCESTORS]
lin = pd.read_csv(DATA/'hanwoo_lineage.csv', usecols=keycols, encoding='utf-8-sig')
cattle_tr = pd.read_csv(DATA/'hanwoo_train.csv', usecols=['CATTLE_NO'], encoding='utf-8-sig')
aux_tr = cattle_tr.merge(lin, on='CATTLE_NO', how='left')
assert len(aux_tr)==len(y_train), f"train rows {len(aux_tr)} != y {len(y_train)}"
father_tr = aux_tr['FATHER_CATTLE_NO'].to_numpy()

# test 조상 키
test = test.merge(lin, on='CATTLE_NO', how='left')

enc = {}
sm,std,cnt,top = sire_full(father_tr, y_train, test['FATHER_CATTLE_NO'].to_numpy(), 10, gmean, gtop)
enc['sire_sm'],enc['sire_std'],enc['sire_cnt'],enc['sire_top'] = sm,std,cnt,top
for col, short, k in EXTRA_ANCESTORS:
    a_sm,a_top = mean_top(aux_tr[col].to_numpy(), y_train, test[col].to_numpy(), k, gmean, gtop)
    enc[f'{short}_sm'],enc[f'{short}_top'] = a_sm,a_top
for c,v in enc.items():
    test[c] = v
print(f"  sire 매칭: {(enc['sire_cnt']>0).sum():,}/{len(test):,}")

# ── 3. 모델 feature 순서로 정렬 후 5-fold 예측 ───────────────────────────────
print("Step 5. 5-fold 예측")
m0 = pickle.load(open(MODELS/'lgbm_16class_gkf_pedigree_tuned_fold1.pkl','rb'))
FEATS = m0.feature_name()
for c in FEATS:
    if c not in test.columns:
        test[c] = np.nan
X = test[FEATS].astype('float32')
print(f"  피처 {len(FEATS)}, 결측 {X.isna().mean().mean()*100:.1f}%")

probs = np.zeros((len(test), NUM_CLASS), dtype='float32')
for fold in range(1,6):
    m = pickle.load(open(MODELS/f'lgbm_16class_gkf_pedigree_tuned_fold{fold}.pkl','rb'))
    probs += m.predict(X.values)/5
    print(f"  Fold {fold} 완료")
np.save(PROCESSED/'test_probs_pedigree.npy', probs)
print("  test 확률 저장: data/processed/test_probs_pedigree.npy")


def write_sub(prob_mat, out_path, tag):
    labels = [GRADE_ORDER[i] for i in prob_mat.argmax(1)]
    print(f"\n[{tag}] 예측 분포:")
    v,c = np.unique(labels, return_counts=True)
    for vv,cc in zip(v,c):
        print(f"  {vv:6s}: {cc:,} ({cc/len(labels)*100:.1f}%)")
    out = original_test.copy(); out['LAST_GRADE'] = labels
    assert len(out)==len(labels)
    out.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"→ {out_path} 저장 ({len(out):,}행, UTF-8 BOM)")


# raw argmax
write_sub(probs, OUT_CSV, 'raw')

# threshold 가중치 적용본 (35번 산출, GroupKFold 전이검증 +0.0076)
wpath = ROOT/'output'/'tables'/'threshold_gkf_weights.csv'
if wpath.exists():
    w = pd.read_csv(wpath, encoding='utf-8-sig')['weight'].to_numpy('float32')
    assert len(w)==NUM_CLASS
    write_sub(probs*w, SUBMIT/'gkf_pedigree_threshold.csv', 'threshold')
print("[완료]")
