"""
26. Lineage 피처 포함 16클래스 LGBM 학습

입력:  data/processed/features_full_lineage.parquet
출력:  models/lgbm_16class_lineage_fold{1-5}.pkl
       data/processed/oof_probs_16class_lineage.npy
       output/tables/metrics_16class_lineage.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb

ROOT      = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL   = ROOT / 'output' / 'tables'
MODELS    = ROOT / 'models'
MODELS.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)

SLAUGHTER_COLS = [
    'BACKFAT','REA','WINDEX','INSFAT','YUKSAK',
    'FATSAK','TISSUE','WEIGHT','GROWTH','COST_AMT','stn',
]
TARGET = 'LAST_GRADE_ENC'
GRADE_ORDER = [
    '1++A','1++B','1++C',
    '1+A', '1+B', '1+C',
    '1A',  '1B',  '1C',
    '2A',  '2B',  '2C',
    '3A',  '3B',  '3C', '등외',
]
NUM_CLASS = 16

# ── 1. 데이터 로드 ────────────────────────────────────────────────────────────
print("features_full_lineage 로드 중...")
df = pd.read_parquet(PROCESSED / 'features_full_lineage.parquet')
print(f"  shape: {df.shape}")

FEATURE_COLS = [c for c in df.columns if c != TARGET and c not in SLAUGHTER_COLS]
X = df[FEATURE_COLS].astype('float32')
y = df[TARGET].astype('int32')

print(f"  사용 피처 수: {len(FEATURE_COLS)}")
print(f"  sire 피처: {[c for c in FEATURE_COLS if 'sire' in c]}")
print("  16클래스 분포:")
dist = y.value_counts().sort_index()
for enc, cnt in dist.items():
    print(f"    {GRADE_ORDER[enc]:6s}({enc:2d}): {cnt:,}")

# ── 2. LightGBM 파라미터 ──────────────────────────────────────────────────────
lgbm_params = {
    'objective':         'multiclass',
    'num_class':         NUM_CLASS,
    'metric':            'multi_logloss',
    'learning_rate':     0.05,
    'num_leaves':        127,
    'max_depth':         -1,
    'min_child_samples': 50,
    'feature_fraction':  0.8,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         0.1,
    'n_jobs':            -1,
    'seed':              42,
    'verbosity':         -1,
}
N_ROUNDS   = 3000
EARLY_STOP = 100

# ── 3. 5-fold CV ──────────────────────────────────────────────────────────────
print("\n5-fold CV 시작 (16클래스 + lineage)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_probs    = np.zeros((len(df), NUM_CLASS), dtype='float32')
fold_metrics = []

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    print(f"\n--- Fold {fold+1}/5 ---")
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

    sw_tr = compute_sample_weight('balanced', y_tr)

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=sw_tr, free_raw_data=False)
    dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain, free_raw_data=False)

    model = lgb.train(
        lgbm_params,
        dtrain,
        num_boost_round=N_ROUNDS,
        valid_sets=[dvalid],
        callbacks=[
            lgb.early_stopping(EARLY_STOP, verbose=False),
            lgb.log_evaluation(100),
        ],
    )

    oof_probs[va_idx] = model.predict(X_va, num_iteration=model.best_iteration)

    fold_preds = oof_probs[va_idx].argmax(axis=1)
    fold_f1    = f1_score(y_va, fold_preds, average='macro', zero_division=0)
    fold_metrics.append({
        'fold': fold + 1,
        'best_iteration': model.best_iteration,
        'macro_f1': round(fold_f1, 4),
    })
    print(f"  Fold {fold+1} Macro-F1: {fold_f1:.4f}  (iter={model.best_iteration})")

    with open(MODELS / f'lgbm_16class_lineage_fold{fold+1}.pkl', 'wb') as f:
        pickle.dump(model, f)
    print(f"  모델 저장: models/lgbm_16class_lineage_fold{fold+1}.pkl")

# ── 4. OOF 전체 지표 ──────────────────────────────────────────────────────────
oof_cls      = oof_probs.argmax(axis=1)
oof_macro_f1 = f1_score(y, oof_cls, average='macro', zero_division=0)

print("\n" + "="*60)
print(f"OOF Macro-F1 (16클래스 + lineage): {oof_macro_f1:.4f}")
print("="*60)
metrics_df = pd.DataFrame(fold_metrics)
print(metrics_df.to_string(index=False))

print("\n클래스별 OOF 성능:")
print(classification_report(y, oof_cls, target_names=GRADE_ORDER, zero_division=0))

# ── 5. 저장 ──────────────────────────────────────────────────────────────────
np.save(PROCESSED / 'oof_probs_16class_lineage.npy', oof_probs)
metrics_df['oof_macro_f1'] = oof_macro_f1
metrics_df.to_csv(OUT_TBL / 'metrics_16class_lineage.csv', index=False, encoding='utf-8-sig')
print(f"\nOOF 확률: data/processed/oof_probs_16class_lineage.npy")
print(f"지표:     output/tables/metrics_16class_lineage.csv")
print("\n[완료]")
