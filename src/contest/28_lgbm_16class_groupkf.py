"""
28. 농장 단위 GroupKFold로 검증하는 16클래스 LGBM

26번(StratifiedKFold)은 농장이 97.1% 겹쳐 OOF가 높게 나와서 바꿈.
test는 전부 신규 농장이라 농장 단위로 나눠야 함.

데이터: features_full_lineage.parquet (2.4M, area 중복버그 수정, sire 4피처 포함)
        + hanwoo_train.csv의 FARM_UNIQUE_NO (행 1:1 정렬 검증됨) → group 키

옵션:
  --sample F     농장의 F 비율만 사용 (timing/스크리닝, 그룹 단위 샘플)
  --no-sire      sire 4피처 제외 (비교용 baseline)
  --folds N      GroupKFold 폴드 수 (default 5)
  --save-models  models/lgbm_16class_gkf[_nosire]_fold{n}.pkl 저장 (풀런만)
  --tag NAME     출력 파일 태그

출력: output/tables/metrics_16class_gkf[_TAG].csv
      data/processed/oof_probs_16class_gkf[_TAG].npy (풀런만)
"""

import argparse
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings('ignore')

ROOT      = Path(__file__).resolve().parents[2]
DATA      = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL   = ROOT / 'output' / 'tables'
MODELS    = ROOT / 'models'
OUT_TBL.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

SLAUGHTER_COLS = [
    'BACKFAT','REA','WINDEX','INSFAT','YUKSAK',
    'FATSAK','TISSUE','WEIGHT','GROWTH','COST_AMT','stn',
]
SIRE_COLS = ['sire_grade_mean_smooth','sire_grade_std','sire_count','sire_top_grade_rate']
TARGET = 'LAST_GRADE_ENC'
GRADE_ORDER = [
    '1++A','1++B','1++C', '1+A','1+B','1+C',
    '1A','1B','1C', '2A','2B','2C', '3A','3B','3C','등외',
]
NUM_CLASS = 16

LGBM_PARAMS = {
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=float, default=1.0, help='농장 샘플 비율 (그룹 단위)')
    ap.add_argument('--no-sire', action='store_true', help='sire 피처 제외')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--save-models', action='store_true')
    ap.add_argument('--tag', type=str, default='')
    args = ap.parse_args()

    tag = args.tag or ('nosire' if args.no_sire else 'sire')

    print("="*64)
    print(f"GroupKFold-by-FARM 16클래스 | sire={'제외' if args.no_sire else '포함'} "
          f"| sample={args.sample} | folds={args.folds} | tag={tag}")
    print("="*64)

    # ── 데이터 + 농장 group 키 (행 1:1 정렬) ────────────────────────────────
    df = pd.read_parquet(PROCESSED / 'features_full_lineage.parquet')
    farm = pd.read_csv(DATA / 'hanwoo_train.csv', usecols=['FARM_UNIQUE_NO'],
                       encoding='utf-8-sig')['FARM_UNIQUE_NO'].values
    assert len(df) == len(farm), f"행 불일치: parquet {len(df)} vs farm {len(farm)}"
    print(f"  parquet {df.shape}, 농장 {pd.Series(farm).nunique():,}개 (정렬 검증 OK)")

    # ── 농장 단위 샘플 (timing/스크리닝) ────────────────────────────────────
    if args.sample < 1.0:
        rng = np.random.RandomState(42)
        uniq = pd.unique(farm)
        keep = set(rng.choice(uniq, size=int(len(uniq) * args.sample), replace=False))
        mask = pd.Series(farm).isin(keep).values
        df, farm = df.loc[mask].reset_index(drop=True), farm[mask]
        print(f"  샘플 후: {df.shape}, 농장 {pd.Series(farm).nunique():,}개")

    drop = set(SLAUGHTER_COLS) | {TARGET}
    if args.no_sire:
        drop |= set(SIRE_COLS)
    feat_cols = [c for c in df.columns if c not in drop]
    X = df[feat_cols].astype('float32')
    y = df[TARGET].astype('int32')
    print(f"  피처 {len(feat_cols)}개 (sire {'제외' if args.no_sire else '포함'})")

    # ── GroupKFold ──────────────────────────────────────────────────────────
    gkf = GroupKFold(n_splits=args.folds)
    oof = np.zeros((len(df), NUM_CLASS), dtype='float32')
    fold_metrics = []
    t0 = time.time()

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=farm)):
        ft = time.time()
        # 누설 검증: train/val 농장 교집합 0 이어야 함
        overlap = len(set(farm[tr]) & set(farm[va]))
        sw = compute_sample_weight('balanced', y.iloc[tr])

        dtr = lgb.Dataset(X.iloc[tr], label=y.iloc[tr], weight=sw, free_raw_data=False)
        dva = lgb.Dataset(X.iloc[va], label=y.iloc[va], reference=dtr, free_raw_data=False)
        model = lgb.train(
            LGBM_PARAMS, dtr, num_boost_round=N_ROUNDS, valid_sets=[dva],
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        oof[va] = model.predict(X.iloc[va], num_iteration=model.best_iteration)
        f1 = f1_score(y.iloc[va], oof[va].argmax(1), average='macro', zero_division=0)
        dt = time.time() - ft
        fold_metrics.append({'fold': fold+1, 'best_iter': model.best_iteration,
                             'macro_f1': round(f1, 4), 'farm_overlap': overlap,
                             'sec': round(dt, 1)})
        print(f"  Fold {fold+1}/{args.folds}: F1={f1:.4f} iter={model.best_iteration} "
              f"overlap={overlap} ({dt:.0f}s)")

        if args.save_models and args.sample == 1.0:
            mp = MODELS / f'lgbm_16class_gkf_{tag}_fold{fold+1}.pkl'
            with open(mp, 'wb') as f:
                pickle.dump(model, f)

    oof_cls = oof.argmax(1)
    oof_f1  = f1_score(y, oof_cls, average='macro', zero_division=0)
    total   = time.time() - t0

    print("\n" + "="*64)
    print(f"OOF Macro-F1 (GroupKFold, raw argmax): {oof_f1:.4f}   [{total/60:.1f}분]")
    print("="*64)
    print(pd.DataFrame(fold_metrics).to_string(index=False))
    print("\n클래스별:")
    print(classification_report(y, oof_cls, target_names=GRADE_ORDER, zero_division=0))

    suffix = f'_{tag}' if tag else ''
    md = pd.DataFrame(fold_metrics)
    md['oof_macro_f1'] = oof_f1
    md['sample'] = args.sample
    md.to_csv(OUT_TBL / f'metrics_16class_gkf{suffix}.csv', index=False, encoding='utf-8-sig')
    print(f"\n지표 저장: output/tables/metrics_16class_gkf{suffix}.csv")
    if args.sample == 1.0:
        np.save(PROCESSED / f'oof_probs_16class_gkf{suffix}.npy', oof)
        print(f"OOF 저장: data/processed/oof_probs_16class_gkf{suffix}.npy")
    print("[완료]")


if __name__ == '__main__':
    main()
