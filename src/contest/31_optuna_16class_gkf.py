"""
31. 16클래스 GroupKFold Optuna 튜닝

GroupKFold 30% 샘플 1-fold에서 sire 인코딩을 1회 사전계산 → trial마다 LGBM 파라미터만 탐색.
찾은 값은 32번에 --params-json으로 넘겨 5-fold로 다시 확인.

출력: output/tables/optuna_16class_gkf_best.json, optuna_16class_gkf_trials.csv
"""
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL = ROOT / 'output' / 'tables'
OUT_TBL.mkdir(parents=True, exist_ok=True)

SLAUGHTER_COLS = ['BACKFAT','REA','WINDEX','INSFAT','YUKSAK','FATSAK',
                  'TISSUE','WEIGHT','GROWTH','COST_AMT','stn']
PRECOMP_SIRE = ['sire_grade_mean_smooth','sire_grade_std','sire_count','sire_top_grade_rate']
TARGET = 'LAST_GRADE_ENC'
NUM_CLASS = 16
SEED = 42
SAMPLE = 0.30
N_TRIALS = 60
K_SIRE = 10

# 현 모델(미튜닝) 기준 파라미터 — 베이스라인 비교용
BASE_PARAMS = dict(num_leaves=127, max_depth=-1, min_child_samples=50,
                   learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=5, lambda_l1=0.1, lambda_l2=0.1, min_split_gain=0.0)


def sire_encode(key_tr, y_tr, key_all, k, gmean, gtop):
    d = pd.DataFrame({'k': key_tr, 'y': y_tr}); d = d[d['k'].notna()]
    g = d.groupby('k')['y'].agg(['mean','std','count'])
    g['sm'] = (g['count']*g['mean'] + k*gmean)/(g['count']+k); g['std'] = g['std'].fillna(0.0)
    d['t'] = (d['y']==0).astype('float32'); topm = d.groupby('k')['t'].mean()
    ka = pd.Series(key_all); notna = ka.notna()
    return (ka.map(g['sm']).where(notna).fillna(gmean).to_numpy('float32'),
            ka.map(g['std']).fillna(0.0).to_numpy('float32'),
            ka.map(g['count']).fillna(0.0).to_numpy('float32'),
            ka.map(topm).where(notna).fillna(gtop).to_numpy('float32'))


print("="*60); print("16클래스 GroupKFold Optuna (30% 1-fold)"); print("="*60)
df = pd.read_parquet(PROCESSED / 'features_full_lineage.parquet')
aux = pd.read_csv(DATA/'hanwoo_train.csv', usecols=['CATTLE_NO','FARM_UNIQUE_NO'], encoding='utf-8-sig')
lin = pd.read_csv(DATA/'hanwoo_lineage.csv', usecols=['CATTLE_NO','FATHER_CATTLE_NO'], encoding='utf-8-sig')
aux = aux.merge(lin, on='CATTLE_NO', how='left')
farm = aux['FARM_UNIQUE_NO'].to_numpy(); father = aux['FATHER_CATTLE_NO'].to_numpy()
y_full = df[TARGET].astype('int32').to_numpy()

rng = np.random.RandomState(SEED)
uniq = pd.unique(farm); keep = set(rng.choice(uniq, int(len(uniq)*SAMPLE), replace=False))
mask = pd.Series(farm).isin(keep).to_numpy()
df = df.loc[mask].reset_index(drop=True); farm, father, y_full = farm[mask], father[mask], y_full[mask]
base = df[[c for c in df.columns if c not in set(SLAUGHTER_COLS)|{TARGET}|set(PRECOMP_SIRE)]].astype('float32')
print(f"  30% 샘플 {df.shape}, 농장 {pd.Series(farm).nunique():,}")

# 1-fold (GroupKFold 5의 첫 fold = farm-disjoint 80/20)
tr, va = next(GroupKFold(5).split(base, y_full, groups=farm))
gmean = float(y_full[tr].mean()); gtop = float((y_full[tr]==0).mean())
sm, std, cnt, top = sire_encode(father[tr], y_full[tr], father, K_SIRE, gmean, gtop)
Xall = pd.concat([base.reset_index(drop=True),
                  pd.DataFrame({'sire_sm':sm,'sire_std':std,'sire_cnt':cnt,'sire_top':top})], axis=1)
X_tr, X_va = Xall.iloc[tr], Xall.iloc[va]
y_tr, y_va = y_full[tr], y_full[va]
sw_tr = compute_sample_weight('balanced', y_tr)
print(f"  train {X_tr.shape} / val {X_va.shape}, farm overlap={len(set(farm[tr])&set(farm[va]))}")


def fit_eval(p, rounds=600, stop=40):
    params = {'objective':'multiclass','num_class':NUM_CLASS,'metric':'multi_logloss',
              'verbosity':-1,'n_jobs':-1,'seed':SEED, **p}
    dtr = lgb.Dataset(X_tr, label=y_tr, weight=sw_tr)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(stop, verbose=False)])
    pred = m.predict(X_va, num_iteration=m.best_iteration)
    return f1_score(y_va, pred.argmax(1), average='macro', zero_division=0), m.best_iteration


base_f1, base_it = fit_eval(BASE_PARAMS, rounds=3000, stop=100)
print(f"\n  [베이스라인 미튜닝] val Macro-F1={base_f1:.4f} (iter={base_it})")


def objective(trial):
    p = {
        'learning_rate':     trial.suggest_float('learning_rate', 0.02, 0.12, log=True),
        'num_leaves':        trial.suggest_int('num_leaves', 63, 350),
        'max_depth':         trial.suggest_int('max_depth', 5, 14),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 300),
        'feature_fraction':  trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction':  trial.suggest_float('bagging_fraction', 0.6, 1.0),
        'bagging_freq':      trial.suggest_int('bagging_freq', 1, 10),
        'lambda_l1':         trial.suggest_float('lambda_l1', 1e-3, 10.0, log=True),
        'lambda_l2':         trial.suggest_float('lambda_l2', 1e-3, 10.0, log=True),
        'min_split_gain':    trial.suggest_float('min_split_gain', 0.0, 1.0),
    }
    f1, _ = fit_eval(p)
    return f1


print(f"\n  Optuna 시작 ({N_TRIALS} trials)...")
study = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True))
t0 = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
print(f"  완료 {(time.time()-t0)/60:.1f}분")
print(f"  베이스라인:{base_f1:.4f}  →  튜닝 best:{study.best_value:.4f}  (Δ{study.best_value-base_f1:+.4f})")

study.trials_dataframe().to_csv(OUT_TBL/'optuna_16class_gkf_trials.csv', index=False, encoding='utf-8-sig')
out = {'best_value': study.best_value, 'baseline_value': base_f1,
       'delta': study.best_value - base_f1, 'sample': SAMPLE, 'n_trials': N_TRIALS,
       'best_params': study.best_params}
with open(OUT_TBL/'optuna_16class_gkf_best.json','w',encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("  → output/tables/optuna_16class_gkf_best.json 저장"); print("[완료]")
