"""
32. GroupKFold 16클래스 + 3대 족보 fold-aware OOF target encoding

아빠뿐 아니라 자손 수가 충분한 조상(KPN/친조부/외조부/친조모)까지 fold내 인코딩.
모두 GroupKFold fold 내부에서 train-fold만으로 통계 산출 → 누수 차단.
제외: MOTHER/외조모 (마리당 자손 ~1.4/2.0 → 암기=누수).

조상별 피처: <key>_sm(smooth mean grade) + <key>_top(1++A rate).
  아빠(FATHER)는 기존대로 sm/std/cnt/top 4종 유지(검증된 효과).

옵션:
  --no-pedigree   조부모/KPN 제외 = 아빠만 (비교 baseline)
  --no-weather    THI·폭염·강수·풍속·CSI 등 기상 27피처 전부 제외
  --sample F  --folds N  --save-models  --params-json PATH  --tag NAME
출력: output/tables/metrics_16class_gkf_<tag>.csv, oof_probs_16class_gkf_<tag>.npy(풀런)
"""
import argparse, time, pickle, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL = ROOT / 'output' / 'tables'
MODELS = ROOT / 'models'
OUT_TBL.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)

SLAUGHTER_COLS = ['BACKFAT','REA','WINDEX','INSFAT','YUKSAK','FATSAK',
                  'TISSUE','WEIGHT','GROWTH','COST_AMT','stn']
PRECOMP_SIRE = ['sire_grade_mean_smooth','sire_grade_std','sire_count','sire_top_grade_rate']
TARGET = 'LAST_GRADE_ENC'
GRADE_ORDER = ['1++A','1++B','1++C','1+A','1+B','1+C','1A','1B','1C',
               '2A','2B','2C','3A','3B','3C','등외']
NUM_CLASS = 16
WEATHER_KEYWORDS = [
    'thi_', 'heat_days', 'tropical', 'precip', 'ws_max', 'csi_', 'consecutive',
]

# 추가 조상 (신뢰 가능): (lineage 컬럼, 짧은이름, smoothing k)
EXTRA_ANCESTORS = [
    ('KPN_NO',              'kpn',  10),
    ('F_GFATHER_CATTLE_NO', 'fgs',  20),   # 친할아버지 (자손 많음→k 크게)
    ('M_GFATHER_CATTLE_NO', 'mgs',  10),   # 외할아버지 (모계 독립신호)
    ('F_GMOTHER_ANIMAL_NO', 'fgd',  10),   # 친할머니
]

LGBM_PARAMS = {
    'objective':'multiclass','num_class':NUM_CLASS,'metric':'multi_logloss',
    'learning_rate':0.05,'num_leaves':127,'max_depth':-1,'min_child_samples':50,
    'feature_fraction':0.8,'bagging_fraction':0.8,'bagging_freq':5,
    'lambda_l1':0.1,'lambda_l2':0.1,'n_jobs':-1,'seed':42,'verbosity':-1,
}
N_ROUNDS, EARLY_STOP = 3000, 100


def mean_top(key_tr, y_tr, key_all, k, gmean, gtop):
    d = pd.DataFrame({'k': key_tr, 'y': y_tr}); d = d[d['k'].notna()]
    g = d.groupby('k')['y'].agg(['mean','count'])
    g['sm'] = (g['count']*g['mean'] + k*gmean)/(g['count']+k)
    d['t'] = (d['y']==0).astype('float32'); topm = d.groupby('k')['t'].mean()
    ka = pd.Series(key_all); notna = ka.notna()
    return (ka.map(g['sm']).where(notna).fillna(gmean).to_numpy('float32'),
            ka.map(topm).where(notna).fillna(gtop).to_numpy('float32'))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=float, default=1.0)
    ap.add_argument('--no-pedigree', action='store_true', help='아빠만 (비교 baseline)')
    ap.add_argument('--no-weather', action='store_true',
                    help='THI·폭염·강수·풍속·CSI 등 기상 27피처 전부 제외')
    ap.add_argument('--keep-weight', action='store_true',
                    help='WEIGHT(도체중량) 피처 포함 — test에 100% 존재하는 합법 피처(누수 아님)')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--save-models', action='store_true')
    ap.add_argument('--params-json', type=str, default='')
    ap.add_argument('--tag', type=str, default='')
    args = ap.parse_args()
    tag = args.tag or ('faSire' if args.no_pedigree else 'pedigree')
    if args.no_weather and not args.tag:
        tag += '_noweather'

    params = dict(LGBM_PARAMS)
    if args.params_json:
        with open(args.params_json, encoding='utf-8') as f:
            params.update(json.load(f).get('best_params', {}))
        print(f"  튜닝 파라미터 적용: {args.params_json}")

    print("="*64)
    print(f"GKF 족보 | pedigree={'제외(아빠만)' if args.no_pedigree else '3대'} "
          f"| sample={args.sample} folds={args.folds} tag={tag}")
    print("="*64)

    df = pd.read_parquet(PROCESSED / 'features_full_lineage.parquet')
    cattle = pd.read_csv(DATA/'hanwoo_train.csv', usecols=['CATTLE_NO','FARM_UNIQUE_NO'], encoding='utf-8-sig')
    keycols = ['CATTLE_NO','FATHER_CATTLE_NO'] + [c for c,_,_ in EXTRA_ANCESTORS]
    lin = pd.read_csv(DATA/'hanwoo_lineage.csv', usecols=keycols, encoding='utf-8-sig')
    aux = cattle.merge(lin, on='CATTLE_NO', how='left')
    assert len(df) == len(aux)
    farm = aux['FARM_UNIQUE_NO'].to_numpy()
    father = aux['FATHER_CATTLE_NO'].to_numpy()
    extra = {short: aux[col].to_numpy() for col, short, _ in EXTRA_ANCESTORS}
    y_full = df[TARGET].astype('int32').to_numpy()
    print(f"  parquet {df.shape}, 농장 {pd.Series(farm).nunique():,}")

    if args.sample < 1.0:
        rng = np.random.RandomState(42)
        uniq = pd.unique(farm)
        keep = set(rng.choice(uniq, int(len(uniq)*args.sample), replace=False))
        mask = pd.Series(farm).isin(keep).to_numpy()
        df = df.loc[mask].reset_index(drop=True)
        farm, father, y_full = farm[mask], father[mask], y_full[mask]
        extra = {k: v[mask] for k, v in extra.items()}
        print(f"  샘플: {df.shape}, 농장 {pd.Series(farm).nunique():,}")

    excl = set(SLAUGHTER_COLS)|{TARGET}|set(PRECOMP_SIRE)
    if args.keep_weight:
        excl.discard('WEIGHT')
        df['WEIGHT'] = df['WEIGHT'].replace(-99, np.nan)   # -99→NaN 룰
        print(f"  WEIGHT 포함 (test 100% 존재, 합법). 결측 {df['WEIGHT'].isna().mean()*100:.2f}%")
    base_cols = [c for c in df.columns if c not in excl]
    weather_cols = [
        c for c in base_cols if any(keyword in c for keyword in WEATHER_KEYWORDS)
    ]
    if args.no_weather:
        base_cols = [c for c in base_cols if c not in weather_cols]
        print(f"  기상 피처 제외: {len(weather_cols)}개")
        print(f"  제외 목록: {', '.join(weather_cols)}")
    base = df[base_cols].astype('float32')
    y = pd.Series(y_full)
    nfeat = base.shape[1] + 4 + (0 if args.no_pedigree else 2*len(EXTRA_ANCESTORS))
    print(f"  피처 {nfeat} (base {base.shape[1]} + 아빠4{'' if args.no_pedigree else f' + 조상 {len(EXTRA_ANCESTORS)}×2'})")

    gkf = GroupKFold(n_splits=args.folds)
    oof = np.zeros((len(df), NUM_CLASS), dtype='float32')
    fold_metrics = []; t0 = time.time()

    for fold, (tr, va) in enumerate(gkf.split(base, y, groups=farm)):
        ft = time.time()
        gmean = float(y_full[tr].mean()); gtop = float((y_full[tr]==0).mean())
        sm, std, cnt, top = sire_full(father[tr], y_full[tr], father, 10, gmean, gtop)
        enc = {'sire_sm': sm, 'sire_std': std, 'sire_cnt': cnt, 'sire_top': top}
        if not args.no_pedigree:
            for col, short, k in EXTRA_ANCESTORS:
                a_sm, a_top = mean_top(extra[short][tr], y_full[tr], extra[short], k, gmean, gtop)
                enc[f'{short}_sm'] = a_sm; enc[f'{short}_top'] = a_top

        Xf = pd.concat([base.reset_index(drop=True), pd.DataFrame(enc, index=base.index)], axis=1)
        sw = compute_sample_weight('balanced', y.iloc[tr])
        dtr = lgb.Dataset(Xf.iloc[tr], label=y.iloc[tr], weight=sw, free_raw_data=False)
        dva = lgb.Dataset(Xf.iloc[va], label=y.iloc[va], reference=dtr, free_raw_data=False)
        model = lgb.train(params, dtr, num_boost_round=N_ROUNDS, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        oof[va] = model.predict(Xf.iloc[va], num_iteration=model.best_iteration)
        f1 = f1_score(y.iloc[va], oof[va].argmax(1), average='macro', zero_division=0)
        overlap = len(set(farm[tr]) & set(farm[va]))
        dt = time.time()-ft
        fold_metrics.append({'fold':fold+1,'best_iter':model.best_iteration,
                             'macro_f1':round(f1,4),'farm_overlap':overlap,'sec':round(dt,1)})
        print(f"  Fold {fold+1}/{args.folds}: F1={f1:.4f} iter={model.best_iteration} overlap={overlap} ({dt:.0f}s)")
        if args.save_models and args.sample == 1.0:
            with open(MODELS / f'lgbm_16class_gkf_{tag}_fold{fold+1}.pkl','wb') as fo:
                pickle.dump(model, fo)

    oof_cls = oof.argmax(1)
    oof_f1 = f1_score(y, oof_cls, average='macro', zero_division=0)
    print("\n"+"="*64)
    print(f"OOF Macro-F1 (GKF, {tag}): {oof_f1:.4f}   [{(time.time()-t0)/60:.1f}분]")
    print("="*64)
    print(pd.DataFrame(fold_metrics).to_string(index=False))
    print("\n클래스별:")
    print(classification_report(y, oof_cls, target_names=GRADE_ORDER, zero_division=0))

    suffix = f'_{tag}'
    md = pd.DataFrame(fold_metrics); md['oof_macro_f1']=oof_f1; md['sample']=args.sample
    md.to_csv(OUT_TBL / f'metrics_16class_gkf{suffix}.csv', index=False, encoding='utf-8-sig')
    print(f"\n지표 저장: output/tables/metrics_16class_gkf{suffix}.csv")
    if args.sample == 1.0:
        np.save(PROCESSED / f'oof_probs_16class_gkf{suffix}.npy', oof)
    print("[완료]")


if __name__ == '__main__':
    main()
