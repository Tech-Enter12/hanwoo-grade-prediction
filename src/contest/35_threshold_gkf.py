"""
35. GroupKFold OOF 확률 → per-class threshold 가중치 (전이 검증 포함)

문제: 처음에는 전체 OOF에 가중치 최적화 후 같은 OOF로 측정 → 과적합(전이X).
해결: GroupKFold(FARM)로 OOF를 나눠 train-OOF로 가중치 학습 → val-OOF로 측정.
      폴드별 '떼어둔 농장'에서의 게인 = 신규농장 전이 추정(= Public 전이).
      게인이 견고히 양수일 때만 채택. 최종 가중치는 전체 OOF로 적합 후 저장.

입력: data/processed/oof_probs_16class_gkf_pedigree_tuned.npy
      data/processed/features_full_lineage.parquet (정답)
      data/hanwoo/hanwoo_train.csv (FARM 그룹)
출력: output/tables/threshold_gkf_summary.csv, threshold_gkf_weights.csv
실행: python src/contest/35_threshold_gkf.py
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL = ROOT / 'output' / 'tables'

TARGET = 'LAST_GRADE_ENC'
NUM_CLASS = 16
GRADE_ORDER = ['1++A','1++B','1++C','1+A','1+B','1+C','1A','1B','1C',
               '2A','2B','2C','3A','3B','3C','등외']
OPT_SAMPLE = 400_000   # 가중치 최적화용 서브샘플(속도). 가중치는 전역이라 안정.
MAXITER = 1000
SEED = 42


def optimize_weights(probs, y, maxiter=MAXITER):
    """probs,y(서브샘플)에 Nelder-Mead로 per-class 곱가중치 최적화."""
    def neg(w):
        w = np.clip(w, 0.1, 10.0)
        return -f1_score(y, (probs*w).argmax(1), average='macro', zero_division=0)
    res = minimize(neg, np.ones(NUM_CLASS), method='Nelder-Mead',
                   options={'maxiter':maxiter,'xatol':1e-4,'fatol':1e-4,'disp':False})
    return np.clip(res.x, 0.1, 10.0)


def macro(probs, y, w=None):
    p = probs if w is None else probs*w
    return f1_score(y, p.argmax(1), average='macro', zero_division=0)


def main():
    print("="*60); print("GroupKFold threshold 전이 검증"); print("="*60)
    probs = np.load(PROCESSED/'oof_probs_16class_gkf_pedigree_tuned.npy')
    y = pd.read_parquet(PROCESSED/'features_full_lineage.parquet', columns=[TARGET])[TARGET].to_numpy('int32')
    farm = pd.read_csv(DATA/'hanwoo_train.csv', usecols=['FARM_UNIQUE_NO'], encoding='utf-8-sig')['FARM_UNIQUE_NO'].to_numpy()
    assert len(probs)==len(y)==len(farm), f"{len(probs)},{len(y)},{len(farm)}"
    print(f"  OOF {probs.shape}, 농장 {pd.Series(farm).nunique():,}")

    raw_full = macro(probs, y)
    print(f"  전체 OOF raw Macro-F1: {raw_full:.4f}\n")

    # ── 전이 검증: GroupKFold, train-OOF 학습 → val-OOF 측정 ──
    rng = np.random.RandomState(SEED)
    gkf = GroupKFold(n_splits=5)
    rows = []
    for k,(tr,va) in enumerate(gkf.split(probs, y, groups=farm)):
        sub = tr if len(tr)<=OPT_SAMPLE else rng.choice(tr, OPT_SAMPLE, replace=False)
        w = optimize_weights(probs[sub], y[sub])
        raw_va = macro(probs[va], y[va])
        tun_va = macro(probs[va], y[va], w)
        rows.append({'fold':k+1,'val_raw':round(raw_va,4),'val_tuned':round(tun_va,4),
                     'val_gain':round(tun_va-raw_va,4)})
        print(f"  Fold {k+1}: val raw {raw_va:.4f} → tuned {tun_va:.4f}  (Δ{tun_va-raw_va:+.4f})")

    res = pd.DataFrame(rows)
    mean_gain = res['val_gain'].mean()
    all_pos = (res['val_gain']>0).all()
    print("\n"+"="*60)
    print(f"평균 전이 게인: {mean_gain:+.4f}  (5폴드 전부 양수: {all_pos})")
    print("="*60)
    res.to_csv(OUT_TBL/'threshold_gkf_summary.csv', index=False, encoding='utf-8-sig')

    # ── 최종 가중치(전체 OOF 적합) 저장 — 채택은 사람이 게인 보고 결정 ──
    sub = rng.choice(len(probs), OPT_SAMPLE, replace=False)
    w_final = optimize_weights(probs[sub], y[sub])
    pd.DataFrame({'grade':GRADE_ORDER,'weight':w_final.round(6)}).to_csv(
        OUT_TBL/'threshold_gkf_weights.csv', index=False, encoding='utf-8-sig')
    print("\n클래스별 최종 가중치:")
    for g,wv in zip(GRADE_ORDER, w_final):
        print(f"  {g:6s}: {wv:.3f}")
    print(f"\n전체 OOF: raw {raw_full:.4f} → tuned {macro(probs,y,w_final):.4f} (참고용, 낙관적)")
    print("→ threshold_gkf_summary.csv / threshold_gkf_weights.csv 저장")
    verdict = "채택 권장" if (mean_gain>0.002 and all_pos) else ("미세/불안정 → 보류" if mean_gain>0 else "효과없음 → 폐기")
    print(f"\n판정: 평균게인 {mean_gain:+.4f} → {verdict}")
    print("[완료]")


if __name__ == '__main__':
    main()
