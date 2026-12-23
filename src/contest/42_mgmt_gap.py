"""
42. 농가 관리격차 vs 기상효과 비교

정의:
  · 기상 효과  = csi_90d 중앙값 기준 '더움'(상위 50%) vs '시원'(하위 50%)의 1++ 비율 차
  · 관리 격차  = farm_death_rate 중앙값 기준 '양호'(하위 50%) vs '취약'(상위 50%)의 1++ 비율 차
                (폐사율 = 사육 환경·관리 수준의 직접 결과 지표. 낮을수록 양호)
  · 보조 지표  = farm_density(사육밀도), farm_size(농장규모) 기준 동일 계산

출력: output/tables/mgmt_gap_vs_weather.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL = ROOT / 'output' / 'tables'
OUT_TBL.mkdir(parents=True, exist_ok=True)

# 16클래스 → 5클래스(육질군) 매핑
GRADE_MAP_5 = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2,
               9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 4, 15: 4}


def split_gap(df: pd.DataFrame, col: str, high_is_good: bool, label: str) -> dict:
    """col의 중앙값으로 2분할 후 1++ 비율 격차 산출"""
    d = df.dropna(subset=[col])
    d = d[np.isfinite(d[col])]
    med = d[col].median()
    if high_is_good:
        good = d[d[col] > med]['is_1pp'].mean()
        bad = d[d[col] <= med]['is_1pp'].mean()
    else:
        good = d[d[col] <= med]['is_1pp'].mean()
        bad = d[d[col] > med]['is_1pp'].mean()
    return {
        'group': label, 'split_col': col, 'median': round(float(med), 4),
        'n': int(len(d)),
        'good_1pp': round(float(good), 4), 'bad_1pp': round(float(bad), 4),
        'gap_pp': round(float((good - bad) * 100), 2),
    }


def main():
    print('=' * 60)
    print('농가 관리격차 vs 기상효과')
    print('=' * 60)

    df = pd.read_parquet(PROCESSED / 'features_full.parquet')
    df['is_1pp'] = (df['LAST_GRADE_ENC'].map(GRADE_MAP_5) == 0).astype('int8')
    overall = float(df['is_1pp'].mean())
    print(f'  전체 {len(df):,}두 | 1++ 비율 {overall:.4f}')

    rows = []

    # ── 기상 효과: csi_90d 중앙값 분할 (높을수록 '더움' = 스트레스↑) ──
    d = df.dropna(subset=['csi_90d'])
    med = d['csi_90d'].median()
    hot = d[d['csi_90d'] > med]['is_1pp'].mean()
    cool = d[d['csi_90d'] <= med]['is_1pp'].mean()
    rows.append({
        'group': '기상(CSI 90일)', 'split_col': 'csi_90d', 'median': round(float(med), 4),
        'n': int(len(d)),
        'good_1pp': round(float(hot), 4),    # '더움'을 good 열에 배치(부호 해석 주의)
        'bad_1pp': round(float(cool), 4),    # '시원'
        'gap_pp': round(float((hot - cool) * 100), 2),
    })
    print(f"  [기상]   더움 {hot:.4f} vs 시원 {cool:.4f} → {(hot-cool)*100:+.2f}%p (양수=교란)")

    # ── 관리 격차 ──
    for col, good_high, lab in [
        ('farm_death_rate', False, '관리(폐사율)'),
        ('farm_density', False, '관리(사육밀도)'),
        ('farm_size', True, '관리(농장규모)'),
    ]:
        r = split_gap(df, col, good_high, lab)
        rows.append(r)
        print(f"  [{lab}] 양호 {r['good_1pp']:.4f} vs 취약 {r['bad_1pp']:.4f} → {r['gap_pp']:+.2f}%p")

    out = pd.DataFrame(rows)

    # 주력 비교: 폐사율 기준 관리격차 ÷ 기상효과
    w = abs(out.loc[out['split_col'] == 'csi_90d', 'gap_pp'].iloc[0])
    m = abs(out.loc[out['split_col'] == 'farm_death_rate', 'gap_pp'].iloc[0])
    ratio = m / w if w else np.nan
    out['ratio_vs_weather'] = (out['gap_pp'].abs() / w).round(2)

    path = OUT_TBL / 'mgmt_gap_vs_weather.csv'
    out.to_csv(path, index=False, encoding='utf-8-sig')

    print('\n' + '=' * 60)
    print(f'  관리격차(폐사율) {m:.2f}%p ÷ 기상효과 {w:.2f}%p = 약 {ratio:.1f}배')
    print('=' * 60)
    print(out.to_string(index=False))
    print(f'\n저장: {path}')


if __name__ == '__main__':
    main()
