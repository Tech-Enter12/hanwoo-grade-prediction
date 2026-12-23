"""
44. 조인 중복 영향 감사 — 구(features_full, 2.69M) vs 신(features_full_lineage, 2.41M)
    저비용 집계 수치가 area-join 중복 제거로 얼마나 바뀌는지 한 표로 비교.
    모델 재학습 없음.

출력: output/tables/dedup_diff_audit.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL = ROOT / 'output' / 'tables'
OUT_TBL.mkdir(parents=True, exist_ok=True)

GRADE_MAP_5 = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2,
               9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 4, 15: 4}
PRICE = 1_125_000
YEARS = 3

COLS = ['LAST_GRADE_ENC', 'sido_enc', 'farm_death_rate', 'farm_density',
        'farm_size', 'csi_90d', 'hsi']


def load(fname):
    schema = set(pd.io.parquet.pq.read_schema(PROCESSED / fname).names) \
        if hasattr(pd.io.parquet, 'pq') else None
    import pyarrow.parquet as pq
    avail = set(pq.read_schema(PROCESSED / fname).names)
    cols = [c for c in COLS if c in avail]
    df = pd.read_parquet(PROCESSED / fname, columns=cols)
    df['is_1pp'] = (df['LAST_GRADE_ENC'].map(GRADE_MAP_5) == 0).astype('int8')
    return df, avail


def weather_effect(df):
    d = df.dropna(subset=['csi_90d'])
    med = d['csi_90d'].median()
    hot = d[d['csi_90d'] > med]['is_1pp'].mean()
    cool = d[d['csi_90d'] <= med]['is_1pp'].mean()
    return (hot - cool) * 100


def mgmt_gap(df, col, high_is_good):
    d = df.dropna(subset=[col])
    d = d[np.isfinite(d[col])]
    med = d[col].median()
    if high_is_good:
        good = d[d[col] > med]['is_1pp'].mean()
        bad = d[d[col] <= med]['is_1pp'].mean()
    else:
        good = d[d[col] <= med]['is_1pp'].mean()
        bad = d[d[col] > med]['is_1pp'].mean()
    return (good - bad) * 100


MIN_N = 10_000  # 표본 1만두 미만 시도는 순위에서 제외


def sido_table(df):
    train = pd.read_csv(DATA / 'hanwoo_train.csv', usecols=['sido'], encoding='utf-8-sig')
    sido_list = sorted(train['sido'].unique())
    df = df.copy()
    df['sido'] = df['sido_enc'].map({i: v for i, v in enumerate(sido_list)})
    df = df[np.isfinite(df['farm_death_rate'])]
    g = df.groupby('sido').agg(
        n_head=('is_1pp', 'size'),
        pp_1pp=('is_1pp', 'mean'),
        death_rate=('farm_death_rate', 'mean'),
    ).reset_index()
    g = g[g['n_head'] >= MIN_N].copy()  # 1만두 필터 먼저, 그 뒤 순위
    g['death_rank'] = g['death_rate'].rank(ascending=False)
    g['grade_rank'] = g['pp_1pp'].rank(ascending=True)
    g['vuln_score'] = (g['death_rank'] + g['grade_rank']) / 2
    return g.sort_values('vuln_score').reset_index(drop=True)


def main():
    rows = []
    old, old_cols = load('features_full.parquet')
    new, new_cols = load('features_full_lineage.parquet')

    def add(metric, o, n, dec=2):
        o = round(float(o), dec); n = round(float(n), dec)
        rows.append({'metric': metric, 'old': o, 'new': n,
                     'delta': round(n - o, dec), 'same_at_display': o == n})

    add('n_rows', len(old), len(new), 0)
    add('overall_1pp', old['is_1pp'].mean() * 100, new['is_1pp'].mean() * 100)

    # 기상효과 (CSI 90일, %p)
    add('weather_effect_pp(csi90)', weather_effect(old), weather_effect(new))

    # 관리격차 (폐사율/밀도/규모, %p)
    for col, hg, lab in [('farm_death_rate', False, 'mgmt_gap_death'),
                         ('farm_density', False, 'mgmt_gap_density'),
                         ('farm_size', True, 'mgmt_gap_size')]:
        add(f'{lab}_pp', mgmt_gap(old, col, hg), mgmt_gap(new, col, hg))

    # 비율 (관리격차/기상효과)
    ow = abs(weather_effect(old)); om = abs(mgmt_gap(old, 'farm_death_rate', False))
    nw = abs(weather_effect(new)); nm = abs(mgmt_gap(new, 'farm_death_rate', False))
    add('ratio_mgmt_over_weather', om / ow if ow else np.nan,
        nm / nw if nw else np.nan, 1)

    out = pd.DataFrame(rows)
    path = OUT_TBL / 'dedup_diff_audit.csv'
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print('=' * 70)
    print('구(2.69M) vs 신(2.41M) 저비용 집계 차이')
    print('=' * 70)
    print(out.to_string(index=False))

    # 시도 순위 비교 (n>=10,000 필터 적용 후)
    to = sido_table(old); tn = sido_table(new)
    so = to[['sido', 'n_head', 'vuln_score']].rename(
        columns={'n_head': 'old_n', 'vuln_score': 'old_score'})
    sn = tn[['sido', 'n_head', 'vuln_score']].rename(
        columns={'n_head': 'new_n', 'vuln_score': 'new_score'})
    so['old_rank'] = so['old_score'].rank()
    sn['new_rank'] = sn['new_score'].rank()
    m = so.merge(sn, on='sido', how='outer').sort_values('new_rank')
    m['rank_moved'] = (m['old_rank'] - m['new_rank']).abs()
    print(f'\n필터 통과 시도 수: old={len(to)}, new={len(tn)} (전체 17개 중)')
    print('\n' + '=' * 70)
    print('시도별 취약도 순위 변동 (new_rank 순)')
    print('=' * 70)
    print(m[['sido', 'old_rank', 'new_rank', 'rank_moved']].to_string(index=False))
    print(f'\n상위5 시도 old={list(so.sort_values("old_rank")["sido"][:5])}')
    print(f'상위5 시도 new={list(sn.sort_values("new_rank")["sido"][:5])}')
    m.to_csv(OUT_TBL / 'dedup_diff_sido_rank.csv', index=False, encoding='utf-8-sig')
    print(f'\n저장: {path}')
    print(f'저장: {OUT_TBL / "dedup_diff_sido_rank.csv"}')


if __name__ == '__main__':
    main()
