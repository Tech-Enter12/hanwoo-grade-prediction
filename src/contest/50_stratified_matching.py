"""
50. 층화 매칭(관측 쌍둥이 설계) — '더운 해에 등급이 올랐다' 역설의 교란 분리 검증

문제:
  단순 비교에서 기상 스트레스(csi_90d)가 높은 쪽의 1++ 비율이 오히려 높게 나온다.

설계:
  기상은 (관측소 x 날짜) 단위로 배정되므로 '같은 농장·같은 시점' 쌍둥이는
  처치 변이가 0이 되어 비교가 성립하지 않는다.
  따라서 변이를 '언제 비육됐는가'에서 끌어온다.

    층(stratum) = FARM_UNIQUE_NO x JUDGE_SEX x 출생연도 x 도축월
    처치        = 같은 도축월 기준 csi_90d 중앙값 초과 여부(= 그 시기 치고 더웠는가)
    비교        = 층 내부에서만 hot vs cool의 1++ 비율 차 -> 층 크기 가중 평균

  농장 고정 -> 사양관리 교란 제거 / 도축월 고정 -> 계절·출하시기 교란 제거
  남는 변이 = 연도 간 날씨 충격.

한계:
  관측 안 되는 교란(사료 배합 변경, 그 해 입식 송아지 품질, 시황 따른 출하 조절)은
  여전히 남는다. 따라서 본 결과는 인과효과 추정이 아니라
  "관측 가능한 교란을 제거하고도 남는 연관"까지만 주장한다.

출력: output/tables/stratified_matching.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'hanwoo'
PROCESSED = ROOT / 'data' / 'processed'
OUT_TBL = ROOT / 'output' / 'tables'
OUT_TBL.mkdir(parents=True, exist_ok=True)

CFG = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))['matching']
MIN_STRATUM = CFG['min_stratum_size']
TREAT_COL = CFG['treatment_col']

# 통제 사다리 — 위에서 아래로 갈수록 교란을 더 많이 제거한다
LADDER = [
    ('통제 없음',                  []),
    ('+ 도축월',                   ['abatt_month']),
    ('+ 도축월·성별·출생연도',      ['abatt_month', 'JUDGE_SEX', 'birth_year']),
    ('+ 농장 (쌍둥이 설계)',        ['abatt_month', 'JUDGE_SEX', 'birth_year', 'FARM_UNIQUE_NO']),
]


def load() -> pd.DataFrame:
    """원본 train(농장ID 보유) + weather_lag(기상)을 CATTLE_NO로 결합."""
    tr = pd.read_csv(
        DATA / 'hanwoo_train.csv',
        usecols=['CATTLE_NO', 'FARM_UNIQUE_NO', 'JUDGE_SEX', 'BIRTH_YMD',
                 'ABATT_DATE', 'LAST_GRADE'],
        encoding='utf-8-sig',
    )
    wl = pd.read_parquet(PROCESSED / 'weather_lag.parquet',
                         columns=['CATTLE_NO', TREAT_COL])
    df = tr.merge(wl, on='CATTLE_NO', how='inner')

    df['is_1pp'] = df['LAST_GRADE'].astype(str).str.startswith('1++').astype('int8')
    abatt = pd.to_datetime(df['ABATT_DATE'], errors='coerce')
    df['abatt_month'] = abatt.dt.month
    df['birth_year'] = (df['BIRTH_YMD'] // 10000).astype('Int64')

    df = df.dropna(subset=[TREAT_COL, 'abatt_month', 'birth_year', 'FARM_UNIQUE_NO'])
    df = df[np.isfinite(df[TREAT_COL])]

    # 처치: 같은 도축월 안에서의 상대적 더위(= 그 시기 치고 더웠는가)
    med = df.groupby('abatt_month')[TREAT_COL].transform('median')
    df['hot'] = (df[TREAT_COL] > med).astype('int8')
    return df


def stratified_effect(df: pd.DataFrame, keys: list[str]) -> dict:
    """층 내부 hot-cool 1++ 비율 차를 층 크기로 가중 평균."""
    if not keys:
        hot = df.loc[df['hot'] == 1, 'is_1pp'].mean()
        cool = df.loc[df['hot'] == 0, 'is_1pp'].mean()
        return {'effect_pp': (hot - cool) * 100, 'se_pp': np.nan,
                'n_used': len(df), 'n_strata': 1, 'coverage': 1.0}

    g = df.groupby(keys + ['hot'])['is_1pp'].agg(['sum', 'size'])
    w = g.unstack('hot')
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    need = ['sum_0', 'sum_1', 'size_0', 'size_1']
    if not all(c in w.columns for c in need):
        return {'effect_pp': np.nan, 'se_pp': np.nan,
                'n_used': 0, 'n_strata': 0, 'coverage': 0.0}

    # hot/cool 양쪽이 모두 존재하는 층만 = 비교가 성립하는 층
    w = w.dropna(subset=need)
    w = w[(w['size_0'] + w['size_1']) >= MIN_STRATUM]
    if len(w) == 0:
        return {'effect_pp': np.nan, 'se_pp': np.nan,
                'n_used': 0, 'n_strata': 0, 'coverage': 0.0}

    p1 = w['sum_1'] / w['size_1']
    p0 = w['sum_0'] / w['size_0']
    diff = p1 - p0
    wt = w['size_0'] + w['size_1']

    eff = float(np.average(diff, weights=wt))
    # 층별 분산을 가중 합산한 표준오차(층 간 독립 가정)
    var_s = p1 * (1 - p1) / w['size_1'] + p0 * (1 - p0) / w['size_0']
    se = float(np.sqrt((wt ** 2 * var_s).sum()) / wt.sum())

    n_used = int(wt.sum())
    return {'effect_pp': eff * 100, 'se_pp': se * 100,
            'n_used': n_used, 'n_strata': int(len(w)),
            'coverage': n_used / len(df)}


def main():
    print('=' * 64)
    print('층화 매칭(관측 쌍둥이 설계) — 기상 역설의 교란 분리')
    print('=' * 64)

    df = load()
    print(f'  결합 {len(df):,}두 | 농장 {df["FARM_UNIQUE_NO"].nunique():,}개 '
          f'| 1++ 비율 {df["is_1pp"].mean():.4f}')
    print(f'  처치(hot) 비율 {df["hot"].mean():.4f} | 층 최소크기 {MIN_STRATUM}두')
    print()

    rows = []
    for label, keys in LADDER:
        r = stratified_effect(df, keys)
        r['control'] = label
        r['keys'] = '+'.join(keys) if keys else '(none)'
        rows.append(r)
        se = '' if np.isnan(r['se_pp']) else f' ± {r["se_pp"]:.3f}'
        print(f'  {label:<24} 효과 {r["effect_pp"]:+.3f}%p{se}'
              f'  | 층 {r["n_strata"]:>7,}개  표본 {r["n_used"]:>9,}두'
              f'  (원표본의 {r["coverage"]*100:.1f}%)')

    out = pd.DataFrame(rows)[
        ['control', 'keys', 'effect_pp', 'se_pp', 'n_strata', 'n_used', 'coverage']]
    out.to_csv(OUT_TBL / 'stratified_matching.csv', index=False,
               encoding='utf-8-sig')
    print()
    print(f'  저장: {OUT_TBL / "stratified_matching.csv"}')


if __name__ == '__main__':
    main()
