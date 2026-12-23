# 날씨로 한우 등급 예측하기

2026 날씨 빅데이터 콘테스트 입선작 분석 코드 (개인 참가).
더위가 한우 등급을 떨어뜨리는지 확인하려고 기상청 날씨 데이터와 한우 도축 데이터 약 240만 건을 합쳐 최종 등급 16개를 예측함.

## 결과

최종 제출 점수 Macro-F1 0.16. 등급이 16개라 아무렇게나 찍으면 0.063 정도.

| | 내 검증 점수 | 대회 점수 |
|---|---|---|
| 아빠 소 등급 정보 추가 | 0.1470 | |
| 할아버지, 할머니 소까지 추가 | 0.1506 | 0.15 |
| 등급별 가중치 조정 (최종) | 0.1576 | 0.16 |

## 하면서 제일 고생한 것

처음 검증 점수는 0.20. 확인해 보니 검증용 데이터에 있는 농장의 97.1%가 학습 데이터에도 들어 있었음. 실제 시험 데이터는 전부 처음 보는 농장이라 믿을 수 없는 점수였음.

같은 농장은 한쪽에만 들어가도록 다시 나눔. 점수는 0.15대로 떨어졌지만, 그 뒤로는 내 검증 점수와 대회 점수가 거의 같게 나옴.

농장 면적 데이터를 붙이다가 행이 중복된 것도 나중에 발견. 269만 행이 241만 행으로 줄었고, 이미 계산한 숫자들이 얼마나 바뀌는지 다시 확인함. (`44_dedup_diff_audit.py`)

## 더우면 정말 등급이 떨어질까

단순하게 비교하면 오히려 더웠던 쪽의 1++ 비율이 1.25%p 높음. 같은 농장, 같은 성별, 같은 출생연도, 같은 도축월끼리만 묶어서 다시 비교하니 0.35%p 낮은 것으로 뒤집힘. (`50_stratified_matching.py`)

날씨 차이보다 농장에 따른 차이가 더 큼. (`42_mgmt_gap.py`) 다만 사료나 송아지 품질처럼 데이터에 없는 것은 따지지 못했기 때문에, 날씨나 농장 관리가 원인이라고 단정할 수 없음.

## 실행

대회 데이터는 공개할 수 없어 코드만 올림. 데이터가 있으면 `data/hanwoo/`에 csv 5개를, 맨 위 폴더에 `test_hanwoo.csv`를 넣고 아래 순서대로 실행.

```bash
pip install -r requirements.txt

# 데이터 만들기
python src/contest/11_contest_eda.py
python src/contest/12_weather_features.py
python src/contest/13_cattle_features.py
python src/contest/18b_weather_for_test.py
python src/contest/25_lineage_features.py

# 학습
python src/contest/31_optuna_16class_gkf.py
python src/contest/32_lgbm_16class_gkf_pedigree.py --params-json output/tables/optuna_16class_gkf_best.json --tag pedigree_tuned --save-models

# 가중치 조정하고 제출 파일 만들기
python src/contest/35_threshold_gkf.py
python src/contest/34_predict_pedigree.py
```

`26`번은 농장이 섞인 처음 방식, `28`번은 농장을 나눈 방식. 둘을 비교하면 점수 차이 확인 가능.
중간에 비는 파일 번호는 제출에 안 쓴 실험을 뺀 것.

## 아쉬운 점

- 도축 전 최대 6개월 날씨만 반영. 한우는 보통 28~32개월을 키우므로 그 전 날씨의 영향은 빠져 있음.
- 폐사 데이터는 78.5%만 연결됨. 나머지는 빈 값으로 둠.
- 한 농가가 농장 번호를 여러 개 가진 경우는 구분하지 못함.
