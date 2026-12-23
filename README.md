# 날씨로 한우 등급 예측하기

2026 날씨 빅데이터 콘테스트에 혼자 나가서 입선한 분석 코드입니다.
더위가 한우 등급을 떨어뜨리는지 궁금해서, 기상청 날씨 데이터와 한우 도축 데이터 약 240만 건을 합쳐 최종 등급 16개를 예측했습니다.

## 결과

최종 제출 점수는 Macro-F1 0.16입니다. 등급이 16개라 아무렇게나 찍으면 0.063 정도 나옵니다.

| | 내 검증 점수 | 대회 점수 |
|---|---|---|
| 아빠 소 등급 정보 추가 | 0.1470 | |
| 할아버지, 할머니 소까지 추가 | 0.1506 | 0.15 |
| 등급별 가중치 조정 (최종) | 0.1576 | 0.16 |

## 하면서 제일 고생한 것

처음에는 검증 점수가 0.20까지 나왔습니다. 그런데 확인해 보니 검증용 데이터에 있는 농장의 97.1%가 학습 데이터에도 들어 있었습니다. 실제 시험 데이터는 전부 처음 보는 농장이라 이 점수는 믿을 수 없었습니다.

그래서 같은 농장은 한쪽에만 들어가도록 다시 나눴습니다. 점수는 0.15대로 떨어졌지만, 그 뒤로는 제 검증 점수와 대회 점수가 거의 같게 나왔습니다.

농장 면적 데이터를 붙이다가 행이 중복된 것도 나중에 발견했습니다. 269만 행이 241만 행으로 줄었고, 이미 계산한 숫자들이 얼마나 바뀌는지 다시 확인했습니다. (`44_dedup_diff_audit.py`)

## 더우면 정말 등급이 떨어질까

단순하게 비교하면 오히려 더웠던 쪽의 1++ 비율이 1.25%p 높게 나옵니다. 이상해서 같은 농장, 같은 성별, 같은 출생연도, 같은 도축월끼리만 묶어서 다시 비교했더니 0.35%p 낮은 것으로 뒤집혔습니다. (`50_stratified_matching.py`)

날씨 차이보다는 농장에 따른 차이가 더 컸습니다. (`42_mgmt_gap.py`) 다만 사료나 송아지 품질처럼 데이터에 없는 것은 따지지 못했기 때문에, 날씨나 농장 관리가 원인이라고까지 말할 수는 없습니다.

## 실행

대회에서 받은 데이터는 공개할 수 없어서 코드만 올렸습니다. 데이터가 있으면 `data/hanwoo/`에 csv 5개를, 맨 위 폴더에 `test_hanwoo.csv`를 넣고 아래 순서대로 돌리면 됩니다.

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

`26`번은 농장이 섞인 처음 방식, `28`번은 농장을 나눈 방식입니다. 둘을 비교하면 점수 차이를 볼 수 있습니다.
파일 번호가 중간중간 비는 건 제출에 안 쓴 실험을 뺐기 때문입니다.

## 아쉬운 점

- 도축 전 최대 6개월 날씨만 봤습니다. 한우는 보통 28~32개월을 키우니까 그 전 날씨의 영향은 빠져 있습니다.
- 폐사 데이터는 78.5%만 연결돼서 나머지는 빈 값으로 뒀습니다.
- 한 농가가 농장 번호를 여러 개 가진 경우는 구분하지 못했습니다.
