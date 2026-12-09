# 신용카드 부정사용 탐지 (Credit Card Fraud Detection)

코멘토 주관 **빅데이터분석 부트캠프**(2026.06 – 2026.08) 개인 과제입니다.

> 사기 거래가 1%도 안 돼서(Train 0.58%, Test 0.39%), 모든 거래를 "정상"이라고 답해도 정확도가 99%가 넘습니다.
> 그래서 정확도 대신 **재현율(Recall)과 오탐지율(FPR)** 을 목표로 정했습니다.

## 결과 (Test, holdout)

| 지표 | 목표 | 결과 |
|---|---|---|
| 재현율 (Recall) | 80% 이상 | **77.6%** (사기 2,145건 중 1,665건 탐지) |
| 오탐지율 (FPR) | 5% 미만 | **0.21%** (정상 553,574건 중 1,178건) |
| 정밀도 (Precision) | - | 58.6% |
| PR-AUC | 높을수록 좋음 | 0.694 |

- 최종 모델: **Random Forest + SMOTE**, threshold 0.939
- threshold는 Validation 데이터에서 정했고, Test에는 그대로 적용했습니다.
- 재현율 목표(80%)에는 조금 못 미쳤습니다.

![PR 곡선 비교](ppt_assets/pr_curve_lr_rf_lgbm.png)

## 진행 과정

1. **문제 정의**: 분실 카드가 재발급 뒤에도 몇 달 동안 쓰였다는 뉴스에서 시작했습니다.
   처음에는 위치(집과 가맹점 사이 거리)로 탐지하려고 했습니다.
2. **EDA**: 거리(`distance_km`)는 사기 여부와 상관이 거의 없었습니다(0.0004).
   대신 **거래 금액, 야간 거래, 업종** 에서 차이가 컸습니다.
   - 사기 거래의 87%가 야간(22시~06시)에 일어났습니다.
   - 온라인 쇼핑(`shopping_net`)의 사기 비율은 1.76%로, 평균(0.58%)의 3배였습니다.
3. **1차 모델 (로지스틱 회귀)**: 재현율 80%와 오탐지율 5%를 함께 맞추는 threshold가 없었습니다.
4. **개선**
   - 보조 피처(소액 거래 뒤 고액 거래)를 넣었지만 개선이 거의 없어서 뺐습니다.
   - 불균형 처리(SMOTE, class_weight, 둘 다)를 비교했습니다. 차이가 거의 없었습니다.
   - **모델을 랜덤 포레스트로 바꾸자** 오탐지율이 4.98% → 0.22%로 크게 줄었습니다.
   - threshold를 0.5에서 0.939로 올려 오탐지를 더 줄였습니다.
5. **추가 비교**: LightGBM은 PR-AUC가 조금 높았지만(0.822), 재현율과 오탐지율은 비슷해서 랜덤 포레스트를 유지했습니다.

**배운 점**: 성능을 올린 것은 증강 방식이 아니라 모델 교체였습니다.

## 데이터

[Kaggle – Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (CC0)

- 약 185만 건의 **합성(가상) 거래 데이터**입니다. 이름, 카드 번호, 주소는 실제 사람의 정보가 아닙니다.
- `fraudTrain.csv`(Train 70%, Validation 30%로 나눔)와 `fraudTest.csv`(Test)를 씁니다.
- 파일이 커서(약 500MB) 이 저장소에는 넣지 않았습니다.

| 데이터 | 건수 | 사기 비율 |
|---|---|---|
| Train | 907,672 | 0.58% |
| Validation | 389,003 | 0.58% |
| Test | 555,719 | 0.39% |

## 실행 방법

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Kaggle에서 `fraudTrain.csv`와 `fraudTest.csv`를 받아 이 폴더에 넣고, 노트북을 차례로 실행합니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `01_eda.ipynb` | 금액·시간대·업종별 사기 비율 |
| `02_modeling_baseline.ipynb` | 1차 모델 (로지스틱 회귀) |
| `03_modeling_final.ipynb` | 피처 검토, 불균형 처리 비교, 랜덤 포레스트, Test 평가, LightGBM·SVM 비교 |
| `_imbalance_compare.csv`, `_ablation_small_then_large.csv` | `03` 노트북이 읽는 사전 계산 결과 |
| `ppt_assets/` | 그래프와 비교표 |
| `docs/` | 과제정의서, EDA 보고서, 1차 모델링 보고서, 최종 보고서 (PDF) |

## 한계와 다음 단계

- 재현율 77.6%: 사기 거래 5건 중 1건은 놓칩니다. 운영하려면 모니터링이 필요합니다.
- 오탐지율이 0.21%여도, 거래가 많으면 오탐지 건수는 커집니다.
- 다음에 해 볼 것:
  - threshold를 "승인 / 추가 인증 / 보류" 3구간으로 나누기
  - 카드별 직전 거래 패턴 피처 만들기
