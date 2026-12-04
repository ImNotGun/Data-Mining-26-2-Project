# Steam 게임 개인화 추천 시스템 (Steam Game Recommendation System)

## Overview

**Project Title** : Steam 게임 개인화 추천 시스템

**아주대학교 2026학년도 2학기 데이터마이닝 팀 프로젝트**

**웹서비스** : https://data-mining-26-2-project-steam-recommendation.streamlit.app/



## Team

| 이름 | 학번 |
|---|---|
| 최지예 | 202422077 |
| 오수언 | 202422054 |
| 송건 | 202020751 |



## Problem Summarize & How to Resolve

Steam은 게임 종류가 많아 사용자가 자신의 취향에 맞는 게임을 찾기 어렵다. 본 프로젝트는 **사용자의 게임 평가 이력 및 게임 태그·설명문**을 이용하여 개인화된 게임을 추천하고, 서로 다른 데이터마이닝 알고리즘의 성능을 비교한다. 또한 평가 이력이 없는 신규 사용자는 선호 게임 또는 태그를 직접 입력해 추천받을 수 있도록 웹서비스를 구현하였다.

실험에서 비교한 방법은 다음과 같다.

- **Popularity:** 긍정 리뷰 수 기반 비개인화 추천(Baseline)
- **K-means Clustering:** 사용자 취향 특성에 따른 군집 기반 추천
- **Apriori Association Rules:** 함께 긍정 평가된 게임의 연관규칙 기반 추천
- **Item-based Collaborative Filtering (Item-CF):** 사용자 평가 이력과 게임 간 유사도를 이용한 개인화 추천
- **Content-Based Filtering (CBF):** 게임 태그와 설명문을 TF-IDF로 표현한 콘텐츠 기반 추천
- **Hybrid:** Item-CF 후보를 K-means·Apriori·CBF 점수로 재정렬하는 방식

**선정된 기본 모델은 Item-CF**이다. 기존 Hybrid는 대규모 Validation에서 Item-CF보다 낮은 성능을 보였고, 경량 CF+CBF 모델은 일부 평균 지표를 개선했으나 Validation 대응표본 검정에서 명확한 개선을 확인하지 못했다. 신규 사용자용 게임/태그 입력 기능은 별도의 정량 Cold Start 검증을 완료한 기능이 아닌 데모이다.



## How to Use Web-Service

웹서비스: **https://data-mining-26-2-project-steam-recommendation.streamlit.app/**

| 추천 모드 | 입력 | 추천 방식 |
|---|---|---|
| 내가 좋아하는 게임으로 추천 | 좋아하는 게임 1~10개 | 선택 게임을 가상 긍정 이력으로 사용한 Item-CF 추천(모델 선택 가능) |
| 기존 데이터셋 사용자 체험 | 익명 사용자 인덱스(0부터 시작) | 학습 데이터의 기존 이력을 이용한 Item-CF / CF+CBF 비교 |
| 선호 태그만으로 추천 | 선호 태그 최대 8개 | 콘텐츠 특징 기반 추천(CBF) |

최종 추천 수는 **3·5·10·20개** 중 선택할 수 있으며 기본값은 **5개**다. 화면의 추천 점수는 **좋아할 확률이나 백분율이 아닌 모델의 상대적인 점수**이다. 추천은 학습된 **2,727개 게임** 내에서 수행되며 Steam 계정 로그인이나 새로운 게임의 실시간 등록 기능은 제공하지 않는다.



## Repository Layout

```text
Data-Mining-26-2-Project/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                            # Streamlit 추천 웹서비스
├── run_pipeline.py                   # 전체 학습·평가 파이프라인
├── tests_test_recommender.py         # 추천 로직 테스트
│
├── src/                              # 데이터 처리·모델·평가 구현
│   ├── __init__.py
│   ├── config.py
│   ├── preprocess.py
│   ├── data.py
│   ├── kmeans.py
│   ├── apriori.py
│   ├── models.py
│   ├── recommender.py
│   ├── coldstart.py
│   ├── metrics.py
│   └── plots.py
│
├── scripts/                          # 메타데이터 수집·실험·진단
│   ├── fetch_missing_tags.py
│   ├── make_synthetic_data.py
│   ├── export_streamlit_model.py
│   ├── diagnose_cf_bottleneck.py
│   ├── diagnose_reranking.py
│   ├── experiment_30k_baselines.py
│   ├── experiment_30k_candidates_light.py
│   ├── experiment_30k_cf_cbf_significance.py
│   ├── experiment_30k_full_grid.py  # 추가: 30K Grid Search/분리 평가
│   ├── experiment_candidate_sizes.py
│   ├── experiment_cf_cbf_candidates.py
│   ├── experiment_final_test_30k.py
│   ├── experiment_hybrid_weights.py
│   ├── experiment_large_normalization.py
│   └── experiment_paired_significance.py
│
├── data/
│   ├── raw/                          # Kaggle 원본 데이터(다운로드 후 생성)
│   └── supplement/
│       └── supplement_metadata.jsonl
│
├── models/
│   └── steam_demo/                   # 배포용 학습 모델·메타데이터
│       ├── cf_item_similarity_transposed.npz
│       ├── cf_user_weights.npz
│       ├── content_item_vectors.npz
│       ├── seen_train_val.npz
│       ├── games.json
│       ├── model_info.json
│       ├── metadata_fill.json
│       └── preprocessing_report.csv
│
└── results/                          # 16개 실험 결과 디렉터리
    ├── results_smoke/
    ├── results_diagnosis/
    ├── results_candidate_experiment/
    ├── results_cf_cbf_candidates/
    ├── results_rank_diagnosis/
    ├── results_weight_experiment/
    ├── results_significance/
    ├── results_norm_10k/
    ├── results_norm_30k/
    ├── results_baselines_30k/
    ├── results_candidates_light_30k/
    ├── results_cf_cbf_significance_30k/
    ├── results_final_test_30k/
    ├── validation_2k_params/
    ├── validation_30k_params/
    └── validation_full_grid/
        ├── experiment_config.json
        ├── grid_tuning.csv
        ├── grid_top18_ndcg.png
        ├── holdout_user_level.csv
        ├── summary.json
        ├── preprocessing_report.csv
        └── metadata_fill.json
```



## Data sources and acquisition

**원본 데이터:** [Kaggle — Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam) (`antonkozyriev/game-recommendations-on-steam`)

원본 데이터는 Git Repository에 포함하지 않았다. **최종 실험을 처음부터 재현하려면** Kaggle에서 다운로드하여 다음과 같이 배치한다.

```text
data/raw/
├── recommendations.csv
├── games.csv
├── users.csv
└── games_metadata.json
```

Kaggle CLI를 사용할 경우 프로젝트 루트에서 다음 명령을 실행한다(사전에 Kaggle 계정의 API 인증 필요).

```bash
python -m pip install kaggle
kaggle datasets download -d antonkozyriev/game-recommendations-on-steam -p data/raw --unzip
```

태그·설명이 비어 있던 일부 게임의 메타데이터는 저장소의 `data/supplement/supplement_metadata.jsonl`을 사용해 보완한다. **기존 결과 재현 시 보완 데이터를 새로 수집하지 말고 저장소의 파일을 그대로 사용**한다.

> **웹앱 실행만 할 경우 Kaggle 원본 데이터가 필요하지 않다.** `models/steam_demo/`에 사전 학습된 모델이 포함되어 있다.



## Environment/Setup

**Python 3.10 이상**이 필요하며, 개발에 사용한 버전은 **Python 3.12 계열**이다. 실험을 처음부터 수행하려면 충분한 RAM이 필요하다(전체 Steam 리뷰 파일을 처리하므로 **8GB 이상 권장**, 데이터 규모에 따라 추가 메모리가 필요할 수 있음).

### 1. 설치 — Windows PowerShell

```powershell
# 프로젝트 루트에서 실행
cd C:\path\to\Data-Mining-26-2-Project

# 가상환경 생성 및 활성화
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 라이브러리 설치
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`py -3.12`가 없으면 설치된 Python 3.10 이상 실행 파일로 가상환경을 만들 수 있다. PowerShell에서 가상환경 활성화가 제한되면 `.venv\Scripts\python.exe`를 직접 사용한다.

### 2. 웹서비스 로컬 실행 및 확인

```powershell
python tests_test_recommender.py
python -m streamlit run app.py
```

브라우저에서 **http://localhost:8501**에 접속한다. 배포 버전은 [Streamlit 웹사이트](https://data-mining-26-2-project-steam-recommendation.streamlit.app/)에서 바로 사용할 수 있다. `models/steam_demo/`의 모델 파일이 없으면 웹앱이 정상 동작하지 않는다.

## Preprocessing

전처리는 `src/preprocess.py`, 학습 데이터 구성은 `src/data.py`에서 수행한다. 상세 실행 옵션과 기본값은 `src/config.py` 및 아래 실험 스크립트를 기준으로 한다.

1. `recommendations.csv`의 사용자-게임 리뷰 및 추천 여부를 읽고, 분석 가능한 사용자와 게임을 필터링한다. 최종 30K 실험에서 사용한 기준은 **사용자별 긍정 리뷰 최소 10개**, **게임별 긍정 리뷰 최소 30개**, **사용자 샘플링 상한 30,000명**, **난수 시드 42**이다.
2. 긍정 리뷰를 추천 학습의 선호 신호로 사용하고, 게임 평가 여부는 이미 본 게임의 추천 제외에 활용한다.
3. 사용자별 평가 시점에 따라 **Train 64% / Validation 16% / Test 20%**로 순서대로 분할한다. 모델 선택은 Validation에서만 수행하며, 최종 Test 평가 시에는 Train+Validation을 합쳐 재학습한다.
4. 게임 태그·설명문은 `games_metadata.json`과 저장소의 `data/supplement/supplement_metadata.jsonl`을 통해 보완하여 CBF의 TF-IDF 특징을 만든다. 동일한 실험 결과를 재현하려면 보완 파일을 임의로 갱신하지 않는다.
5. 데이터가 희소하므로 사용자-게임 행렬 및 모델 가중치를 SciPy 희소행렬로 처리한다.

**한계:** 전체 기간의 사용자·게임 활동량으로 필터링한 뒤 시간순 분할하므로, 엄격한 미래 예측 환경과 비교하면 표본 선택 편향이 발생할 수 있다.



## Algorithms

| 방법 | 사용 데이터 및 핵심 계산 | 코드 위치 | 역할 |
|---|---|---|---|
| Popularity | 게임별 긍정 리뷰 빈도 | `src/models.py` | 비개인화 기준 모델 |
| K-means | 사용자 선호 벡터의 군집화 및 군집별 인기 게임 | `src/kmeans.py`, `src/models.py` | 군집 기반 추천 비교 |
| Apriori | 함께 긍정 평가한 게임의 빈발 항목집합·연관규칙 | `src/apriori.py`, `src/models.py` | 연관규칙 추천 비교 |
| **Item-CF** | 사용자-게임 이력과 게임 간 유사도 기반 점수 | `src/models.py` | **기본 개인화 추천 모델** |
| CBF | 게임 태그·설명문의 TF-IDF 콘텐츠 벡터 | `src/models.py` | 콘텐츠 및 신규 사용자 데모 추천 |
| Hybrid | Item-CF 후보 상위 100개를 다른 점수로 재정렬 | `src/models.py` | 복합 추천 방식 비교 |

최종 Validation에서 **Item-CF(n_neighborhoods = 100개)**를 기본 모델로 선정하였다. `CF+CBF 0.3`은 비교용 경량 Hybrid이며, 기존 Hybrid는 K-means·Apriori·CBF 가중치 각각 0.3인 설정을 포함한다. 가중치와 후보 크기의 변화에 따른 성능은 아래 결과 파일을 통해 확인한다.



## Experiment commands/configurations

모든 명령은 **프로젝트 루트**에서 실행한다. 아래는 **Windows PowerShell** 명령어이며, Bash에서는 줄 연결 문자 `` ` `` 대신 `\`를 사용한다. `--out-dir`는 새 폴더를 지정하여 기존에 저장된 결과를 보존하도록 했다.

### 1. 실행 순서

1. Kaggle 원본 데이터 파일 4개를 `data/raw/`에 배치한다.
2. Python 가상환경과 `requirements.txt`를 설치한다.
3. 10K·30K 정규화 비교를 실행한다(선택적 재현).
4. 30K Validation에서 개별 알고리즘 비교를 실행한다.
5. 후보 수·경량 Hybrid·Top-K 실험을 실행한다.
6. 5단계의 사용자별 결과를 이용해 통계 검증을 실행한다.
7. **확정한 Item-CF 설정을 변경하지 않고** Train+Validation 재학습 후 최종 Test를 실행한다.
8. 출력된 CSV를 아래 주요 결과 표와 대조한다.

### 2. 정규화 방식 비교 (10K / 30K)

```powershell
python scripts/experiment_large_normalization.py `
  --data-dir data/raw --max-users 10000 `
  --out-dir results/results_reproduce_norm_10k --bootstrap 2000

python scripts/experiment_large_normalization.py `
  --data-dir data/raw --max-users 30000 `
  --out-dir results/results_reproduce_norm_30k --bootstrap 2000
```

결과: `results_reproduce_norm_10k/normalization_comparison.csv`, `results_reproduce_norm_30k/normalization_comparison.csv`

### 3. 30K 알고리즘 Baseline 및 가중치 비교

```powershell
python scripts/experiment_30k_baselines.py `
  --data-dir data/raw --max-users 30000 `
  --out-dir results/results_reproduce_baselines_30k
```

결과: `results_reproduce_baselines_30k/baseline_validation.csv`, `weight_sensitivity_validation.csv`

### 4. 후보 수 100·200·300·500 및 경량 Hybrid 비교

```powershell
python scripts/experiment_30k_candidates_light.py `
  --data-dir data/raw --max-users 30000 `
  --candidate-sizes 100 200 300 500 `
  --out-dir results/results_reproduce_candidates_30k
```

결과: `results_reproduce_candidates_30k/candidate_sizes_validation.csv`, `light_hybrid_validation.csv`, `topk_validation.csv`, `user_level_validation.csv`

### 5. CF vs CF+CBF 대응표본 유의성 검증

> **이 단계는 8.4의 결과 파일을 입력으로 사용한다.** 원본 데이터를 다시 읽거나 추천 모델을 재학습하지 않는다.

```powershell
python scripts/experiment_30k_cf_cbf_significance.py `
  --results-dir results_reproduce_candidates_30k `
  --out-dir results/results_reproduce_significance_30k `
  --bootstrap 3000 --seed 42
```

결과: `results_reproduce_significance_30k/paired_comparison.csv` (Bootstrap 95% CI, Wilcoxon p-value, 개선·악화 사용자 수)

### 6. 30K Grid Search

사용자별 같은 30K Train을 이용해 학습하고, Validation 사용자 중 **6,000명**에서 NDCG@10 최대 설정을 선택한 뒤 **18,812명**에서 선택 모델과 동일한 이웃 수의 CF를 비교했다. Grid Search는 현재 배포 모델이나 기존 최종 Test 설정을 변경하지 않는다.
- 탐색 범위: K-means `k ∈ {2,4}`, Apriori `min_support ∈ {0.003,0.005}`, CF 이웃 `{100,200}`, 후보 수 `{100,200}`, CBF 가중치 `{0,0.1,0.3,0.5}`와 비교용 Hybrid 변형
- 평가: 동일 사용자별 Recall@10·NDCG@10, Bootstrap 95% CI(3,000회), Wilcoxon 대응 검정

```powershell
python scripts/experiment_30k_full_grid.py `
  --data-dir data/raw `
  --supplement data/supplement/supplement_metadata.jsonl `
  --out-dir results/validation_full_grid_reproduce `
  --max-users 30000 `
  --tune-users 6000 `
  --batch-size 64 `
  --bootstrap 3000
```

### 7. 기존 2K 설정과 30K 튜닝 설정의 직접 비교

동일한 30K Validation 데이터를 대상으로 다음 파라미터를 고정해 각각 비교한 기존 실험 결과를 저장했다.

| 조건 | `k` | `min_support` | CF 이웃 | 결과 폴더 |
|---|---:|---:|---:|---|
| A: 2K 탐색 설정 | 4 | 0.005 | 100 | `results/validation_2k_params/` |
| B: 30K 튜닝 설정 | 2 | 0.003 | 200 | `results/validation_30k_params/` |

실험 명령은 다음과 같다.

```powershell
python scripts/experiment_30k_candidates_light.py `
  --data-dir data/raw --max-users 30000 `
  --k 4 --min-support 0.005 --cf-neighbors 100 `
  --candidate-sizes 100 `
  --out-dir results/validation_2k_params_reproduce

python scripts/experiment_30k_candidates_light.py `
  --data-dir data/raw --max-users 30000 `
  --k 2 --min-support 0.003 --cf-neighbors 200 `
  --candidate-sizes 100 `
  --out-dir results/validation_30k_params_reproduce
```

### 8. 최종 Test 평가 — 핵심 결과 재현

Validation으로 선택한 **Item-CF(유사 게임 이웃 100개)**를 기본 모델로 고정하고, Train+Validation으로 재학습한 뒤 보관한 Test에서 평가한다. 비교 모델(Popularity, K-means, Apriori, CBF, 기존 Hybrid, CF+CBF 0.3)도 같은 Test에서 보고한다.

```powershell
python scripts/experiment_final_test_30k.py `
  --data-dir data/raw `
  --supplement data/supplement/supplement_metadata.jsonl `
  --max-users 30000 `
  --min-user-pos 10 `
  --min-item-pos 30 `
  --seed 42 `
  --out-dir results/results_reproduce_final_test_30k
```

- **주요 결과:** `results_reproduce_final_test_30k/final_test_metrics.csv`
- **데이터 규모:** `results_reproduce_final_test_30k/final_test_info.json`
- **실험 설정:** `results_reproduce_final_test_30k/experiment_info.json`, `config.json`
- **사용자별 평가:** `results_reproduce_final_test_30k/user_level_test.csv`

결과 확인:

```powershell
Import-Csv .\results_reproduce_final_test_30k\final_test_metrics.csv |
  Select-Object model, 'recall@5', 'recall@10', 'ndcg@10', 'recall@20', 'coverage@10' |
  Format-Table -AutoSize

Get-Content .\results_reproduce_final_test_30k\final_test_info.json
```



## Evaluation

- **Recall@K:** 사용자별 실제 긍정 평가 게임 가운데 추천 상위 K개에 포함된 비율
- **Precision@K:** 상위 K개 추천 중 실제 긍정 평가 게임의 비율
- **NDCG@K:** 상위 정답 게임에 더 높은 가중치를 부여하는 순위 평가 지표
- **Hit Rate@K:** 추천 상위 K개에 긍정 정답이 하나 이상 존재하는 사용자 비율
- **Coverage@K:** 전체 분석 게임 중 하나 이상의 사용자에게 추천된 게임의 비율
- **Candidate Recall:** 재정렬 이전의 후보 집합에 포함된 긍정 정답의 비율

주요 모델 비교 지표는 **Recall@10과 NDCG@10**이다. 모델 및 가중치 선택에는 Validation을 사용하고, **Test 결과를 확인한 뒤 모델을 재선정하지 않는다**. `results_final_test_30k/user_level_test.csv`에 사용자별 평가값을, `final_test_metrics.csv`에 요약 지표를 저장한다.



## Test Result

### 1. 최종 Test 데이터

| 항목 | 결과 |
|---|---:|
| 사용자 수 | 24,942명 |
| 게임 수 | 2,727개 |
| 전체 리뷰 | 531,725건 |
| 긍정 리뷰 | 468,094건 |
| 사용자-게임 상호작용 밀도 | 0.6882% |
| Train / Validation / Test 리뷰 | 339,638 / 86,276 / 105,811건 |
| Test 평가 대상 사용자 | 24,882명 |
| Test 긍정 정답 | 91,129개 |

### 2. 알고리즘별 최종 Test 성능

출처: `results_final_test_30k/final_test_metrics.csv` (저장소에 포함된 기존 실행 결과)

| 모델 | Recall@5 | Recall@10 | NDCG@10 | Recall@20 | Coverage@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.01573 | 0.02895 | 0.01941 | 0.05396 | 0.01063 |
| K-means | 0.02239 | 0.03684 | 0.02564 | 0.06177 | 0.03007 |
| Apriori | 0.02834 | 0.04436 | 0.03391 | 0.06961 | 0.03777 |
| **Item-CF (기본)** | **0.04957** | **0.07979** | **0.05881** | **0.12727** | **0.82105** |
| CBF | 0.02110 | 0.03581 | 0.02527 | 0.05925 | 0.81665 |
| 기존 Hybrid | 0.04736 | 0.07809 | 0.05668 | 0.12535 | 0.79905 |
| CF+CBF 0.3 | 0.04985 | **0.08110** | **0.05961** | **0.12812** | **0.86359** |

Item-CF는 단독 추천 알고리즘 중 Recall@10과 NDCG@10이 가장 높았다. CF+CBF 0.3은 최종 Test 평균값이 조금 더 높지만, 모델 선택에 사용한 **30K Validation에서 Recall@10의 차이는 약 +0.000396, Bootstrap 95% CI는 [−0.000537, +0.001395]**로 0을 포함하였다. 따라서 Test를 보고 모델을 변경하지 않고 **Item-CF를 기본 모델로 유지**하였다.

### 3. 핵심 비교 결과

| 실험 | 저장된 결과 | 주요 관찰 |
|---|---|---|
| 정규화(30K) | `results_norm_30k/normalization_comparison.csv` | Min-Max Recall@10 **0.09446** > Percentile **0.09214** |
| 개별 알고리즘(30K) | `results_baselines_30k/baseline_validation.csv` | Item-CF Recall@10 **0.09590** > 기존 Hybrid **0.09446** |
| 후보 수(30K) | `results_candidates_light_30k/candidate_sizes_validation.csv` | 후보 100→500개: Candidate Recall **0.3536→0.6824**, Hybrid Recall@10 **0.09446→0.09351** |
| 경량 Hybrid(30K) | `results_candidates_light_30k/light_hybrid_validation.csv` | CF+CBF 0.3 Recall@10 **0.09629**, CF 단독 **0.09590** |
| 통계 검증(30K) | `results_cf_cbf_significance_30k/paired_comparison.csv` | 작은 차이의 통계적 확실성 부족 |

**평가상의 한계:** 사용자·게임을 전체 리뷰 기간의 활동량으로 필터링한 후 시간순 분할하므로 표본 선택 편향 가능성이 있다. 또한 신규 사용자 선호 게임/태그 입력 방식은 웹앱에 구현되어 있으나, 이번 최종 Test 결과는 기존 사용자 이력 기반 추천 평가이며 별도의 Cold Start 정량 검증 결과는 아니다.



## References and external code

- **언어/서비스:** Python, Streamlit
- **데이터 처리·행렬:** NumPy, pandas, SciPy
- **텍스트 특징·평가:** scikit-learn (TF-IDF, 정규화, 군집 평가)
- **그래프:** Matplotlib
- **원본 데이터:** [Game Recommendations on Steam — Anton Kozyriev (Kaggle)](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam)
- **메타데이터 보완:** [SteamSpy API](https://steamspy.com/api.php), Steam Store API
- 외부 라이브러리 및 공식 문서: 
[Streamlit](https://docs.streamlit.io/), [NumPy](https://numpy.org/doc/stable/), [pandas](https://pandas.pydata.org/docs/), [SciPy](https://docs.scipy.org/doc/scipy/), [scikit-learn](https://scikit-learn.org/stable/), [Matplotlib](https://matplotlib.org/stable/).
- 관련 알고리즘의 기초 문헌: Sarwar et al., *Item-based Collaborative Filtering Recommendation Algorithms*, WWW 2001; Agrawal & Srikant, *Fast Algorithms for Mining Association Rules*, VLDB 1994; MacQueen, *Some Methods for Classification and Analysis of Multivariate Observations*, 1967.
- 측정 결과의 1차 근거: 저장소의 `results_norm_*/`, `results_baselines_30k/`, `results_candidates_light_30k/`, `results_cf_cbf_significance_30k/`, `results_final_test_30k/` 내 CSV·JSON 출력 파일.



## AI-use statement 

> 본 팀은 2026년 10월 29일부터 12월 3일까지 데이터마이닝 추천 시스템의 실험 설계, Python 코드 작성·수정 지원, 결과 해석, Streamlit 웹서비스 구현 및 보고서 작성을 위해 OpenAI의 ChatGPT를 사용하였다. 본 README 개정에 사용된 모델은 GPT-6이며, 이전 작업 전체의 개별 모델 버전은 확인 가능한 기록이 없어 임의로 특정하지 않았다. AI의 도움을 받은 부분은 실험 스크립트(`scripts/experiment_*.py`), `app.py`, `src/recommender.py`, `src/config.py`의 수정안과 보고서의 실험 방법·결과 분석·문서화 부분이다. 본 팀은 실험을 직접 실행하여 산출된 결과 파일과 지표를 검토하고, 대규모 재검증과 사용자별 통계 검정을 통해 초기 해석을 수정하였다. 제출한 코드·데이터 해석·보고서에 대한 책임은 본 팀에 있다.

