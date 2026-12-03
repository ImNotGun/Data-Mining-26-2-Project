# Steam 게임 개인화 추천 시스템 (Steam Game Recommendation System)

**아주대학교 2026학년도 2학기 데이터마이닝 팀 프로젝트**

**웹서비스:** https://data-mining-26-2-project-steam-recommendation.streamlit.app/

## 1. 팀원

| 이름 | 학번 |
|---|---|
| 최지예 | 202422077 |
| 오수언 | 202422054 |
| 송건 | 202020751 |

## 2. 문제 요약 및 해결 방법

Steam은 게임 종류가 많아 사용자가 자신의 취향에 맞는 게임을 찾기 어렵다. 본 프로젝트는 **사용자의 게임 평가 이력 및 게임 태그·설명문**을 이용하여 개인화된 게임을 추천하고, 서로 다른 데이터마이닝 알고리즘의 성능을 비교한다. 또한 평가 이력이 없는 신규 사용자는 선호 게임 또는 태그를 직접 입력해 추천받을 수 있도록 웹서비스를 구현하였다.

실험에서 비교한 방법은 다음과 같다.

- **Popularity:** 긍정 리뷰 수 기반 비개인화 추천(Baseline)
- **K-means Clustering:** 사용자 취향 특성에 따른 군집 기반 추천
- **Apriori Association Rules:** 함께 긍정 평가된 게임의 연관규칙 기반 추천
- **Item-based Collaborative Filtering (Item-CF):** 사용자 평가 이력과 게임 간 유사도를 이용한 개인화 추천
- **Content-Based Filtering (CBF):** 게임 태그와 설명문을 TF-IDF로 표현한 콘텐츠 기반 추천
- **Hybrid:** Item-CF 후보를 K-means·Apriori·CBF 점수로 재정렬하는 방식

**선정된 기본 모델은 Item-CF**이다. 기존 Hybrid는 대규모 Validation에서 Item-CF보다 낮은 성능을 보였고, 경량 CF+CBF 모델은 일부 평균 지표를 개선했으나 Validation 대응표본 검정에서 명확한 개선을 확인하지 못했다. 신규 사용자용 게임/태그 입력 기능은 별도의 정량 Cold Start 검증을 완료한 기능이 아닌 데모이다.

### 웹서비스 이용 방법

웹서비스: **https://data-mining-26-2-project-steam-recommendation.streamlit.app/**

| 추천 모드 | 입력 | 추천 방식 |
|---|---|---|
| 내가 좋아하는 게임으로 추천 | 좋아하는 게임 1~10개 | 선택 게임을 가상 긍정 이력으로 사용한 Item-CF 추천(모델 선택 가능) |
| 기존 데이터셋 사용자 체험 | 익명 사용자 인덱스(0부터 시작) | 학습 데이터의 기존 이력을 이용한 Item-CF / CF+CBF 비교 |
| 선호 태그만으로 추천 | 선호 태그 최대 8개 | 콘텐츠 특징 기반 추천(CBF) |

최종 추천 수는 **3·5·10·20개** 중 선택할 수 있으며 기본값은 **5개**다. 화면의 추천 점수는 **좋아할 확률이나 백분율이 아닌 모델의 상대적인 점수**이다. 추천은 학습된 **2,727개 게임** 내에서 수행되며 Steam 계정 로그인이나 새로운 게임의 실시간 등록 기능은 제공하지 않는다.

## 3. Repository 구조

```text
Data-Mining-26-2-Project/
├── README.md
├── requirements.txt              # Python 의존성
├── app.py                        # Streamlit 웹앱
├── run_pipeline.py               # 전체 연구 파이프라인: 전처리·튜닝·평가·시각화
├── colab_run.ipynb               # Google Colab에서 기존 연구 파이프라인 실행
├── tests_test_recommender.py     # 저장된 모델의 추천 동작 테스트
├── src/
│   ├── config.py                 # 재현용 설정, seed, 웹앱 기본 모델
│   ├── preprocess.py             # 원본 리뷰 전처리 및 시간순 데이터 분할
│   ├── data.py                   # 사용자-게임 희소행렬과 데이터 통계
│   ├── kmeans.py                 # K-means 사용자 군집
│   ├── apriori.py                # Apriori 빈발항목집합·연관규칙
│   ├── models.py                 # Popularity, CF, CBF, Hybrid 등 추천 모델
│   ├── recommender.py            # 저장된 모델 로드 및 웹앱 추천 계산
│   ├── coldstart.py              # Cold Start 관련 보조 코드
│   ├── metrics.py                # Precision, Recall, NDCG, Hit, Coverage
│   └── plots.py                  # 성능 비교 그래프 생성
├── scripts/
│   ├── experiment_large_normalization.py       # 10K/30K 정규화 비교
│   ├── experiment_30k_baselines.py             # 30K 알고리즘별 Validation 비교
│   ├── experiment_30k_candidates_light.py     # 후보 수·가중치·Top-K 비교
│   ├── experiment_30k_cf_cbf_significance.py   # 대응표본 통계 검증
│   ├── experiment_final_test_30k.py            # 최종 Test 평가
│   ├── export_streamlit_model.py               # 웹앱용 학습 모델 저장
│   ├── fetch_missing_tags.py                  # 누락 게임 메타데이터 수집 도구
│   └── make_synthetic_data.py                 # 실행 확인용 합성 데이터 생성
├── data/
│   ├── raw/                     # Kaggle 원본 데이터(저장소 미포함)
│   └── supplement/
│       └── supplement_metadata.jsonl  # 보완 메타데이터(저장소 포함)
├── models/steam_demo/           # Train+Validation으로 학습된 웹앱용 모델
│   ├── cf_user_weights.npz
│   ├── cf_item_similarity_transposed.npz
│   ├── seen_train_val.npz
│   ├── content_item_vectors.npz
│   ├── games.json
│   └── model_info.json
├── results_baselines_30k/       # Validation 알고리즘 비교
├── results_norm_10k/            # 정규화 10K 실험
├── results_norm_30k/            # 정규화 30K 실험
├── results_candidates_light_30k/ # 후보 수 및 경량 Hybrid 실험
├── results_cf_cbf_significance_30k/ # 통계 검증
└── results_final_test_30k/      # 최종 Test 지표 및 사용자별 결과
```

*위 트리는 주요 파일과 폴더만 정리했으며, 저장소에는 기타 진단·실험 결과도 포함되어 있다.*

## 4. 데이터 접근 방법 (Data Access)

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

## 5. Environment Setup

**Python 3.10 이상**이 필요하며, 개발에 사용한 버전은 **Python 3.12 계열**이다. 실험을 처음부터 수행하려면 충분한 RAM이 필요하다(전체 Steam 리뷰 파일을 처리하므로 **8GB 이상 권장**, 데이터 규모에 따라 추가 메모리가 필요할 수 있음).

### 5.1 설치 — Windows PowerShell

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

### 5.2 웹서비스 로컬 실행 및 확인

```powershell
python tests_test_recommender.py
python -m streamlit run app.py
```

브라우저에서 **http://localhost:8501**에 접속한다. 배포 버전은 [Streamlit 웹사이트](https://data-mining-26-2-project-steam-recommendation.streamlit.app/)에서 바로 사용할 수 있다. `models/steam_demo/`의 모델 파일이 없으면 웹앱이 정상 동작하지 않는다.

## 6. 주요 결과 재현 — 정확한 실행 순서 및 Commands

모든 명령은 **프로젝트 루트**에서 실행한다. 아래는 **Windows PowerShell** 명령어이며, Bash에서는 줄 연결 문자 `` ` `` 대신 `\`를 사용한다. `--out-dir`는 새 폴더를 지정하여 기존에 저장된 결과를 보존하도록 했다.

### 6.1 실행 순서

1. **4절**에 따라 Kaggle 원본 데이터 파일 4개를 `data/raw/`에 배치한다.
2. **5절**에 따라 Python 가상환경과 `requirements.txt`를 설치한다.
3. 10K·30K 정규화 비교를 실행한다(선택적 재현).
4. 30K Validation에서 개별 알고리즘 비교를 실행한다.
5. 후보 수·경량 Hybrid·Top-K 실험을 실행한다.
6. 5단계의 사용자별 결과를 이용해 통계 검증을 실행한다.
7. **확정한 Item-CF 설정을 변경하지 않고** Train+Validation 재학습 후 최종 Test를 실행한다.
8. 출력된 CSV를 아래 주요 결과 표와 대조한다.

### 6.2 정규화 방식 비교 (10K / 30K)

```powershell
python scripts/experiment_large_normalization.py `
  --data-dir data/raw --max-users 10000 `
  --out-dir results_reproduce_norm_10k --bootstrap 2000

python scripts/experiment_large_normalization.py `
  --data-dir data/raw --max-users 30000 `
  --out-dir results_reproduce_norm_30k --bootstrap 2000
```

결과: `results_reproduce_norm_10k/normalization_comparison.csv`, `results_reproduce_norm_30k/normalization_comparison.csv`

### 6.3 30K 알고리즘 Baseline 및 가중치 비교

```powershell
python scripts/experiment_30k_baselines.py `
  --data-dir data/raw --max-users 30000 `
  --out-dir results_reproduce_baselines_30k
```

결과: `results_reproduce_baselines_30k/baseline_validation.csv`, `weight_sensitivity_validation.csv`

### 6.4 후보 수 100·200·300·500 및 경량 Hybrid 비교

```powershell
python scripts/experiment_30k_candidates_light.py `
  --data-dir data/raw --max-users 30000 `
  --candidate-sizes 100 200 300 500 `
  --out-dir results_reproduce_candidates_30k
```

결과: `results_reproduce_candidates_30k/candidate_sizes_validation.csv`, `light_hybrid_validation.csv`, `topk_validation.csv`, `user_level_validation.csv`

### 6.5 CF vs CF+CBF 대응표본 유의성 검증

> **이 단계는 6.4의 결과 파일을 입력으로 사용한다.** 원본 데이터를 다시 읽거나 추천 모델을 재학습하지 않는다.

```powershell
python scripts/experiment_30k_cf_cbf_significance.py `
  --results-dir results_reproduce_candidates_30k `
  --out-dir results_reproduce_significance_30k `
  --bootstrap 3000 --seed 42
```

결과: `results_reproduce_significance_30k/paired_comparison.csv` (Bootstrap 95% CI, Wilcoxon p-value, 개선·악화 사용자 수)

### 6.6 최종 Test 평가 — 핵심 결과 재현

Validation으로 선택한 **Item-CF(유사 게임 이웃 100개)**를 기본 모델로 고정하고, Train+Validation으로 재학습한 뒤 보관한 Test에서 평가한다. 비교 모델(Popularity, K-means, Apriori, CBF, 기존 Hybrid, CF+CBF 0.3)도 같은 Test에서 보고한다.

```powershell
python scripts/experiment_final_test_30k.py `
  --data-dir data/raw `
  --supplement data/supplement/supplement_metadata.jsonl `
  --max-users 30000 `
  --min-user-pos 10 `
  --min-item-pos 30 `
  --seed 42 `
  --out-dir results_reproduce_final_test_30k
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

### 6.7 Google Colab Notebook (별도 기존 연구 파이프라인)

`colab_run.ipynb`는 **기존 v3 `run_pipeline.py`의 연구 실험을 실행하는 노트북**으로, 위 6.2~6.6의 30K 고정 실험 전체를 자동 실행하는 노트북은 아니다.

실행 순서: **런타임 확인 → Google Drive 연결 → Repository 코드 준비(업로드/Clone 중 하나) → Kaggle API 토큰 등록 → 데이터 다운로드 → 패키지 설치 → 보완 메타데이터 준비 → 빠른 검증(선택) → `run_pipeline.py` 본 실험 → 결과 표·그림 확인**. 노트북 7-1단계는 과거 v3의 메타데이터 수집 절차이므로, 현재 Repository의 `data/supplement/supplement_metadata.jsonl`을 사용하는 경우 **새 API 수집을 생략하고 기존 파일을 이용**한다. ZIP 업로드 셀에 작성된 예시 폴더명 `steam-recsys`는 실제 압축 구조에 맞춰 조정해야 한다.

## 7. 주요 실험 결과

### 7.1 최종 Test 데이터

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

### 7.2 알고리즘별 최종 Test 성능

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

### 7.3 핵심 비교 결과

| 실험 | 저장된 결과 | 주요 관찰 |
|---|---|---|
| 정규화(30K) | `results_norm_30k/normalization_comparison.csv` | Min-Max Recall@10 **0.09446** > Percentile **0.09214** |
| 개별 알고리즘(30K) | `results_baselines_30k/baseline_validation.csv` | Item-CF Recall@10 **0.09590** > 기존 Hybrid **0.09446** |
| 후보 수(30K) | `results_candidates_light_30k/candidate_sizes_validation.csv` | 후보 100→500개: Candidate Recall **0.3536→0.6824**, Hybrid Recall@10 **0.09446→0.09351** |
| 경량 Hybrid(30K) | `results_candidates_light_30k/light_hybrid_validation.csv` | CF+CBF 0.3 Recall@10 **0.09629**, CF 단독 **0.09590** |
| 통계 검증(30K) | `results_cf_cbf_significance_30k/paired_comparison.csv` | 작은 차이의 통계적 확실성 부족 |

**평가상의 한계:** 사용자·게임을 전체 리뷰 기간의 활동량으로 필터링한 후 시간순 분할하므로 표본 선택 편향 가능성이 있다. 또한 신규 사용자 선호 게임/태그 입력 방식은 웹앱에 구현되어 있으나, 이번 최종 Test 결과는 기존 사용자 이력 기반 추천 평가이며 별도의 Cold Start 정량 검증 결과는 아니다.

## 사용 기술 및 자료 출처

- **언어/서비스:** Python, Streamlit
- **데이터 처리·행렬:** NumPy, pandas, SciPy
- **텍스트 특징·평가:** scikit-learn (TF-IDF, 정규화, 군집 평가)
- **그래프:** Matplotlib
- **원본 데이터:** [Game Recommendations on Steam — Anton Kozyriev (Kaggle)](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam)
- **메타데이터 보완:** [SteamSpy API](https://steamspy.com/api.php), Steam Store API

알고리즘 비교 및 최종 성능 수치는 이 저장소에 포함된 `results_*` 결과 파일을 근거로 한다. AI 보조 도구를 이용한 개발 내역은 팀의 제출 규정에 따라 실제 사용 범위와 검증 절차를 확인한 뒤 최종 보고서에 기재한다.
