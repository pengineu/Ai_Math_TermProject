# 분포가 다른 데이터에서의 교차 엔트로피 — 코드 정리

202502204 이신재 · AI를 위한 수학 텀프로젝트

## 1. 준비

```
pip install -r requirements.txt
```

Python 3.10에서 실행했다. 모든 무작위 추출의 시드는 0이다.

데이터는 저장소에 포함하지 않는다(AI-Hub 이용 약관상 재배포 불가).

- 훈련 데이터(T): LibriTTS-P — huggingface.co/datasets/pengine/Libritts_p_dataset_20260129 (01–03이 자동으로 받음)
- 실제 데이터(V): AI-Hub 119 신고 음성(서울, 구급) — 직접 내려받아 `응급 데이터셋/` 폴더에 둔다

## 2. 실행 순서

모든 스크립트는 프로젝트 폴더에서 실행한다.

### 데이터 준비 (한 번만)

| 순서 | 스크립트 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `01_fetch_metadata.py` | LibriTTS-P(clean 계열) 메타데이터만 받기 | `data/librittsp/meta_parts/` |
| 2 | `02_select_samples.py` | 성별당 5,000개 선택, 화자당 최대 20개, 화자 기준 학습/평가 8:2 | `data/librittsp/selected.csv` |
| 3 | `03_download_audio.py` | 선택한 발화의 오디오만 받기(끊기면 다시 실행하면 이어받음) | `data/librittsp/wav/` |
| 4 | `04_extract_119_callers.py "<응급 데이터셋 경로>"` | 119에서 신고자 구간만 잘라내기(접수요원과 겹친 구간, 가려진 구간 제외) | `data/119/wav/`, `data/119/calls.csv` |

남녀 수 맞추기: `selected.csv`와 `calls.csv`의 `use` 열이 최종 사용 표본이다(T 학습 4,000 + 평가 1,000 / V 803건, 성별당).

### 실험

```
./run_experiments.sh
```

또는 아래 순서로 하나씩 실행한다.

| 스크립트 | 보고서 위치 | 하는 일 | 결과 |
|---|---|---|---|
| `00_small_example.py` | 2.1 작은 예제, 부록 A | 점 4개 예제의 손실과 교차 엔트로피 | 화면 출력 |
| `05_extract_mfcc.py` | 2.2 실험 설정 | 8kHz 맞춤, MFCC 13개 → 표본별 시간 평균 | `features/` |
| `06_experiments.py` | P1, P2, P3 | 로지스틱 회귀 학습, 인공 데이터(P1, P2), 실제 데이터(P3), 중심화·표준화 | `results/results.json`, `P1_*.csv`, `P2_*.csv` |
| `07_p3_diagnostics.py` | 2.6 어긋난 지점 | 추정 잡음 확인(부트스트랩), 로짓 분포 비교, 성별별 c·a 예측 | `results/p3_diagnostics.json` |
| `08_fig_p2.py` | Fig 2-2 | a에 따른 중심화 후 교차 엔트로피 | `results/fig_P2.png` |
| `09_fig_p3.py` | Fig 3-1 | 성별별 로짓 분포(원래 / 하나의 c·a 예측 / 실제) | `results/fig_P3.png` |
| `10_labelfree_groups.py` | 2.6, 부록 | 라벨 없이 두 무리로 나누어 예측(로짓 중앙값, 군집화) | `results/labelfree_groups.json` |
| `11_labelfree_more.py` | 2.6, 부록 | 라벨 없는 방법 비교(공분산 정렬 포함) | `results/labelfree_more.json` |
| `12_coral_check.py` | 2.6 | 공분산 정렬 확인(성별별 재현, 부트스트랩, 정렬로 사용) | `results/coral_check.json` |

## 3. 주요 결과와 나온 곳

| 내용 | 값 | 파일 |
|---|---|---|
| 기준 모델 (T 평가) | 교차 엔트로피 0.209, 정확도 92.4% | `results.json` → `model.T_test` |
| P1: r = 0.9 / 1.1 남성 정확도 (평가 바탕) | 56.0% / 44.4%, 50%가 되는 r = 0.978 | `results.json` → `P1.test` |
| P2: 중심화 / 표준화 후 (평가 바탕) | 0.272 (정확도 92.25%) / 0.207 | `results.json` → `P2.test` |
| P3: 실제 / 예측 증가분 | 2.15 / 1.87 (오차 13%) | `results.json` → `P3` |
| 실제 데이터 중심화 / 표준화 | 0.447 (89% 회복) / 0.492 | `results.json` → `P3.V_centered`, `V_standardized` |
| 성별별 c·a 예측 (라벨 사용) | 2.22 (오차 3%) | `p3_diagnostics.json` |
| 공분산 정렬 예측 (라벨 없음) | 2.16 (오차 0.5%), 부트스트랩 2.10–2.24 | `coral_check.json` |

## 4. 참고

- 실제 데이터(V)의 성별 라벨은 예측에 쓰지 않았다. 채점과 원인 분석(07, 09, 10–12의 비교)에만 사용했다.
- `05_extract_mfcc.py`는 중간 결과를 `~/feat_cache`에 나누어 저장하며, 인자는 한 번 실행에 쓸 최대 시간(초)이다.
- `08_fig_p2.py`의 그림은 T 학습 데이터 바탕이다(본문 결과는 평가 데이터 바탕).
