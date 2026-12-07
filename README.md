# 분포가 다른 데이터에서의 교차 엔트로피

AI를 위한 수학 텀프로젝트 · 202502204 이신재

주제: Probability and Information Theory (교차 엔트로피), PCA (중심화, 표준화)

정제된 낭독 음성(LibriTTS-P)으로 학습한 성별 분류 모델(로지스틱 회귀, MFCC 13차원)을 실제 119 신고 통화 음성(AI-Hub)에 적용했을 때 교차 엔트로피가 얼마나 커지는지 예측하고 확인한 코드입니다. 실제 데이터가 훈련 데이터보다 밀림 `c`만큼 밀리고 퍼짐 `a`배로 퍼졌다고 보고 유도했습니다.

## 예측과 결과

| | 예측 (계획서) | 결과 | 판정 |
|---|---|---|---|
| P1 | 밀림만 줄 때 ½wᵀ(μ여 − μ남)의 0.9배에서 남성 정확도 > 50%, 1.1배에서 < 50% | 0.9배 56.0%, 1.1배 44.4% (50%가 되는 배수 0.978) | 일치 |
| P2 | 중심화 후 정확도 차이 1%p 이내, CE_T < CE < ln 2 | 차이 0.15%p, 0.209 < 0.272 < 0.693 | 일치 |
| P3 | 라벨 없이 추정한 c, a로 계산한 증가분이 실제와 5% 이내 | 예측 1.87, 실제 2.15 (오차 13%) | 불일치 |

P3이 어긋난 원인은 남녀가 서로 다르게 이동한 것이었습니다(성별별 c, a로 다시 예측하면 오차 3%, 단 라벨 필요). 계수 사이의 관계까지 맞추는 공분산 정렬(CORAL)로 고쳐 예측하면, 라벨 없이 증가분을 2.16(오차 0.5%)으로 예측할 수 있었습니다.

## 폴더 구성

```
scripts/     실행 스크립트 (00–13)
features/    T의 MFCC 특징 (T_mfcc.npy, T_index.csv)
results/     실험 결과(json, csv)와 보고서 그림(pdf, png)
data/librittsp/selected.csv   사용한 LibriTTS-P 발화 목록 (use 열이 최종 표본)
run_experiments.sh            실험 단계 전체 실행
requirements.txt
```

119 신고 음성과 그 특징(`data/119/`, `features/V_*`)은 AI-Hub 이용 약관상 저장소에 넣지 않았습니다.

## 실행 방법

Python 3.10에서 실행했고, 모든 무작위 추출의 시드는 0입니다. 모든 스크립트는 저장소 최상위 폴더에서 실행합니다.

```
pip install -r requirements.txt
```

### 1. 데이터 준비 (한 번만)

- 훈련 데이터(T): LibriTTS-P. 01–03이 Hugging Face에서 필요한 부분만 받습니다.
- 실제 데이터(V): AI-Hub 119 신고 음성(서울, 구급)을 직접 내려받아 둡니다.

| 순서 | 스크립트 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `01_fetch_metadata.py` | LibriTTS-P(clean 계열) 메타데이터 받기 | `data/librittsp/meta_parts/` |
| 2 | `02_select_samples.py` | 성별당 5,000개 선택, 화자당 최대 20개, 화자 기준 학습/평가 분할 | `data/librittsp/selected.csv` |
| 3 | `03_download_audio.py` | 선택한 발화의 오디오만 받기 (끊기면 다시 실행하면 이어받음) | `data/librittsp/wav/` |
| 4 | `04_extract_119_callers.py <응급 데이터셋 경로>` | 119에서 신고자 구간만 잘라내기 (접수요원과 겹친 구간, 가려진 구간 제외) | `data/119/wav/`, `data/119/calls.csv` |

최종 표본은 `selected.csv`와 `calls.csv`의 `use` 열입니다 (T 학습 4,000 + 평가 1,000, V 803건, 성별당).

### 2. 실험

```
./run_experiments.sh
```

또는 하나씩 실행합니다.

| 스크립트 | 보고서 위치 | 하는 일 | 결과 |
|---|---|---|---|
| `00_small_example.py` | 2.2 작은 예제, 부록 A | 점 4개 예제의 손실과 교차 엔트로피 | 화면 출력 |
| `05_extract_mfcc.py` | 2.3 실험 설정 | 8kHz 맞춤, MFCC 13개 → 표본별 시간 평균 | `features/` |
| `06_experiments.py` | 2.4, 2.5 (P1, P2, P3), 표 1–4 | 모델 학습, 인공 데이터 실험, 실제 데이터 예측, 중심화·표준화 | `results/results.json`, `P1_*.csv`, `P2_*.csv` |
| `07_p3_diagnostics.py` | 2.6, 부록 F | 부트스트랩, 로짓 분포 비교, 성별별 c, a 예측 | `results/p3_diagnostics.json` |
| `08_fig_p2.py`, `09_fig_p3.py` | (작업용 그림) | 학습 데이터 바탕의 P2, P3 그림 | `results/fig_P2.png`, `fig_P3.png` |
| `10_labelfree_groups.py`, `11_labelfree_more.py` | 부록 G | 라벨 없는 예측 방법 비교 | `results/labelfree_*.json` |
| `12_coral_check.py` | 2.6, 표 5, 부록 G | 공분산 정렬 확인 (성별별 재현, 부트스트랩, 정렬로 사용) | `results/coral_check.json` |
| `13_report_figures.py` | 그림 1–4 | 보고서 그림 (평가 데이터 바탕) | `results/fig_2_2.pdf`, `fig_3_1.pdf`, `fig_A_coral.pdf`, `fig_A_p1.pdf` |

## 주요 수치가 나온 곳

| 내용 | 값 | 파일 |
|---|---|---|
| 기준 모델 (T 평가) | 교차 엔트로피 0.209, 정확도 92.4% | `results.json` → `model.T_test` |
| P1 | r = 0.9 / 1.1에서 남성 정확도 56.0% / 44.4% | `results.json` → `P1.test` |
| P2 | 중심화 후 0.272 (정확도 92.25%), 표준화 후 0.207 | `results.json` → `P2.test` |
| P3 | 실제 증가분 2.15, 예측 1.87 | `results.json` → `P3` |
| 실제 데이터 중심화 / 표준화 | 0.447 (증가분의 89% 회복) / 0.492 | `results.json` → `P3` |
| 성별별 c, a (라벨 사용) | 2.22 (오차 3%) | `p3_diagnostics.json` |
| 공분산 정렬 (라벨 없음) | 2.16 (오차 0.5%), 부트스트랩 2.10–2.24 | `coral_check.json` |

## 참고

- 실제 데이터의 성별 라벨은 예측에 쓰지 않았습니다. 남녀 수를 맞출 때와, 채점·원인 분석(07, 10–12의 비교)에만 사용했습니다.
- `05_extract_mfcc.py`는 중간 결과를 `~/feat_cache`에 나누어 저장하며, 인자는 한 번 실행에 쓸 최대 시간(초)입니다.
