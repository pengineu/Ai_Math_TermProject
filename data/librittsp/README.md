# LibriTTS-P 표본 (훈련 도메인 T)

- 출처: huggingface.co/datasets/pengine/Libritts_p_dataset_20260129 (clean 계열: train.clean.100, train.clean.360, dev.clean)
- 성별당 5,000개, 화자당 최대 20개, 무작위 시드 0
- 화자 기준 학습/평가 분리 (성별마다 화자의 20%를 평가로)
- 오디오: wav/<item_name>.wav, 24kHz 원본 그대로 (리샘플링 전)

| 성별 | 분할 | 발화 | 화자 | 시간 |
|---|---|---|---|---|
| F | train | 4,004 | 210 | 6.57h |
| F | test | 996 | 53 | 1.65h |
| M | train | 3,984 | 222 | 6.96h |
| M | test | 1,016 | 55 | 1.95h |

## 파일
- selected.csv: 선택된 발화 목록 (item_name, spk_id, gender, split, duration_s 등)
- metadata_all_clean.csv: clean 계열 전체 메타데이터 (153,593 발화, 화자 1,183명)
- meta_parts/: 위 메타데이터의 파일별 조각 (02 스크립트 입력)

## 다시 만들기
scripts/01_fetch_metadata.py → 02_select_samples.py → 03_download_audio.py
(03은 이어받기가 되므로 끊기면 다시 실행)

## 참고
- 길이 필터 없음 (발화 길이 차이도 도메인 차이의 일부로 봄)
- use 열: 최종 사용 표본. 성별마다 학습 4,000 + 평가 1,000 (화자 기준 분리로 생긴 차이는
  부족한 쪽에 같은 화자들의 발화를 20개 상한 안에서 20개 더 받아 채우고, 남는 쪽은 무작위로 제외)
