"""AI-Hub 119 신고 음성에서 신고자(speaker 1) 구간만 잘라 저장 (실제 도메인 V).
- 라벨 json의 gender는 신고자의 성별 (F0 표본 점검: 여성 신고자 중앙값 255Hz, 남성 152Hz)
- 제외: 접수요원(speaker 0)과 시간이 겹치는 구간, [개인정보] 등 가려진 구간
- 원본 8kHz 모노 그대로 저장. 이어서 실행 가능 (통화별 완료 표시)
사용법: python3 scripts/04_extract_119_callers.py <응급 데이터셋 경로> [최대 초]"""
import os, sys, json, time, numpy as np, pandas as pd, soundfile as sf
SRC_ROOT = sys.argv[1]
DEADLINE = time.time() + float(sys.argv[2] if len(sys.argv) > 2 else 150)
OUT, DONE = "data/119/wav", "data/119/.done_calls"
os.makedirs(OUT, exist_ok=True); os.makedirs(DONE, exist_ok=True)
SETS = [("Training", "Training/1.원천데이터/TS_서울_구급", "Training/2.라벨링데이터/TL_서울_구급"),
        ("Validation", "Validation/1.원천데이터/VS_서울_구급", "Validation/2.라벨링데이터/VL_서울_구급")]
n_new = 0
for aihub_split, src, lab in SETS:
    for f in sorted(os.listdir(f"{SRC_ROOT}/{src}")):
        key = f[:-4]
        if os.path.exists(f"{DONE}/{key}.csv") or not os.path.exists(f"{SRC_ROOT}/{lab}/{key}.json"): continue
        if time.time() > DEADLINE: break
        d = json.load(open(f"{SRC_ROOT}/{lab}/{key}.json"))
        y, sr = sf.read(f"{SRC_ROOT}/{src}/{f}", dtype="int16")
        ops = [(u["startAt"], u["endAt"]) for u in d["utterances"] if u["speaker"] == 0]
        rows = []
        for i, u in enumerate(d["utterances"]):
            if u["speaker"] != 1: continue
            s, e = u["startAt"], u["endAt"]
            masked = "[" in u["text"]
            overlap = any(s < oe and os_ < e for os_, oe in ops)
            keep = not masked and not overlap and e > s
            seg_id = f"{key}_{i:03d}"
            if keep: sf.write(f"{OUT}/{seg_id}.wav", y[int(s*sr/1000):int(e*sr/1000)], sr)
            rows.append(dict(seg_id=seg_id, call_id=key, gender=d.get("gender"), sentiment=d.get("sentiment"),
                             urgency=d.get("urgencyLevel"), aihub_split=aihub_split, start_ms=s, end_ms=e,
                             duration_s=(e-s)/1000, masked=masked, overlaps_operator=overlap, kept=keep))
        pd.DataFrame(rows).to_csv(f"{DONE}/{key}.csv", index=False)
        n_new += 1
left = sum(1 for _, src, lab in SETS for f in os.listdir(f"{SRC_ROOT}/{src}")
           if os.path.exists(f"{SRC_ROOT}/{lab}/{f[:-4]}.json") and not os.path.exists(f"{DONE}/{f[:-4]}.csv"))
print(f"this run {n_new} calls, remaining {left}")
if left == 0:
    import glob
    segs = pd.concat(pd.read_csv(p) for p in sorted(glob.glob(f"{DONE}/*.csv")))
    segs.to_csv("data/119/segments_all.csv", index=False)
    segs[segs.kept].drop(columns="kept").to_csv("data/119/segments.csv", index=False)
    print("written segments.csv")
