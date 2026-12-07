"""MFCC 추출 (T와 V에 같은 설정).
- 8kHz (LibriTTS는 24kHz → 8kHz 리샘플링, 119는 원래 8kHz)
- MFCC 13개 (0번 계수 포함), 창 25ms(200샘플), 이동 10ms(80샘플), 멜 필터 40개
- 표본 하나 = 프레임들의 평균 13차원 벡터
  T: 발화 하나, V: 통화 하나 (그 통화의 신고자 구간 프레임을 모두 모아 평균)
이어서 실행 가능 (조각별로 ~/feat_cache에 저장 후 마지막에 합침)
사용법: python3 scripts/05_extract_mfcc.py [최대 초]"""
import os, sys, time, numpy as np, pandas as pd, soundfile as sf, librosa
from multiprocessing import Pool
SR, N_MFCC, N_FFT, HOP, N_MELS = 8000, 13, 200, 80, 40
CACHE = os.path.expanduser("~/feat_cache"); os.makedirs(CACHE, exist_ok=True)
DEADLINE = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 150)
CHUNK = 200

def frames(path):
    y, sr = sf.read(path, dtype="float32")
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)  # (13, 프레임)

def t_feat(item): return frames(f"data/librittsp/wav/{item}.wav").mean(axis=1)
def v_feat(seg_ids): return np.concatenate([frames(f"data/119/wav/{s}.wav") for s in seg_ids.split(";")], axis=1).mean(axis=1)

t = pd.read_csv("data/librittsp/selected.csv", dtype={"spk_id": str}); t = t[t.use].reset_index(drop=True)
v = pd.read_csv("data/119/calls.csv"); v = v[v.use].reset_index(drop=True)
jobs = [("T", i, t.item_name[i:i+CHUNK].tolist()) for i in range(0, len(t), CHUNK)] + \
       [("V", i, v.seg_ids[i:i+CHUNK].tolist()) for i in range(0, len(v), CHUNK)]
with Pool(4) as pool:
    for dom, i, xs in jobs:
        out = f"{CACHE}/{dom}_{i:05d}.npy"
        if os.path.exists(out): continue
        if time.time() > DEADLINE: break
        np.save(out, np.stack(pool.map(t_feat if dom == "T" else v_feat, xs)))
left = [j for j in jobs if not os.path.exists(f"{CACHE}/{j[0]}_{j[1]:05d}.npy")]
print(f"chunks left {len(left)}/{len(jobs)}")
if not left:
    XT = np.concatenate([np.load(f"{CACHE}/T_{i:05d}.npy") for i in range(0, len(t), CHUNK)])
    XV = np.concatenate([np.load(f"{CACHE}/V_{i:05d}.npy") for i in range(0, len(v), CHUNK)])
    np.save("features/T_mfcc.npy", XT); np.save("features/V_mfcc.npy", XV)
    t[["item_name", "spk_id", "gender", "split", "duration_s"]].to_csv("features/T_index.csv", index=False)
    v[["call_id", "gender", "sentiment", "urgency", "n_segments", "duration_s"]].to_csv("features/V_index.csv", index=False)
    print("saved", XT.shape, XV.shape)
