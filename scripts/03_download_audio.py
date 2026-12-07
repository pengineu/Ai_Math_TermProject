"""선택된 발화의 오디오만 내려받아 wav로 저장.
parquet 전체(약 40GB) 대신 필요한 row group의 audio·item_name 열 구간만 HTTP Range로 받는다.
받은 바이트는 이어받기가 되므로, 실행이 중간에 끊겨도 다시 실행하면 이어서 진행한다.
사용법: python3 scripts/03_download_audio.py [이번 실행 최대 초] [발화 목록 csv]"""
import os, sys, time, threading, requests, pandas as pd, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfFileSystem
BASE = "https://huggingface.co/datasets/pengine/Libritts_p_dataset_20260129/resolve/main/data/"
ROOT = "data/librittsp"; WAV, CACHE, DONE = f"{ROOT}/wav", os.path.expanduser("~/lt_cache"), f"{ROOT}/.done_groups"
LIST = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/selected.csv"
if LIST != f"{ROOT}/selected.csv": DONE += "_" + os.path.basename(LIST)[:-4]
for d in (WAV, CACHE, DONE): os.makedirs(d, exist_ok=True)
DEADLINE = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 150)
sel = pd.read_csv(LIST, dtype={"spk_id": str})
fs = HfFileSystem()
_meta, _lock = {}, threading.Lock()

def meta(f):  # parquet 꼬리(footer) 정보와 파일 크기 (파일당 한 번, 캐시)
    with _lock:
        if f not in _meta:
            pf = pq.ParquetFile(fs.open("datasets/pengine/Libritts_p_dataset_20260129/data/" + f))
            _meta[f] = (pf.metadata, fs.size("datasets/pengine/Libritts_p_dataset_20260129/data/" + f))
        return _meta[f]

def ranges(md, g):  # row group g에서 audio, item_name 열이 차지하는 바이트 구간
    rg, out = md.row_group(g), []
    for i in range(rg.num_columns):
        c = rg.column(i)
        if c.path_in_schema.split(".")[0] in ("audio", "item_name"):
            start = c.dictionary_page_offset if c.has_dictionary_page and c.dictionary_page_offset else c.data_page_offset
            out.append((start, c.total_compressed_size))
    return out

def fetch(f, start, size):  # 이어받기 가능한 구간 다운로드. 완료되면 True
    path = f"{CACHE}/{f}_{start}"
    have = os.path.getsize(path) if os.path.exists(path) else 0
    while have < size:
        if time.time() > DEADLINE: return False
        try:
            r = requests.get(BASE + f, headers={"Range": f"bytes={start+have}-{start+size-1}"}, stream=True, timeout=30)
            with open(path, "ab") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk); have += len(chunk)
                    if time.time() > DEADLINE: return False
        except requests.RequestException:
            time.sleep(1)
    return True

def one(f, g, items):
    md, fsize = meta(f)
    rs = ranges(md, g)
    if not all(fetch(f, s, n) for s, n in rs): return 0
    # footer + 받은 구간만 채운 희소(sparse) 파일을 만들어 그 row group만 읽는다
    tmp = f"{CACHE}/{f}_{g}.sparse"
    tail = requests.get(BASE + f, headers={"Range": f"bytes={fsize - 8 - md.serialized_size}-{fsize-1}"}, timeout=30).content
    with open(tmp, "wb") as fh:
        fh.truncate(fsize)
        for s, n in rs:
            fh.seek(s); fh.write(open(f"{CACHE}/{f}_{s}", "rb").read())
        fh.seek(fsize - len(tail)); fh.write(tail)
    t = pq.ParquetFile(tmp).read_row_group(g, columns=["audio", "item_name"]).to_pandas()
    for _, r in t[t.item_name.isin(items)].iterrows():
        with open(f"{WAV}/{r.item_name}.wav", "wb") as fh: fh.write(r.audio["bytes"])
    for s, _ in rs: os.remove(f"{CACHE}/{f}_{s}")
    os.remove(tmp); open(f"{DONE}/{f}_{g}", "w").close()
    return 1

todo = [(f, int(g), set(d.item_name)) for (f, g), d in sel.groupby(["file", "row_group"])
        if not os.path.exists(f"{DONE}/{f}_{g}")]
with ThreadPoolExecutor(4) as ex:
    n = sum(ex.map(lambda x: one(*x), todo))
print(f"this run {n} row groups, remaining {len(todo)-n}, wav files {len(os.listdir(WAV))}")
