"""LibriTTS-P(clean 계열) 메타데이터만 내려받기 (오디오 제외).
샌드박스 호출 시간 제한 때문에 파일별로 저장하고, 다시 실행하면 이어서 진행한다."""
import os, sys, time, pandas as pd, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from concurrent.futures import ThreadPoolExecutor, as_completed
REPO = "datasets/pengine/Libritts_p_dataset_20260129/data"
OUT = "data/librittsp/meta_parts"; os.makedirs(OUT, exist_ok=True)
DEADLINE = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 150)
fs = HfFileSystem()
files = sorted(f for f in fs.ls(REPO, detail=False)
               if f.split("/")[-1].startswith(("train.clean", "dev.clean")))
todo = [f for f in files if not os.path.exists(f"{OUT}/{f.split('/')[-1]}.csv")]
COLS = ["item_name", "spk_id", "gender"]
def one(path):
    if time.time() > DEADLINE: return None
    name = path.split("/")[-1]
    pf = pq.ParquetFile(fs.open(path))
    dfs = []
    for g in range(pf.metadata.num_row_groups):
        d = pf.read_row_group(g, columns=COLS).to_pandas()
        d["file"] = name; d["row_group"] = g; d["row_in_group"] = range(len(d))
        dfs.append(d)
    pd.concat(dfs).to_csv(f"{OUT}/{name}.csv.tmp", index=False)
    os.replace(f"{OUT}/{name}.csv.tmp", f"{OUT}/{name}.csv")
    return name
with ThreadPoolExecutor(12) as ex:
    for fut in as_completed([ex.submit(one, f) for f in todo]): pass
left = [f for f in files if not os.path.exists(f"{OUT}/{f.split('/')[-1]}.csv")]
print(f"{len(files)-len(left)}/{len(files)} files done")
