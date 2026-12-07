"""성별당 5,000개 선택. 화자당 최대 20개, 화자 기준 학습/평가 8:2 분리.
다운로드량을 줄이려고 row group(약 350개 발화 묶음)을 무작위 순서로 골라
그 안의 화자들을 채택한다. 화자는 row group 순서와 무관하게 섞여 있으므로 화자 표본은 무작위다."""
import glob, numpy as np, pandas as pd
SEED, PER_GENDER, CAP, TEST_FRAC = 0, 5000, 20, 0.2
rng = np.random.default_rng(SEED)
m = pd.concat(pd.read_csv(f, dtype={"spk_id": str}) for f in sorted(glob.glob("data/librittsp/meta_parts/*.csv")))
m.to_csv("data/librittsp/metadata_all_clean.csv", index=False)
groups = m[["file", "row_group"]].drop_duplicates().sample(frac=1, random_state=SEED).values.tolist()
chosen, used_spk, count = [], set(), {"M": 0, "F": 0}
for f, g in groups:
    if min(count.values()) >= PER_GENDER: break
    sub = m[(m.file == f) & (m.row_group == g)]
    for spk, d in sub.groupby("spk_id", sort=False):
        if spk in used_spk: continue
        gen = d.gender.iloc[0]
        if count[gen] >= PER_GENDER: continue
        take = d.sample(n=min(CAP, len(d), PER_GENDER - count[gen]), random_state=SEED)
        chosen.append(take); used_spk.add(spk); count[gen] += len(take)
sel = pd.concat(chosen, ignore_index=True)
# 화자 기준 분리 (성별마다 화자의 20%를 평가로)
split = {}
for gen, d in sel.groupby("gender"):
    spks = d.spk_id.unique(); rng.shuffle(spks)
    n_test = int(round(len(spks) * TEST_FRAC))
    for i, s in enumerate(spks): split[s] = "test" if i < n_test else "train"
sel["split"] = sel.spk_id.map(split)
sel.to_csv("data/librittsp/selected.csv", index=False)
print(sel.groupby(["gender", "split"]).agg(utts=("item_name", "size"), speakers=("spk_id", "nunique")))
print("row groups to download:", sel[["file", "row_group"]].drop_duplicates().shape[0], "/", len(groups))
