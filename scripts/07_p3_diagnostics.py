"""P3 어긋남의 원인 나누기.
(1) 추정 잡음: V를 다시 뽑아 c, A를 다시 추정했을 때 예측 증가분이 얼마나 흔들리나
(2) 모델 모양(라벨 없이 확인): 로짓 분포 — V의 실제 로짓 vs 변환한 T의 로짓
(3) 모델 모양(라벨 사용, 분석용): 성별별 c를 주면 예측이 실제에 얼마나 가까워지나"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
XV = np.load("features/V_mfcc.npy"); V = pd.read_csv("features/V_index.csv")
yT = (T.gender == "F").astype(int).values; yV = (V.gender == "F").astype(int).values
tr, te = (T.split == "train").values, (T.split == "test").values
Xtr, ytr, Xte, yte = XT[tr], yT[tr], XT[te], yT[te]
clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(Xtr, ytr)
w, b = clf.coef_[0], clf.intercept_[0]
ce = lambda X, y: float(np.mean(np.logaddexp(0, X @ w + b) - y * (X @ w + b)))
mu, sd = Xtr.mean(0), Xtr.std(0)
CE_te = ce(Xte, yte); actual = ce(XV, yV) - CE_te
def pred(XVs):
    c, A = XVs.mean(0) - mu, XVs.std(0) / sd
    return ce(mu + c + A * (Xte - mu), yte) - CE_te
R = {"actual": actual, "pred": pred(XV)}
rng = np.random.default_rng(0)
bp = [pred(XV[rng.integers(0, len(XV), len(XV))]) for _ in range(2000)]
R["pred_boot_95ci"] = [float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))]
# (2) 로짓 분포 비교 (라벨 불필요)
c, A = XV.mean(0) - mu, XV.std(0) / sd
zV = XV @ w + b; zP = (mu + c + A * (Xte - mu)) @ w + b
q = [5, 25, 50, 75, 95]
R["logit_V"] = dict(mean=float(zV.mean()), std=float(zV.std()), pct=np.percentile(zV, q).round(2).tolist())
R["logit_pred"] = dict(mean=float(zP.mean()), std=float(zP.std()), pct=np.percentile(zP, q).round(2).tolist())
# (3) 성별별 c, A (라벨 사용 — 분석용 상한)
Xg = Xte.copy()
for g in (0, 1):
    Tg, Vg = Xtr[ytr == g], XV[yV == g]
    m = yte == g
    Xg[m] = Vg.mean(0) + (Vg.std(0) / Tg.std(0)) * (Xte[m] - Tg.mean(0))
R["pred_per_gender"] = ce(Xg, yte) - CE_te
print(json.dumps(R, indent=1))
json.dump(R, open("results/p3_diagnostics.json", "w"), indent=1)
