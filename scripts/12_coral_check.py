"""CORAL(공분산 전체 정렬) 예측이 우연인지 확인.
1) 성별별로 로짓 이동, 폭, 교차 엔트로피가 실제와 맞는가 (라벨은 채점에만)
2) V를 다시 뽑아도(부트스트랩) 예측이 실제 근처에 머무는가
3) 정렬로 쓰면(V를 T 쪽으로 되돌리기) 교차 엔트로피가 얼마나 회복되는가"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
XV = np.load("features/V_mfcc.npy"); V = pd.read_csv("features/V_index.csv")
yT = (T.gender == "F").astype(int).values; yV = (V.gender == "F").astype(int).values
tr, te = (T.split == "train").values, (T.split == "test").values
Xtr, ytr, Xte, yte = XT[tr], yT[tr], XT[te], yT[te]
clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(Xtr, ytr)
w, b = clf.coef_[0], clf.intercept_[0]
loss = lambda z, y: np.logaddexp(0, z) - y * z
ce = lambda X, y: float(np.mean(loss(X @ w + b, y)))
mu, CT = Xtr.mean(0), np.cov(Xtr.T)
def msqrt(C, inv=False):
    e, U = np.linalg.eigh(C); e = np.clip(e, 1e-9, None)
    return U @ np.diag(e ** (-0.5 if inv else 0.5)) @ U.T
def coral(XVs):
    M = msqrt(np.cov(XVs.T)) @ msqrt(CT, inv=True)
    return XVs.mean(0) + (Xte - mu) @ M.T, M
CE_te = ce(Xte, yte); actual = ce(XV, yV) - CE_te
XP, M = coral(XV)
zT, zP, zV = Xte @ w + b, XP @ w + b, XV @ w + b
R = {"actual": actual, "pred": ce(XP, yte) - CE_te}
for g, n in [(0, "male"), (1, "female")]:
    t, p, v = zT[yte == g], zP[yte == g], zV[yV == g]
    R[n] = dict(shift_pred=round(p.mean() - t.mean(), 3), shift_act=round(v.mean() - t.mean(), 3),
                width_pred=round(p.std() / t.std(), 3), width_act=round(v.std() / t.std(), 3),
                ce_pred=round(float(loss(p, g).mean()), 3), ce_act=round(float(loss(v, g).mean()), 3))
rng = np.random.default_rng(0)
bp = [ce(coral(XV[rng.integers(0, len(XV), len(XV))])[0], yte) - CE_te for _ in range(500)]
R["pred_boot_95ci"] = [round(float(np.percentile(bp, 2.5)), 3), round(float(np.percentile(bp, 97.5)), 3)]
# 정렬로 사용: V -> T (CORAL 역변환), 중심화와 비교
Minv = msqrt(CT) @ msqrt(np.cov(XV.T), inv=True)
XVa = mu + (XV - XV.mean(0)) @ Minv.T
pred = (XVa @ w + b) > 0
R["align_coral"] = dict(ce=round(ce(XVa, yV), 3), acc=round(float(np.mean(pred == yV)), 3),
                        acc_M=round(float(np.mean(pred[yV == 0] == 0)), 3), acc_F=round(float(np.mean(pred[yV == 1] == 1)), 3))
print(json.dumps(R, indent=1)); json.dump(R, open("results/coral_check.json", "w"), indent=1)
