"""라벨 없이 교차 엔트로피 증가를 더 잘 예측하는 방법 탐색 (V의 라벨은 채점에만 사용).
A. 하나의 c, A (P3)                       B. 하나의 c + 공분산 전체 정렬 (CORAL)
C. 로짓 중앙값으로 두 무리               D. 로짓 1차원에 가우시안 2개 (남녀 비율 가정 없음)
E. 중심화한 V를 모델로 판정해 두 무리    F. E에서 시작해 무리를 반복해서 다시 나누기 (대각 가우시안 혼합)"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
XV = np.load("features/V_mfcc.npy"); V = pd.read_csv("features/V_index.csv")
yT = (T.gender == "F").astype(int).values; yV = (V.gender == "F").astype(int).values
tr, te = (T.split == "train").values, (T.split == "test").values
Xtr, ytr, Xte, yte = XT[tr], yT[tr], XT[te], yT[te]
clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(Xtr, ytr)
w, b = clf.coef_[0], clf.intercept_[0]
ce = lambda X, y: float(np.mean(np.logaddexp(0, X @ w + b) - y * (X @ w + b)))
CE_te = ce(Xte, yte); actual = ce(XV, yV) - CE_te
mu, sd = Xtr.mean(0), Xtr.std(0)
def per_group(groupV):
    Xg = Xte.copy()
    for g in (0, 1):
        Tg, Vg, m = Xtr[ytr == g], XV[groupV == g], yte == g
        Xg[m] = Vg.mean(0) + (Vg.std(0) / Tg.std(0)) * (Xte[m] - Tg.mean(0))
    return ce(Xg, yte) - CE_te
def msqrt(C, inv=False):
    e, U = np.linalg.eigh(C); e = np.clip(e, 1e-9, None)
    return U @ np.diag(e ** (-0.5 if inv else 0.5)) @ U.T
R = {"actual": actual}
def rec(name, pred, groups=None):
    R[name] = dict(pred=round(pred, 3), rel_error=round(abs(pred - actual) / actual, 3))
    if groups is not None: R[name]["group_acc_vs_true_gender"] = round(float(np.mean(groups == yV)), 3)
zV = XV @ w + b
rec("A_single_c_A", ce(mu + (XV.mean(0) - mu) + (XV.std(0) / sd) * (Xte - mu), yte) - CE_te)
M = msqrt(np.cov(XV.T)) @ msqrt(np.cov(Xtr.T), inv=True)
rec("B_single_coral", ce(XV.mean(0) + (Xte - mu) @ M.T, yte) - CE_te)
gC = (zV > np.median(zV)).astype(int); rec("C_logit_median", per_group(gC), gC)
g1 = GaussianMixture(2, random_state=0, n_init=10).fit(zV[:, None]); l = g1.predict(zV[:, None])
gD = (l != int(np.argmin(g1.means_.ravel()))).astype(int); rec("D_logit_gmm", per_group(gD), gD)
zc = (XV - XV.mean(0) + mu) @ w + b; gE = (zc > 0).astype(int); rec("E_centered_classify", per_group(gE), gE)
gm = GaussianMixture(2, covariance_type="diag", random_state=0,
                     means_init=[XV[gE == 0].mean(0), XV[gE == 1].mean(0)]).fit(XV)
lab = gm.predict(XV); gF = (lab == 1).astype(int) if XV[lab == 1] @ w is not None and (zV[lab == 1].mean() > zV[lab == 0].mean()) else (lab == 0).astype(int)
rec("F_em_from_E", per_group(gF), gF)
rec("oracle_true_labels", per_group(yV), yV)
print(json.dumps(R, indent=1)); json.dump(R, open("results/labelfree_more.json", "w"), indent=1)
