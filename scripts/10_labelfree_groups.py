"""라벨 없이 성별별 c, A를 추정할 수 있나?
119(V)는 라벨을 쓰지 않고 두 무리로 나눈 뒤, 무리별 c, A로 예측한다. (T는 원래 라벨이 있으므로 사용)
방법 1: 모델 로짓의 중앙값으로 나누기 (남녀 반반 가정; 로짓이 낮은 쪽 = 남성 쪽)
방법 2: V 특징에 가우시안 혼합(2개 무리)을 맞추고, 평균 로짓이 낮은 무리 = 남성 쪽"""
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
def predict(groupV):   # groupV: V의 무리 (0 = 남성 쪽, 1 = 여성 쪽), 라벨 아님
    Xg = Xte.copy()
    for g in (0, 1):
        Tg, Vg, m = Xtr[ytr == g], XV[groupV == g], yte == g
        Xg[m] = Vg.mean(0) + (Vg.std(0) / Tg.std(0)) * (Xte[m] - Tg.mean(0))
    return ce(Xg, yte) - CE_te
zV = XV @ w + b
R = {"actual": actual}
g1 = (zV > np.median(zV)).astype(int)
R["median_split"] = dict(pred=predict(g1), group_matches_true_gender=float(np.mean(g1 == yV)))
Z = (XV - XV.mean(0)) / XV.std(0)
gm = GaussianMixture(2, covariance_type="full", n_init=5, random_state=0).fit(Z)
lab = gm.predict(Z)
male_cl = int(np.argmin([zV[lab == k].mean() for k in (0, 1)]))
g2 = (lab != male_cl).astype(int)
R["gmm"] = dict(pred=predict(g2), group_matches_true_gender=float(np.mean(g2 == yV)), share_female_group=float(g2.mean()))
R["oracle_true_labels"] = predict(yV)
for k in ("median_split", "gmm"):
    R[k]["rel_error"] = abs(R[k]["pred"] - actual) / actual
print(json.dumps(R, indent=1)); json.dump(R, open("results/labelfree_groups.json", "w"), indent=1)
