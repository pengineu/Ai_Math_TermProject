"""보고서(PDF)용 그림. 모두 T 평가 데이터 바탕.
fig_2_2: a에 따른 중심화 후 교차 엔트로피 / fig_3_1: 성별별 로짓 분포(원래, 하나의 c·a 예측, 실제, 공분산 정렬 예측)
fig_A_coral: fig_3_1에 공분산 정렬 예측을 겹친 것 (부록)
fig_A_p1: r에 따른 남성 정확도와 교차 엔트로피 (부록)"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
XV = np.load("features/V_mfcc.npy"); V = pd.read_csv("features/V_index.csv")
yT = (T.gender == "F").astype(int).values; yV = (V.gender == "F").astype(int).values
tr, te = (T.split == "train").values, (T.split == "test").values
Xtr, ytr, Xte, yte = XT[tr], yT[tr], XT[te], yT[te]
clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(Xtr, ytr)
w, b = clf.coef_[0], clf.intercept_[0]
ce = lambda z, y: np.mean(np.logaddexp(0, z) - y * z)
mu, sd = Xtr.mean(0), Xtr.std(0)
# Fig 2-2
d = pd.read_csv("results/P2_test.csv"); CE_T = ce(Xte @ w + b, yte)
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ax.plot(d.a, d.centered, "o-", ms=3, color="tab:blue", label="CE after centering")
ax.axhline(np.log(2), color="gray", ls="--", lw=0.8); ax.text(1.25, np.log(2) + 0.015, "ln 2 = 0.693")
ax.axhline(CE_T, color="gray", ls=":", lw=0.8); ax.text(1.25, CE_T - 0.05, f"CE$_T$ = {CE_T:.3f}")
r5 = d[d.a == 0.5].centered.iloc[0]
ax.annotate(f"a = 0.5: {r5:.3f}", (0.5, r5), (0.62, 0.42), arrowprops=dict(arrowstyle="->", lw=0.6))
ax.set_xlabel("spread a"); ax.set_ylabel("cross-entropy"); ax.set_ylim(0, 0.75); ax.legend(loc="center right", frameon=False)
plt.tight_layout(); plt.savefig("results/fig_2_2.pdf"); plt.close()
# Fig 3-1
c, A = XV.mean(0) - mu, XV.std(0) / sd
def msqrt(C, inv=False):
    e, U = np.linalg.eigh(C); e = np.clip(e, 1e-9, None); return U @ np.diag(e ** (-0.5 if inv else 0.5)) @ U.T
M = msqrt(np.cov(XV.T)) @ msqrt(np.cov(Xtr.T), inv=True)
zT, zP, zV = Xte @ w + b, (mu + c + A * (Xte - mu)) @ w + b, XV @ w + b
zC = (XV.mean(0) + (Xte - mu) @ M.T) @ w + b
bins = np.linspace(-10, 16, 53)
fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
for ax, g, name in [(axes[0], 0, "Male"), (axes[1], 1, "Female")]:
    m = yte == g
    ax.hist(zT[m], bins, density=True, histtype="step", color="gray", lw=1, ls=":", label="T (original)")
    ax.hist(zP[m], bins, density=True, histtype="step", color="tab:orange", lw=1.4, label="predicted: one c, a")
    ax.hist(zV[yV == g], bins, density=True, histtype="stepfilled", color="tab:blue", alpha=0.3, label="actual 119")
    ax.axvline(0, color="k", lw=0.8); ax.set_ylim(0, 0.36)
    ax.set_title(f"{name}: predicted shift {zP[m].mean() - zT[m].mean():+.2f}, actual shift {zV[yV == g].mean() - zT[m].mean():+.2f}", fontsize=8)
    ax.set_xlabel("logit z  (z > 0: judged female)")
axes[0].set_ylabel("density"); axes[0].legend(loc="upper right", fontsize=6.5, frameon=False)
plt.tight_layout(); plt.savefig("results/fig_3_1.pdf"); plt.close()
# 부록: 공분산 정렬 예측까지 겹친 그림
bins = np.linspace(-10, 16, 53)
fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
for ax, g, name in [(axes[0], 0, "Male"), (axes[1], 1, "Female")]:
    m = yte == g
    ax.hist(zT[m], bins, density=True, histtype="step", color="gray", lw=1, ls=":", label="T (original)")
    ax.hist(zP[m], bins, density=True, histtype="step", color="tab:orange", lw=1.4, label="predicted: one c, a")
    ax.hist(zC[m], bins, density=True, histtype="step", color="tab:green", lw=1.2, ls="--", label="predicted: covariance")
    ax.hist(zV[yV == g], bins, density=True, histtype="stepfilled", color="tab:blue", alpha=0.3, label="actual 119")
    ax.axvline(0, color="k", lw=0.8); ax.set_ylim(0, 0.36)
    ax.set_title(f"{name}: shift  one c,a {zP[m].mean() - zT[m].mean():+.2f} / covariance {zC[m].mean() - zT[m].mean():+.2f}\nactual {zV[yV == g].mean() - zT[m].mean():+.2f}", fontsize=7.5)
    ax.set_xlabel("logit z  (z > 0: judged female)")
axes[0].set_ylabel("density"); axes[0].legend(loc="upper right", fontsize=6.5, frameon=False)
plt.tight_layout(); plt.savefig("results/fig_A_coral.pdf"); plt.close()
# Fig A (P1)
d = pd.read_csv("results/P1_test.csv")
fig, ax = plt.subplots(figsize=(3.3, 2.2)); ax2 = ax.twinx()
ax.plot(d.r, d.acc_M * 100, "-", color="tab:blue", label="male accuracy (%)"); ax.axhline(50, color="gray", lw=0.6, ls="--")
ax.axvspan(0.9, 1.1, color="gray", alpha=0.15)
ax2.plot(d.r, d.CE, "-", color="tab:red", label="cross-entropy")
ax.set_xlabel("r"); ax.set_ylabel("male accuracy (%)", color="tab:blue"); ax2.set_ylabel("cross-entropy", color="tab:red")
plt.tight_layout(); plt.savefig("results/fig_A_p1.pdf"); plt.close()
print("ok", round(CE_T, 4))
