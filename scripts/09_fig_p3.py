"""P3 분석 그림: 성별별 로짓 분포.
- T (original): T 평가 데이터(LibriTTS-P, 처음 보는 화자)의 로짓
- predicted: T 평가 데이터를 119에서 추정한 하나의 c, A로 변환한 로짓 (P3 예측이 가정한 119의 모습)
- actual 119: 실제 119 데이터의 로짓
검은 세로선 = 판정 경계(z = 0)"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
XV = np.load("features/V_mfcc.npy"); V = pd.read_csv("features/V_index.csv")
yT = (T.gender == "F").astype(int).values; yV = (V.gender == "F").astype(int).values
tr, te = (T.split == "train").values, (T.split == "test").values
clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(XT[tr], yT[tr])
w, b = clf.coef_[0], clf.intercept_[0]
mu, sd = XT[tr].mean(0), XT[tr].std(0)
c, A = XV.mean(0) - mu, XV.std(0) / sd
Xte, yte = XT[te], yT[te]
z_T, z_P, z_V = Xte @ w + b, (mu + c + A * (Xte - mu)) @ w + b, XV @ w + b
bins = np.linspace(-10, 16, 53)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, g, name in [(axes[0], 0, "Male"), (axes[1], 1, "Female")]:
    zt, zp, zv = z_T[yte == g], z_P[yte == g], z_V[yV == g]
    ax.hist(zt, bins, density=True, histtype="step", color="gray", lw=1.5, ls=":", label=f"T (original), mean {zt.mean():.2f}")
    ax.hist(zp, bins, density=True, histtype="step", color="tab:orange", lw=2, label=f"predicted (one c, A), mean {zp.mean():.2f}")
    ax.hist(zv, bins, density=True, histtype="stepfilled", color="tab:blue", alpha=0.35, label=f"actual 119, mean {zv.mean():.2f}")
    ax.axvline(0, color="k", lw=1)
    ax.set_title(f"{name}: predicted shift {zp.mean() - zt.mean():+.2f}, actual shift {zv.mean() - zt.mean():+.2f}", fontsize=10)
    ax.set_xlabel("logit z  (z > 0: judged female)"); ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("density")
plt.tight_layout(); plt.savefig("results/fig_P3.png", dpi=150)
print("saved")
