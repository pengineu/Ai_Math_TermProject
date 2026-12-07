"""P2 그림: a에 따른 중심화 후 교차 엔트로피 (T 학습 바탕)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
y = (T.gender == "F").astype(int).values; tr = (T.split == "train").values
X, y = XT[tr], y[tr]
clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(X, y)
w, b = clf.coef_[0], clf.intercept_[0]; mu = X.mean(0)
z1 = X @ w + b                      # 원래 로짓
z5 = (mu + 0.5 * (X - mu)) @ w + b  # 중심화 후 남은 퍼짐 a = 0.5
ce = lambda z: np.mean(np.logaddexp(0, z) - y * z)
fig, ax1 = plt.subplots(figsize=(6, 4)); ax = [None, ax1]
d = pd.read_csv("results/P2_train.csv")
ax[1].plot(d.a, d.centered, "o-", color="tab:blue", label="CE after centering (T train)")
ax[1].axhline(np.log(2), color="gray", ls="--"); ax[1].text(1.3, np.log(2) + 0.015, "ln 2 = 0.693", fontsize=9)
ax[1].axhline(ce(z1), color="gray", ls=":"); ax[1].text(1.55, ce(z1) - 0.035, f"CE_T = {ce(z1):.3f}", fontsize=9)
r5 = d[d.a == 0.5].centered.iloc[0]
ax[1].annotate(f"a = 0.5: {r5:.3f}", (0.5, r5), (0.65, 0.42), arrowprops=dict(arrowstyle="->"), fontsize=9)
ax[1].set_ylim(0, 0.75); ax[1].set_xlabel("spread a"); ax[1].set_ylabel("cross-entropy")
ax[1].set_title("CE after centering: lowest at a = 1,\nbetween CE_T and ln 2 for a < 1", fontsize=10); ax[1].legend(fontsize=8, loc="center right")
plt.tight_layout(); plt.savefig("results/fig_P2.png", dpi=150)
print("saved")
