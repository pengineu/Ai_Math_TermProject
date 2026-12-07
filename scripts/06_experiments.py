"""실험 1–3 (P1, P2, P3).
모델: T-학습으로 학습한 정규화 없는 로지스틱 회귀, q(y=여성|x) = σ(wᵀx + b)
기준 통계: μ_T, σ_T = T-학습의 계수별 평균·표준편차 (정렬도 이 값에 맞춤)
교차 엔트로피는 자연로그, 표본 평균."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

XT = np.load("features/T_mfcc.npy"); T = pd.read_csv("features/T_index.csv")
XV = np.load("features/V_mfcc.npy"); V = pd.read_csv("features/V_index.csv")
yT = (T.gender == "F").astype(int).values; yV = (V.gender == "F").astype(int).values
tr, te = (T.split == "train").values, (T.split == "test").values
Xtr, ytr, Xte, yte = XT[tr], yT[tr], XT[te], yT[te]

clf = LogisticRegression(penalty=None, max_iter=200000, tol=1e-12).fit(Xtr, ytr)
w, b = clf.coef_[0], clf.intercept_[0]
sig = lambda z: 1 / (1 + np.exp(-z))
def ce(X, y):
    z = X @ w + b
    return float(np.mean(np.logaddexp(0, z) - y * z))  # −log q(y|x), 수치 안정형
def acc(X, y):
    pred = (X @ w + b) > 0
    return dict(acc=float(np.mean(pred == y)), acc_M=float(np.mean(pred[y == 0] == 0)), acc_F=float(np.mean(pred[y == 1] == 1)))
def ev(X, y): return dict(CE=ce(X, y), **acc(X, y))

mu, sd = Xtr.mean(0), Xtr.std(0)
muM, muF = Xtr[ytr == 0].mean(0), Xtr[ytr == 1].mean(0)
p = sig(Xtr @ w + b)
grad = np.concatenate([[np.mean(p - ytr)], (p - ytr) @ Xtr / len(ytr)])
R = {"model": dict(grad_max_abs=float(np.abs(grad).max()), n_iter=int(clf.n_iter_[0]),
                   T_train=ev(Xtr, ytr), T_test=ev(Xte, yte), ln2=float(np.log(2)))}
half = 0.5 * (muF - muM)
logit_mid = float(w @ (muM + muF) / 2 + b)
R["assumptions"] = dict(logit_at_midpoint_of_gender_means=logit_mid, logit_at_mu_T=float(w @ mu + b),
                        half_gap_wT=float(w @ half))
bases = {"train": (Xtr, ytr), "test": (Xte, yte)}
def shift(X, c, a): return mu + c + a * (X - mu)
def center(X): return X - X.mean(0) + mu
def standardize(X): return (X - X.mean(0)) / X.std(0) * sd + mu

# ---------- 실험 1 (P1): 밀림만, c = r·½(μ_여 − μ_남) ----------
rs = np.round(np.arange(0, 1.501, 0.05), 2)
R["P1"] = {}
for name, (X, y) in bases.items():
    rows = [dict(r=float(r), **ev(shift(X, r * half, 1.0), y)) for r in rs]
    df = pd.DataFrame(rows); df.to_csv(f"results/P1_{name}.csv", index=False)
    zM = X[y == 0] @ w + b
    # 남성 정확도 50%가 되는 r: 남성 로짓의 중앙값이 0이 되는 지점 (정확한 값)
    r_star = float(-np.median(zM) / (w @ half))
    R["P1"][name] = dict(at_0_9=ev(shift(X, 0.9 * half, 1), y), at_1_1=ev(shift(X, 1.1 * half, 1), y),
                         r_where_male_acc_50=r_star, male_logit_mean=float(zM.mean()), male_logit_median=float(np.median(zM)))
    plt.plot(df.r, df.acc_M * 100, label=f"male accuracy ({name})")
plt.axhline(50, color="gray", lw=0.8); plt.axvline(1, color="gray", ls="--", lw=0.8)
plt.xlabel("r = wᵀc / ½wᵀ(μ_F − μ_M)"); plt.ylabel("%"); plt.legend(); plt.title("P1"); plt.savefig("results/P1.png", dpi=120); plt.close()

# ---------- 실험 2 (P2): c (r = 0.5) + 퍼짐 a ----------
c2 = 0.5 * half
R["P2"] = {}
a_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0]
for name, (X, y) in bases.items():
    Xs = shift(X, c2, 0.5)
    R["P2"][name] = dict(base=ev(X, y), shifted=ev(Xs, y), centered=ev(center(Xs), y), standardized=ev(standardize(Xs), y))
    rows = [dict(a=a, shifted=ce(shift(X, c2, a), y), centered=ce(center(shift(X, c2, a)), y)) for a in a_grid]
    df = pd.DataFrame(rows); df.to_csv(f"results/P2_{name}.csv", index=False)
    plt.plot(df.a, df.centered, marker="o", label=f"CE after centering ({name})")
plt.axhline(np.log(2), color="gray", ls="--", lw=0.8); plt.xlabel("a"); plt.ylabel("CE"); plt.legend(); plt.title("P2")
plt.savefig("results/P2.png", dpi=120); plt.close()

# ---------- 실험 3 (P3): 실제 119 ----------
muV, sdV = XV.mean(0), XV.std(0)
c3, A = muV - mu, sdV / sd                        # 라벨 없이 추정 (A는 계수별 13개)
XteT = mu + c3 + A * (Xte - mu)                   # T-평가를 추정한 c, A로 변환
CE_te = ce(Xte, yte)
pred_inc = ce(XteT, yte) - CE_te
act_inc = ce(XV, yV) - CE_te
z = Xte @ w + b; pt = sig(z)
d = w @ c3 + (Xte - mu) @ (w * (A - 1))           # 발화별 로짓 변화 Δ
taylor2 = float(0.5 * np.mean(pt * (1 - pt) * d ** 2))
taylor1 = float(np.mean((pt - yte) * d))
rng = np.random.default_rng(0)
boot = [ce(XV[i], yV[i]) - CE_te for i in (rng.integers(0, len(yV), len(yV)) for _ in range(2000))]
R["P3"] = dict(CE_T_test=CE_te, predicted_increase_exact=float(pred_inc), actual_increase=float(act_inc),
               actual_increase_95ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               rel_error_exact=float(abs(pred_inc - act_inc) / act_inc),
               taylor_2nd_only=taylor2, taylor_1st_plus_2nd=taylor1 + taylor2,
               rel_error_taylor2=float(abs(taylor2 - act_inc) / act_inc),
               r=float(w @ c3 / (w @ half)), A=A.round(3).tolist(),
               V_raw=ev(XV, yV), V_centered=ev(center(XV), yV), V_standardized=ev(standardize(XV), yV),
               T_test=ev(Xte, yte))
# 성별별 밀림 (심화용 참고)
R["P3"]["wT_c_by_gender"] = dict(M=float(w @ (XV[yV == 0].mean(0) - muM)), F=float(w @ (XV[yV == 1].mean(0) - muF)), all=float(w @ c3))
json.dump(R, open("results/results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
