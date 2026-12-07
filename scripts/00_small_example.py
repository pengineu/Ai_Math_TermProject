"""보고서 2.1의 작은 예제 (부록 A): 점 4개, w = 1, b = 0, c = 1, a = 0.5."""
import numpy as np
x = np.array([-2, -1, 1, 2.]); y = np.array([0, 0, 1, 1])     # 남, 남, 여, 여
loss = lambda z: np.logaddexp(0, z) - y * z                     # z = w x + b = x
xv = 1 + 0.5 * x                                                # x_V = μ_T + c + a(x_T − μ_T)
xc = xv - xv.mean()                                             # 중심화 (μ_T = 0)
xs = xc / xv.std() * x.std()                                    # 표준화 (T의 표준편차에 맞춤)
print("x_V:", xv, " 로짓 변화량:", 1 + (0.5 - 1) * x)
for name, z in [("T", x), ("V", xv), ("중심화", xc), ("표준화", xs)]:
    print(f"{name:4s} 표본별 손실 {np.round(loss(z), 3)}  교차 엔트로피 {loss(z).mean():.3f}")
