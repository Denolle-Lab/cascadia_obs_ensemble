"""P1 (track P): how the H/V fundamental f0 relates to the vertical S time t_S when Vs grows with depth.

SH resonances of a sediment column, free top (water carries no shear), rigid base, constant density:
-(mu U')' = rho w^2 U, finite differences (symmetric tridiagonal after mass scaling). Profiles
Vs(z) = V_H ((z + z0) / (H + z0))^nu. Prints f_n / f_0 (overtone pattern) and the factor f0 * t_S (0.25 for a
uniform layer), so that t_S = factor / f0. A first look only: the literature agent collects published relations.

Usage: python p07_gradient_factor.py [--out csv] [--fine]   (--fine: nu 0-0.8 in steps of 0.025, for the overtone
fit in p06_table.py)
"""
import argparse

import numpy as np
from scipy.linalg import eigh_tridiagonal


def modes(vs, z, nm=4):
    h = z[1] - z[0]
    mu = (0.5 * (vs[1:] + vs[:-1])) ** 2          # cell values between nodes
    n = len(z) - 1                                # unknowns at nodes 0..n-1, U_n = 0
    d = np.zeros(n)
    e = np.zeros(n - 1)
    for i in range(n):
        d[i] = (mu[i] + (mu[i - 1] if i > 0 else 0.0)) / h ** 2
        if i < n - 1:
            e[i] = -mu[i] / h ** 2
    m = np.ones(n)
    m[0] = 0.5
    s = 1 / np.sqrt(m)
    w2 = eigh_tridiagonal(d * s * s, e * s[:-1] * s[1:], select="i", select_range=(0, nm - 1),
                          eigvals_only=True)
    f = np.sqrt(w2) / (2 * np.pi)
    t = np.trapz(1 / vs, z)
    return f, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--fine", action="store_true")
    a = ap.parse_args()
    rows = []
    H = 1.0
    z = np.linspace(0, H, 20001)
    nus = np.round(np.arange(0.0, 0.8001, 0.025), 3) if a.fine else (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    for nu in nus:
        for z0 in (0.001, 0.01, 0.05):
            vs = ((z + z0) / (H + z0)) ** nu
            f, t = modes(vs, z)
            rows.append(dict(nu=nu, z0_over_H=z0, r1=f[1] / f[0], r2=f[2] / f[0], r3=f[3] / f[0],
                             factor_f0_tS=f[0] * t))
    import pandas as pd
    D = pd.DataFrame(rows)
    if not a.fine:
        print(D.round(3).to_string(index=False))
    if a.out:
        D.to_csv(a.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
