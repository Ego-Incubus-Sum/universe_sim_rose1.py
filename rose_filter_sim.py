"""
rose_filter_sim.py -- Pascal's Relativity 4.1: numerical companion to the Rose Filter Theorem.
Preprint: https://doi.org/10.5281/zenodo.24986588

Model (paper, Section 3.1), units kappa = 8 pi G / c^4 = 1:
  Einstein-Cartan-Sciama-Kibble gravity, Popławski spin fluid, Bianchi I (homogeneous, anisotropic).
  radiation      eps   = eps0 * a^-4,  p = eps/3
  shear          sig^2 = Sigma * a^-6
  spin-torsion   kappa*alpha*n^2 = A * a^-6        (n ~ a^-3, no particle creation)
  constraint     3 H^2 = eps0 a^-4 + (Sigma - A) a^-6
  Raychaudhuri   dH/dt = -H^2 - (2/3) sig^2 - (1/6)(eps + 3p - 4 alpha n^2)
  Rose number    R = Sigma / A

Theorem 1 predicts: bounce iff R < 1, at a_b = sqrt(A (1 - R) / eps0); otherwise a -> 0;
after the bounce the shear fraction Omega_sig = sig^2 / (3 H^2) falls as a^-2.

Improvements over bounce_check_v42.py:
  * adaptive DOP853 integrator instead of fixed-step Euler
  * event detection: stops exactly at the bounce (H = 0) or at the singularity cut-off
  * a "tear detector" (as in universe_sim.py Module B) that checks the constraint all along the run
  * scans R finely to locate the filter edge, and measures the post-bounce decay law
Every printed line is tagged CHECK (a test the theorem can fail) or INPUT (a choice).
"""
import os
import numpy as np
from scipy.integrate import solve_ivp

OUT = os.environ.get("PR_OUT", ".")          # set PR_OUT to choose where the plot goes
EPS0, A = 1.0, 1.0                           # INPUT: units


def rhs(t, y, Sig):
    a, H = y
    dH = -H * H - (2 / 3) * Sig * a**-6 - (1 / 6) * (2 * EPS0 * a**-4 - 4 * A * a**-6)
    return [a * H, dH]


def constraint(a, H, Sig):
    return 3 * H**2 - (EPS0 * a**-4 + (Sig - A) * a**-6)


def collapse(R, a0=3.0, a_end_factor=1000.0, a_floor=1e-3):
    """Contract from a0; return outcome, a_min, and the trajectory (continued after a bounce)."""
    Sig = R * A
    H0 = -np.sqrt((EPS0 * a0**-4 + (Sig - A) * a0**-6) / 3)
    bounce = lambda t, y, S: y[1]
    bounce.terminal, bounce.direction = True, 1
    floor = lambda t, y, S: y[0] - a_floor
    floor.terminal, floor.direction = True, -1
    s = solve_ivp(rhs, [0, 1e3], [a0, H0], args=(Sig,), method="DOP853", events=[bounce, floor],
                  rtol=1e-11, atol=1e-13, dense_output=True)
    traj = [s]
    if s.t_events[1].size:
        return "singular", s.y[0].min(), traj
    if not s.t_events[0].size:
        return "?", s.y[0].min(), traj
    a_b = s.y_events[0][0][0]
    top = lambda t, y, S: y[0] - a_end_factor * a_b
    top.terminal = True
    s2 = solve_ivp(rhs, [s.t[-1], s.t[-1] + 1e9], [a_b, 1e-14], args=(Sig,), method="DOP853",
                   events=top, rtol=1e-11, atol=1e-13, dense_output=True)
    traj.append(s2)
    return "bounce", a_b, traj


def tear_detector(traj, Sig, tol=1e-5):
    worst = 0.0
    for s in traj:
        a, H = s.y
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(H))) or np.any(a <= 0):
            return "CRITICAL ERROR: non-finite or non-positive scale factor"
        scale = EPS0 * a**-4 + abs(Sig - A) * a**-6
        worst = max(worst, np.max(np.abs(constraint(a, H, Sig)) / scale))
    return ("OK" if worst < tol else "CRITICAL ERROR") + f": relative constraint drift {worst:.1e}"


if __name__ == "__main__":
    print("=== 1. Filter: bounce iff R < 1 ===")
    rows = []
    for R in [0.0, 0.3, 0.6, 0.9, 0.99, 1.0, 1.1, 2.0]:
        out, amin, traj = collapse(R)
        pred = np.sqrt(A * (1 - R) / EPS0) if R < 1 else None
        err = abs(amin - pred) / pred if pred else None
        rows.append((R, out, amin, pred))
        ok = (out == "bounce") == (R < 1) and (err is None or err < 1e-6)
        print(f"[CHECK] R={R:4.2f}: {out:8s} a_min={amin:.6f} predicted={pred if pred is None else round(pred, 6)}"
              f"  {'PASS' if ok else 'FAIL'}  | tear detector: {tear_detector(traj, R * A)}")

    print("\n=== 2. Locating the filter edge (bisection on R) ===")
    lo, hi = 0.5, 1.5
    for _ in range(30):
        mid = (lo + hi) / 2
        if collapse(mid, a_floor=1e-4)[0] == "bounce":
            lo = mid
        else:
            hi = mid
    print(f"[CHECK] numerical edge R* = {lo:.6f} .. {hi:.6f}  (theorem: 1)")

    print("\n=== 3. Post-bounce smoothing: Omega_sig ~ a^-p, theorem p = 2 ===")
    R = 0.5
    out, a_b, traj = collapse(R)
    a, H = traj[1].y
    m = a > 10 * a_b
    Om = (R * A * a[m]**-6) / (3 * H[m]**2)
    p = -np.polyfit(np.log(a[m]), np.log(Om), 1)[0]
    print(f"[CHECK] fitted exponent p = {p:.4f} over a/a_b = 10..1000  (theorem: 2 asymptotically)")
    for x in [2, 10, 100, 1000]:
        aa = x * a_b
        H2 = (EPS0 * aa**-4 + (R * A - A) * aa**-6) / 3
        print(f"        a/a_b = {x:5d}: Omega_sig = {R * A * aa**-6 / (3 * H2):.3e}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        for R in [0.0, 0.5, 0.9, 1.0, 1.5]:
            out, amin, tr = collapse(R, a_end_factor=8)
            t = np.concatenate([s.t for s in tr]); aa = np.concatenate([s.y[0] for s in tr])
            ax[0].plot(t, aa, label=f"R={R} ({out})", ls="-" if out == "bounce" else "--")
        ax[0].set_xlabel("time"); ax[0].set_ylabel("a(t)"); ax[0].set_yscale("log")
        ax[0].set_title("Collapse: bounce for R<1, singularity for R≥1"); ax[0].legend(fontsize=8)
        Rs = np.linspace(0, 0.999, 200)
        ax[1].plot(Rs, np.sqrt(1 - Rs), label="theorem")
        ax[1].plot([r[0] for r in rows if r[1] == "bounce"], [r[2] for r in rows if r[1] == "bounce"],
                   "o", label="simulation")
        ax[1].axvline(1, color="crimson", ls=":", label="filter edge R=1")
        ax[1].set_xlabel("Rose number R"); ax[1].set_ylabel("bounce scale a_b"); ax[1].legend()
        ax[1].set_title("Bounce scale vs Rose number")
        xs = np.logspace(0.05, 3, 200)
        ax[2].loglog(xs, [(0.5 * (x * a_b)**-6) / ((x * a_b)**-4 + (0.5 - 1) * (x * a_b)**-6) for x in xs])
        ax[2].set_xlabel("a / a_b"); ax[2].set_ylabel("shear fraction Ω_σ")
        ax[2].set_title("After the bounce the universe smooths out (∝ a⁻²)")
        plt.tight_layout()
        path = os.path.join(OUT, "rose_filter_sim.png")
        plt.savefig(path, dpi=130)
        print(f"\nSaved plot: {path}")
    except ImportError:
        print("\n(matplotlib not installed: skipping the plot)")
