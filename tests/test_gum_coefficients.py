"""Regression test for the GUM-framework sensitivity coefficients.

Every coefficient returned by :mod:`udos_gumuf` is checked against a NUMERICAL
JACOBIAN of the same measurement model, i.e. against central finite differences
of the model equations with respect to each *independent* input quantity
(N_i, a_i, m, q, mB, k). This is the arbiter: if a coefficient disagrees with
the finite-difference derivative of the model it implements, it is wrong,
whatever the tables say.

Covers every branch of the framework:

    simulation            (Table 4)        inputs: N_i
    single linearisation  (Table 5)        inputs: N_i, a_i, m, q, k  (+ mcl)
    double linearisation  (Table 6)        inputs: N_i, a_i, m, mB, q, k  (+ mcl)
    quadratic calibration (not tabulated)  inputs: N_i, a_i, k0, k1, k2

The two linearisations are each run twice, with and without the mean
chord/path length, and a separate check asserts that leaving it unset changes
nothing. For the quadratic calibration, which the paper does not tabulate,
this test is the only published verification of the coefficients.

Run with:  python tests/test_gum_coefficients.py      (exits non-zero on failure)
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from udos_gumuf import microdosimetryGUMUF

TOL = 1e-4          # finite differences are good to ~1e-8; 1e-4 is a loose gate
failures = []


def _rep(tag, code, truth, zero_ok=False, check_sign=True):
    """Compare a coefficient against the numerical Jacobian, magnitude AND sign.

    The LPU squares every coefficient, so a flipped sign does not change
    u(yF) or u(yD) and a magnitude-only comparison passes. It is still a
    defect: the manuscript tables print signed expressions, and a coefficient
    reused un-squared (a covariance term, a future correlated-input
    extension) would be wrong. Checking signs here is what catches it -- a
    magnitude-only version of this test passed the spurious minus that used to
    sit in cyF_sim.

    Signs are compared only where both sides are above the finite-difference
    noise floor, since the sign of a round-off-level value is meaningless.
    """
    code = np.atleast_1d(np.asarray(code, float))
    truth = np.atleast_1d(np.asarray(truth, float))
    scale = np.maximum(np.abs(code), np.abs(truth))
    # a coefficient that is analytically zero shows up as finite-difference
    # round-off; judge it against the size of the quantity, not relatively
    if zero_ok and np.max(np.abs(truth)) < 1e-9 and np.max(np.abs(code)) == 0:
        print(f"  {tag:34s} analytically zero                OK")
        return
    rel = np.max(np.where(scale > 1e-300,
                          np.abs(np.abs(code) - np.abs(truth)) / np.where(scale > 0, scale, 1),
                          0.0))
    ok = rel < TOL
    note = ''
    if check_sign:
        # only where the value is well clear of finite-difference noise
        big = scale > 1e-6 * np.max(scale) if np.max(scale) > 0 else np.zeros_like(scale, bool)
        flipped = big & (np.sign(code) != np.sign(truth))
        if np.any(flipped):
            ok = False
            note = f'  [{flipped.sum()} sign flip(s)]'
    if not ok:
        failures.append(tag)
    print(f"  {tag:34s} max rel.err = {rel:9.2e}   {'OK' if ok else 'FAIL'}{note}")


def _fd(fun, base, param, idx=None, h=None):
    """Central difference of `fun(**kwargs)` w.r.t. one parameter (or one of its elements)."""
    h = h if h is not None else (1e-5 if np.isscalar(base[param]) else 1e-3)
    def bump(s):
        kw = dict(base)
        if idx is None:
            kw[param] = base[param] + s * h
        else:
            v = np.array(base[param], float).copy(); v[idx] += s * h; kw[param] = v
        return fun(**kw)
    hi, lo = bump(+1), bump(-1)
    return [(x - z) / (2 * h) for x, z in zip(hi, lo)]


# ----------------------------------------------------------------- simulation
def test_simulation():
    print("=== SIMULATION (Table 4) ===")
    nb = 9
    rng = np.random.default_rng(0)
    y = np.sort(rng.uniform(0.5, 400, nb)); dy = np.gradient(y)
    N = np.round(rng.uniform(50, 5000, nb))

    def model(N):
        return (N / (dy * np.sum(N)),                       # f_i
                np.sum(y * N) / np.sum(N),                  # yF
                y * N / (dy * np.sum(y * N)),               # d_i
                np.sum(y**2 * N) / np.sum(y * N))           # yD

    J = [_fd(lambda N: model(N), dict(N=N), 'N', idx=j) for j in range(nb)]
    Jf = np.column_stack([j[0] for j in J]); JyF = np.array([j[1] for j in J])
    Jd = np.column_stack([j[2] for j in J]); JyD = np.array([j[3] for j in J])

    g = microdosimetryGUMUF(y, N, dy, issim=True); g.calculate()
    off = lambda Mx: np.array([Mx[i, k] for i in range(nb) for k in range(nb) if k != i])

    cNi, cNk = g.cf()
    _rep("f_i  dc/dN_i", cNi, np.diag(Jf))
    _rep("f_i  dc/dN_k", np.repeat(cNk, nb - 1), off(Jf))
    _rep("yF   dc/dN_i", g.cyF_sim(), JyF)
    acNi, mcNk = g.cd_sim()
    _rep("d_i  dc/dN_i", acNi, np.diag(Jd))
    _rep("d_i  dc/dN_k", off(mcNk), off(Jd))
    _rep("yD   dc/dN_i", g.cyD_sim(), JyD)


# ------------------------------------------------------- single linearisation
def test_single_lin(mcl=None):
    """Table 5. Run twice: without the mean chord/path length, and with it.

    With ``mcl=None`` the measurement function is ``y = k(ma+q)`` and the
    coefficient w.r.t. the mean chord/path length must come back as exactly 0.
    With ``mcl`` given it becomes ``y = K_l (ma+q)`` with ``K_l = k/mcl``, and
    every coefficient has to follow -- which is what the two runs separate: a
    missing ``1/mcl`` shows up as a clean factor ``mcl`` on c_a, c_m and c_q
    while leaving c_k untouched.
    """
    tag = "SINGLE LINEARISATION (Table 5)" if mcl is None else \
          f"SINGLE LINEARISATION + mean chord/path length (mcl={mcl})"
    print(f"=== {tag} ===")
    nb = 9
    rng = np.random.default_rng(1)
    a = np.sort(rng.uniform(20, 3000, nb))
    m, q, k = 0.5, 2.0, 0.85
    N = np.round(rng.uniform(50, 5000, nb))
    _l = 1.0 if mcl is None else mcl
    yv = k * (m * a + q) / _l; dy = np.gradient(yv)

    def model(a, m, q, k, N, mcl=_l):
        y = k * (m * a + q) / mcl
        return (np.sum(y * N) / np.sum(N),
                y * N / (dy * np.sum(y * N)),
                np.sum(y**2 * N) / np.sum(y * N))

    base = dict(a=a, m=m, q=q, k=k, N=N, mcl=_l)
    g = microdosimetryGUMUF(yv, N, dy, issim=False, lin_method='single')
    g.calculate(a=a, m=m, q=q, k=k, dss=1.0, um=.005, uq=.05, uk=.02,
                mcl=mcl, umcl=None if mcl is None else .05)
    off = lambda Mx: np.array([Mx[i, kk] for i in range(nb) for kk in range(nb) if kk != i])

    JN = [_fd(model, base, 'N', idx=j) for j in range(nb)]
    Ja = [_fd(model, base, 'a', idx=j) for j in range(nb)]
    # dy/dmcl is only meaningful when mcl is part of the model; when it is not,
    # the coefficient must be identically zero and there is nothing to compare.
    Jl = _fd(model, base, 'mcl') if mcl is not None else None

    cNi, cai, cm, cq, ck, cmcl = g.cyF_singleLin(a, m, q, k, mcl=mcl)
    _rep("yF   dc/dN_i", cNi, [j[0] for j in JN])
    _rep("yF   dc/da_i", cai, [j[0] for j in Ja])
    _rep("yF   dc/dm", cm, _fd(model, base, 'm')[0])
    _rep("yF   dc/dq", cq, _fd(model, base, 'q')[0])
    _rep("yF   dc/dk", ck, _fd(model, base, 'k')[0])
    if mcl is None:
        _rep("yF   dc/dmcl (must be 0)", cmcl, 0.0, zero_ok=True)
    else:
        _rep("yF   dc/dmcl", cmcl, Jl[0])

    cNi, cai, cm, cq, ck, cmcl = g.cyD_singleLin(a, m, q, k, mcl=mcl)
    _rep("yD   dc/dN_i", cNi, [j[2] for j in JN])
    _rep("yD   dc/da_i", cai, [j[2] for j in Ja])
    _rep("yD   dc/dm", cm, _fd(model, base, 'm')[2])
    _rep("yD   dc/dq", cq, _fd(model, base, 'q')[2])
    _rep("yD   dc/dk", ck, _fd(model, base, 'k')[2])
    if mcl is None:
        _rep("yD   dc/dmcl (must be 0)", cmcl, 0.0, zero_ok=True)
    else:
        _rep("yD   dc/dmcl", cmcl, Jl[2])

    acNi, mcNk, acai, mcak, acm, acq, ck, cmcl = g.cd_singleLin(a, m, q, k, mcl=mcl)
    JdN = np.column_stack([j[1] for j in JN]); Jda = np.column_stack([j[1] for j in Ja])
    _rep("d_i  dc/dN_i", acNi, np.diag(JdN))
    _rep("d_i  dc/dN_k", off(mcNk), off(JdN))
    _rep("d_i  dc/da_i", acai, np.diag(Jda))
    _rep("d_i  dc/da_k", off(mcak), off(Jda))
    _rep("d_i  dc/dm", acm, _fd(model, base, 'm')[1])
    _rep("d_i  dc/dq", acq, _fd(model, base, 'q')[1])
    # k cancels between y_i and sum_j y_j N_j, so dd_i/dk is exactly zero
    _rep("d_i  dc/dk", np.zeros(nb) + ck, _fd(model, base, 'k')[1], zero_ok=True)
    # mcl scales the same axis d_i is normalised by, so it cancels too
    _rep("d_i  dc/dmcl", np.zeros(nb) + cmcl,
         np.zeros(nb) if mcl is None else Jl[1], zero_ok=True)


# ------------------------------------------------------- double linearisation
def test_double_lin(mcl=None):
    """Table 6. Run twice, as for the single linearisation: without and with mcl."""
    tag = "DOUBLE LINEARISATION (Table 6)" if mcl is None else \
          f"DOUBLE LINEARISATION + mean chord/path length (mcl={mcl})"
    print(f"=== {tag} ===")
    nb = 11
    rng = np.random.default_rng(2)
    a = np.sort(rng.uniform(20, 3000, nb))
    m, mB, q, k, aT = 0.50, 0.30, 2.0, 0.85, 1500.0
    N = np.round(rng.uniform(50, 5000, nb))
    _l = 1.0 if mcl is None else mcl
    yv = k * np.where(a <= aT, m * a + q, mB * a + q + (m - mB) * aT) / _l
    dy = np.gradient(yv)
    assert np.sum(a <= aT) >= 3 and np.sum(a > aT) >= 3, "both subsets must be populated"

    def model(a, m, q, mB, k, N, mcl=_l):
        y = k * np.where(a <= aT, m * a + q, mB * a + q + (m - mB) * aT) / mcl
        return (np.sum(y * N) / np.sum(N),
                y * N / (dy * np.sum(y * N)),
                np.sum(y**2 * N) / np.sum(y * N))

    base = dict(a=a, m=m, q=q, mB=mB, k=k, N=N, mcl=_l)
    g = microdosimetryGUMUF(yv, N, dy, issim=False, lin_method='double')
    g.calculate(a=a, m=m, q=q, mB=mB, aT=aT, k=k, dss=1.0, um=.005, uq=.05, umB=.004,
                uk=.02, mcl=mcl, umcl=None if mcl is None else .05)
    off = lambda Mx: np.array([Mx[i, kk] for i in range(nb) for kk in range(nb) if kk != i])

    JN = [_fd(model, base, 'N', idx=j) for j in range(nb)]
    Ja = [_fd(model, base, 'a', idx=j) for j in range(nb)]
    Jl = _fd(model, base, 'mcl') if mcl is not None else None

    cNi, cai, cm, cq, cmB, ck, cmcl = g.cyF_doubleLin(a, m, q, mB, k, aT, mcl=mcl)
    _rep("yF   dc/dN_i", cNi, [j[0] for j in JN])
    _rep("yF   dc/da_i", cai, [j[0] for j in Ja])
    _rep("yF   dc/dm", cm, _fd(model, base, 'm')[0])
    _rep("yF   dc/dmB", cmB, _fd(model, base, 'mB')[0])
    _rep("yF   dc/dq", cq, _fd(model, base, 'q')[0])
    _rep("yF   dc/dk", ck, _fd(model, base, 'k')[0])
    if mcl is None:
        _rep("yF   dc/dmcl (must be 0)", cmcl, 0.0, zero_ok=True)
    else:
        _rep("yF   dc/dmcl", cmcl, Jl[0])

    cNi, cai, cm, cq, cmB, ck, cmcl = g.cyD_doubleLin(a, m, q, mB, k, aT, mcl=mcl)
    _rep("yD   dc/dN_i", cNi, [j[2] for j in JN])
    _rep("yD   dc/da_i", cai, [j[2] for j in Ja])
    _rep("yD   dc/dm", cm, _fd(model, base, 'm')[2])
    _rep("yD   dc/dmB", cmB, _fd(model, base, 'mB')[2])
    _rep("yD   dc/dq", cq, _fd(model, base, 'q')[2])
    _rep("yD   dc/dk", ck, _fd(model, base, 'k')[2])
    if mcl is None:
        _rep("yD   dc/dmcl (must be 0)", cmcl, 0.0, zero_ok=True)
    else:
        _rep("yD   dc/dmcl", cmcl, Jl[2])

    acNi, mcNk, acai, mcak, acm, acq, acmB, ck, cmcl = g.cd_doubleLin(a, m, q, mB, k, aT, mcl=mcl)
    JdN = np.column_stack([j[1] for j in JN]); Jda = np.column_stack([j[1] for j in Ja])
    _rep("d_i  dc/dN_i", acNi, np.diag(JdN))
    _rep("d_i  dc/dN_k", off(mcNk), off(JdN))
    _rep("d_i  dc/da_i", acai, np.diag(Jda))
    _rep("d_i  dc/da_k", off(mcak), off(Jda))
    _rep("d_i  dc/dm", acm, _fd(model, base, 'm')[1])
    _rep("d_i  dc/dmB", acmB, _fd(model, base, 'mB')[1])
    _rep("d_i  dc/dq", acq, _fd(model, base, 'q')[1])
    _rep("d_i  dc/dk", np.zeros(nb) + ck, _fd(model, base, 'k')[1], zero_ok=True)
    _rep("d_i  dc/dmcl", np.zeros(nb) + cmcl,
         np.zeros(nb) if mcl is None else Jl[1], zero_ok=True)


# --------------------------------------------------------- quadratic calibration
def test_quad_calib():
    """Coefficients of y = k0 + k1*a + k2*a**2 (not tabulated in the paper).

    The one thing this branch does that the linear ones do not: its local slope
    dy/da = k1 + 2*k2*a depends on the amplitude, so it differs from bin to bin
    even with a single set of coefficients. Any coefficient involving dy_k/da_k
    therefore has to be evaluated at bin k -- which is exactly what the
    d_i dc/da_k check below pins down. a is given a wide range on purpose, so
    that the slope spread is large enough for a mis-indexed slope to show.
    """
    print("=== QUADRATIC CALIBRATION (not tabulated in the paper) ===")
    nb = 11
    rng = np.random.default_rng(3)
    a = np.sort(rng.uniform(1e3, 3e5, nb))
    k0, k1, k2 = -2.2e-1, 7.1e-4, 9.875e-10     # TEPC_Trento, get_calib_coeff
    N = np.round(rng.uniform(50, 5000, nb))
    yv = k0 + k1 * a + k2 * a**2
    dy = np.gradient(yv)
    slope = k1 + 2 * k2 * a
    assert slope.max() / slope.min() > 1.5, "slope spread too small to be a real test"

    # dy is NOT an input quantity (bin widths are set by the analysis, not
    # measured), so it is frozen here. Letting np.gradient(y) follow the
    # perturbation would make the difference quotient answer a different
    # question from the one the coefficients describe.
    def model(a, k0, k1, k2, N):
        y = k0 + k1 * a + k2 * a**2
        return (np.sum(y * N) / np.sum(N),
                y * N / (dy * np.sum(y * N)),
                np.sum(y**2 * N) / np.sum(y * N))

    base = dict(a=a, k0=k0, k1=k1, k2=k2, N=N)
    g = microdosimetryGUMUF(yv, N, dy, issim=False, lin_method='quadratic')
    g.calculate(a=a, k0=k0, k1=k1, k2=k2, dss=1.0, uk0=9e-2, uk1=1.1e-4, uk2=7e-10)
    off = lambda Mx: np.array([Mx[i, kk] for i in range(nb) for kk in range(nb) if kk != i])

    JN = [_fd(model, base, 'N', idx=j) for j in range(nb)]
    Ja = [_fd(model, base, 'a', idx=j, h=1.0) for j in range(nb)]
    cNi, cai, ck0, ck1, ck2 = g.cyF_quadCalib(a, k0, k1, k2)
    _rep("yF   dc/dN_i", cNi, [j[0] for j in JN])
    _rep("yF   dc/da_i", cai, [j[0] for j in Ja])
    _rep("yF   dc/dk0", ck0, _fd(model, base, 'k0')[0])
    _rep("yF   dc/dk1", ck1, _fd(model, base, 'k1', h=1e-9)[0])
    _rep("yF   dc/dk2", ck2, _fd(model, base, 'k2', h=1e-15)[0])

    cNi, cai, ck0, ck1, ck2 = g.cyD_quadCalib(a, k0, k1, k2)
    _rep("yD   dc/dN_i", cNi, [j[2] for j in JN])
    _rep("yD   dc/da_i", cai, [j[2] for j in Ja])
    _rep("yD   dc/dk0", ck0, _fd(model, base, 'k0')[2])
    _rep("yD   dc/dk1", ck1, _fd(model, base, 'k1', h=1e-9)[2])
    _rep("yD   dc/dk2", ck2, _fd(model, base, 'k2', h=1e-15)[2])

    acNi, mcNk, acai, mcak, ack0, ack1, ack2 = g.cd_quadCalib(a, k0, k1, k2)
    JdN = np.column_stack([j[1] for j in JN]); Jda = np.column_stack([j[1] for j in Ja])
    _rep("d_i  dc/dN_i", acNi, np.diag(JdN))
    _rep("d_i  dc/dN_k", off(mcNk), off(JdN))
    _rep("d_i  dc/da_i", acai, np.diag(Jda))
    # The slope-indexing check: a slope taken at i instead of k is wrong here by
    # (k1+2*k2*a_i)/(k1+2*k2*a_k), which this spectrum makes a >1.5x error.
    _rep("d_i  dc/da_k", off(mcak), off(Jda))
    _rep("d_i  dc/dk0", ack0, _fd(model, base, 'k0')[1])
    _rep("d_i  dc/dk1", ack1, _fd(model, base, 'k1', h=1e-9)[1])
    _rep("d_i  dc/dk2", ack2, _fd(model, base, 'k2', h=1e-15)[1])



def test_mcl_is_a_noop_when_unset():
    """Passing ``mcl=None``/``umcl=None`` must leave every result untouched.

    The mean chord/path length is only part of the model when the calibration
    was carried out in deposited energy; for a calibration carried out directly
    in lineal energy it must contribute nothing, because u(lbar) is already
    inside u(k) and counting it again would double it. This pins that down:
    an object built with the arguments absent and one built with them
    explicitly ``None`` must agree bit for bit, on u(yF), u(yD) and every bin
    of u(f) and u(d).
    """
    print("=== mcl UNSET IS A NO-OP ===")
    nb = 9
    rng = np.random.default_rng(5)
    a = np.sort(rng.uniform(20, 3000, nb))
    m, mB, q, k, aT = 0.5, 0.3, 2.0, 0.85, 1500.0
    N = np.round(rng.uniform(50, 5000, nb))

    cases = [
        ('single', k * (m * a + q),
         dict(a=a, m=m, q=q, k=k, dss=1.0, um=.005, uq=.05, uk=.02)),
        ('double', k * np.where(a <= aT, m * a + q, mB * a + q + (m - mB) * aT),
         dict(a=a, m=m, q=q, mB=mB, aT=aT, k=k, dss=1.0, um=.005, uq=.05,
              umB=.004, uk=.02)),
    ]
    for method, yv, kw in cases:
        dy = np.gradient(yv)
        ga = microdosimetryGUMUF(yv, N, dy, issim=False, lin_method=method)
        ga.calculate(**kw)                                   # arguments absent
        gb = microdosimetryGUMUF(yv, N, dy, issim=False, lin_method=method)
        gb.calculate(**kw, mcl=None, umcl=None)              # explicitly None
        same = (ga.uyF == gb.uyF and ga.uyD == gb.uyD
                and np.array_equal(ga.uf, gb.uf)
                and np.array_equal(ga.ud, gb.ud))
        if not same:
            failures.append(f"mcl-noop/{method}")
        print(f"  {method:34s} u(yF), u(yD), u(f), u(d) identical   "
              f"{'OK' if same else 'FAIL'}")


if __name__ == "__main__":
    test_simulation()
    test_single_lin()
    test_single_lin(mcl=2.7)
    test_double_lin()
    test_double_lin(mcl=2.7)
    test_quad_calib()
    test_mcl_is_a_noop_when_unset()
    print()
    if failures:
        print(f"{len(failures)} FAILED: " + ", ".join(failures))
    else:
        print("all sensitivity coefficients agree with the numerical Jacobian")
    sys.exit(1 if failures else 0)