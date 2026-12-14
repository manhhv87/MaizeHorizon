"""Probability of detection (POD) against plant size and distance, per cell.

Operating points: FP* is the false positives per frame of F at 1x at τ = 0.25
(median over fields, at least 2); the FP-matched thresholds τ_m of a cell give
m·FP* false positives per frame (m = 0.5, 1, 2), plus the fixed τ = 0.25. Fits
per operating point and matcher: 2P logistic on ln θ, 3P with a lapse rate,
chance-corrected (Abbott's correction with the placebo hit rate γ), isotonic,
distance (ln Z) and joint models. θ50 is censored when it lies outside the range
of the reference labels: below the 5th percentile or when the smallest tenth of
the plants are already found (an upper bound), above the 95th percentile or when
the largest tenth are missed (a lower bound).
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from mt import match
from mt.match import THETA_EDGES_T, processing_order, theta_bins

MS = (0.5, 1.0, 2.0)
FIXED_TAU = 0.25
FP_STAR_FLOOR = 2.0
TAU_UNREACHABLE = 0.001
MIN_BELOW_MEDIAN = 30
LN9 = math.log(9.0)
NEWTON_MAX_ITER = 200
LBFGS_OPTIONS = dict(ftol=1e-14, gtol=1e-10, maxiter=20000, maxfun=40000)
LAMBDA_STARTS = (0.01, 0.05, 0.2)
NEAR_FACTOR, MID_FACTOR = 2.0, 1.4
NEAR_TOL, MID_TOL = 0.03, 0.05
MIN_UNITS_PASS, TRIGGER_FAILS = 5, 3
CMP_EPS = 1e-12
CONTROL_ARMS = (
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D_1920",
    "D3_bg",
    "D_1920_bg",
    "D_Z",
    "D3rem",
)
COPRIMARY_ARMS = {"P1": "D_1920", "P2": "D3", "P3": "D3", "P4": "D3rem"}
Z_BINS_H = (1.0, 2.0, 3.0, 4.4, 6.0, 8.0, 11.3, np.inf)
FIT_KEY = (
    "campaign",
    "unit",
    "arm",
    "seed",
    "input",
    "merge",
    "variant",
    "gtset",
    "floor",
    "ignore_rule",
    "matcher",
    "bound",
    "model",
    "op",
    "tau",
    "tertile",
    "x_unit",
)
FIT_THETA_VALUES = (
    "fp_star",
    "fp_per_frame",
    "fp_unreachable",
    "n",
    "n_hit",
    "beta0",
    "beta1",
    "beta2",
    "lam",
    "c0",
    "c1",
    "ll",
    "status",
    "gamma_status",
    "theta50",
    "theta90",
    "theta90_uncond",
    "sigma",
    "se_ln_theta50",
    "cov_ref",
    "p5",
    "p95",
    "recall_small",
    "recall_large",
    "censor_state",
    "recorded_ln",
    "bound_type",
    "flags",
)
FIT_Z_VALUES = (
    "fp_star",
    "fp_per_frame",
    "fp_unreachable",
    "n",
    "n_hit",
    "beta0",
    "beta1",
    "lam",
    "c0",
    "c1",
    "ll",
    "status",
    "gamma_status",
    "z50",
    "z90",
    "sigma",
    "se_ln_z50",
    "p5_z",
    "p95_z",
    "recall_near",
    "recall_far",
    "censor_state",
    "recorded_ln",
    "bound_type",
    "flags",
)
DEFAULT_PLAN = {
    "neutral": {
        "iou30": (
            "2P",
            "3P",
            "ISO",
            "Z",
            "J",
            "Jgap",
            "TERT",
            "C:label1",
            "C:label0.7",
            "C:label1.4",
            "C:r1",
            "ZC:label1",
        ),
        "iou50": ("2P", "Z", "C:label1", "ZC:label1"),
        "gap": ("2P", "Z", "C:label1", "ZC:label1"),
        "base": ("2P",),
    },
    "strict": {"iou30": ("2P", "Z", "C:label1", "ZC:label1")},
    "fixed": {
        "iou30": ("2P", "Z", "C:label1", "ZC:label1"),
        "iou50": ("2P", "C:label1"),
        "gap": ("2P", "C:label1"),
    },
}


def fp_per_frame(cache, tau, rule="neutral"):
    """False positives with confidence >= τ per frame of a cell.

    Args:
        cache: One scored cell (match.ScoreCache).
        tau: Confidence threshold of the operating point.
        rule: False-positive rule: "neutral" (detections in ignore regions are
            neither hits nor false positives) or "strict" (they count as false
            positives).

    Returns:
        Rate.

    Raises:
        ValueError: For a cell without frames.
    """
    n = int(cache.arrays["n_frames"])
    if n <= 0:
        raise ValueError(
            f"cell {cache.key}: no frames, FP per frame is undefined"
        )
    return float(np.sum(match.fp_confidences(cache, rule) >= tau)) / float(n)


def fp_star(cells_F_1x, tau=FIXED_TAU, rule="neutral"):
    """FP*.

    Max(2, median over fields of the mean over seeds of F's false positives per
    frame).

    Args:
        cells_F_1x: Scored cells of F at 1x.
        tau: Threshold (0.25).
        rule: False-positive rule: "neutral" (detections in ignore regions are
            neither hits nor false positives) or "strict" (they count as false
            positives).

    Returns:
        FP*.

    Raises:
        ValueError: Without cells.
    """
    by_unit = {}
    for c in cells_F_1x:
        by_unit.setdefault(c.key["unit"], []).append(fp_per_frame(c, tau, rule))
    if not by_unit:
        raise ValueError("FP* needs at least one F@1x cell")
    return max(
        FP_STAR_FLOOR, float(np.median([np.mean(v) for v in by_unit.values()]))
    )


def operating_points(fp_conf_desc, n_frames, fp_star, ms=MS):
    """FP-matched thresholds of a cell.

    τ_m is the largest threshold with at least m·FP* false positives per frame;
    when unreachable, 0.001 with the flag fp_unreachable.

    Args:
        fp_conf_desc: False-positive confidences, descending.
        n_frames: Number of frames of the cell.
        fp_star: FP*: the false positives per frame that set the operating
            points.
        ms: Multipliers m of FP* for the FP-matched operating points.

    Returns:
        {m: (τ, flag)}.

    Raises:
        ValueError: If the target count is below one.
    """
    c = np.sort(np.asarray(fp_conf_desc, float))[::-1]
    out = {}
    for m in ms:
        k = math.ceil(m * fp_star * n_frames - 1e-9)
        if k < 1:
            raise ValueError(
                f"FP target m·FP*·n_frames = {m}·{fp_star}·{n_frames} gives k_m"
                f" = {k} < 1"
            )
        out[m] = (
            (TAU_UNREACHABLE, "fp_unreachable")
            if k > len(c)
            else (float(c[k - 1]), "")
        )
    return out


def op_name(m):
    """Name of an operating point.

    Args:
        m: Multiplier of FP*.

    Returns:
        "m0.5", "m1" or "m2".
    """
    return f"m{m:g}"


def cell_taus(cache, fp_stars, ms=MS, fixed=FIXED_TAU):
    """Operating points of one cell.

    Τ_m per false-positive rule and the fixed τ.

    Args:
        cache: One scored cell (match.ScoreCache).
        fp_stars: FP* by rule.
        ms: Multipliers m of FP* for the FP-matched operating points.
        fixed: Fixed threshold (0.25).

    Returns:
        {(rule, op): dict(tau, flag, fp_per_frame, fp_star)}.
    """
    out = {}
    n = int(cache.arrays["n_frames"])
    for rule, fs in fp_stars.items():
        for m, (tau, flag) in operating_points(
            match.fp_confidences(cache, rule), n, fs, ms
        ).items():
            out[(rule, op_name(m))] = dict(
                tau=tau,
                flag=flag,
                fp_per_frame=fp_per_frame(cache, tau, rule),
                fp_star=fs,
            )
    out[("neutral", f"tau{fixed:g}")] = dict(
        tau=fixed,
        flag="",
        fp_per_frame=fp_per_frame(cache, fixed, "neutral"),
        fp_star=fp_stars.get("neutral", np.nan),
    )
    return out


def control_recalls(cache, plants, tau):
    """Recalls at τ of near plants.

    Θ >= 2·t3) and mid plants (1.4·t3 <= θ < 2·t3.

    Args:
        cache: One scored cell (match.ScoreCache).
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        tau: Confidence threshold of the operating point.

    Returns:
        (near recall, mid recall, near count, mid count); t3 is the third label
        floor.
    """
    pl = plants.set_index("plant_id").loc[cache.arrays["plant_id"]]
    th, t3 = pl["theta_mrad"].to_numpy(float), pl["t3_mrad"].to_numpy(float)
    hit = cache.arrays["mc_iou30"].astype(float) >= tau
    near, mid = (
        th >= NEAR_FACTOR * t3,
        (th >= MID_FACTOR * t3) & (th < NEAR_FACTOR * t3),
    )
    rate = lambda s: float(hit[s].mean()) if s.any() else np.nan
    return rate(near), rate(mid), int(near.sum()), int(mid.sum())


def negative_controls(
    recall_table, min_pass=MIN_UNITS_PASS, trigger_fails=TRIGGER_FAILS
):
    """Negative-control checks of the D arms.

    Per arm and field, the mean over seeds of the near and mid recalls must lie
    within 0.03 and 0.05 of F's. An arm passes if at least 5 fields pass;
    failures in at least 3 fields add the fixed-τ reading to its test.

    Args:
        recall_table: Rows arm, unit, seed, r_near, r_mid at τ1.
        min_pass: Fields needed to pass.
        trigger_fails: Failures that trigger the fixed-τ reading.

    Returns:
        DataFrame, one row per arm and field.
    """
    t = recall_table.groupby(["arm", "unit"], as_index=False)[
        ["r_near", "r_mid"]
    ].mean()
    f = t[t["arm"] == "F"].set_index("unit")
    rows = []
    for arm, g in t[t["arm"] != "F"].groupby("arm"):
        g = g.set_index("unit")
        fn, fm = f["r_near"].reindex(g.index), f["r_mid"].reindex(g.index)
        d_near, d_mid = (g["r_near"] - fn).abs(), (g["r_mid"] - fm).abs()
        judged = arm in CONTROL_ARMS
        finite = np.isfinite(d_near) & np.isfinite(d_mid)
        passed = (
            finite
            & (d_near <= NEAR_TOL + CMP_EPS)
            & (d_mid <= MID_TOL + CMP_EPS)
        )
        n_pass, n_judged = int(passed.sum()), int(finite.sum())
        n_fail = n_judged - n_pass if judged else 0
        tests = [
            p
            for p, a in COPRIMARY_ARMS.items()
            if a == arm and n_fail >= trigger_fails
        ]
        for u in g.index:
            status = (
                "insufficient"
                if not finite[u]
                else ("pass" if passed[u] else "fail")
            )
            rows.append(
                dict(
                    arm=arm,
                    unit=u,
                    r_near=g.at[u, "r_near"],
                    r_mid=g.at[u, "r_mid"],
                    d_near=d_near[u],
                    d_mid=d_mid[u],
                    judged=judged,
                    unit_status=status,
                    pass_u=(
                        None if status == "insufficient" else bool(passed[u])
                    ),
                    n_units_pass=n_pass,
                    n_units_fail=n_fail,
                    n_units_judged=n_judged,
                    arm_pass=(
                        (n_pass >= min_pass if n_judged >= min_pass else None)
                        if judged
                        else None
                    ),
                    trigger=bool(tests),
                    tests_triggered="|".join(tests),
                )
            )
    return pd.DataFrame(rows)


@dataclass
class Fit:
    """One POD fit.

    Attributes:
        model: Model name.
        status: ok, or the reason it is not (all_hit, separated, too_few, ...).
        n: Number of plants.
        n_hit: Number of hits.
        beta0: Intercept.
        beta1: Slope on x.
        beta2: Second slope (joint models).
        lam: Lapse rate.
        c0: Intercept of γ.
        c1: Slope of γ.
        cov: Covariance of the parameters.
        ll: Log-likelihood.
        theta50: θ50 (covariate units).
        theta90: θ90.
        theta90_uncond: Point where P = 0.9 (lapse models).
        sigma: Spread 1/β1.
        se_ln_theta50: Delta-method SE of ln θ50.
        cov_ref: Reference of the covariate.
        gamma_status: Status of the γ fit.
        flags: Flags of the fit.
    """

    model: str
    status: str
    n: int = 0
    n_hit: float = 0.0
    beta0: float = np.nan
    beta1: float = np.nan
    beta2: float = np.nan
    lam: float = np.nan
    c0: float = np.nan
    c1: float = np.nan
    cov: np.ndarray = field(default=None, repr=False)
    ll: float = np.nan
    theta50: float = np.nan
    theta90: float = np.nan
    theta90_uncond: float = np.nan
    sigma: float = np.nan
    se_ln_theta50: float = np.nan
    cov_ref: float = np.nan
    gamma_status: str = ""
    flags: tuple = ()

    @property
    def params(self):
        """The model coefficients.

        Returns:
            Dict, NaN where the model has none.
        """
        return {
            k: getattr(self, k)
            for k in ("beta0", "beta1", "beta2", "lam", "c0", "c1")
        }


def _clean(x, y, w, *more):
    """Drop rows with a non-finite covariate."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    w = np.ones_like(x) if w is None else np.asarray(w, float).ravel()
    more = [np.asarray(m, float).ravel() for m in more]
    keep = np.isfinite(x) & np.isfinite(y) & (w > 0)
    for m in more:
        keep &= np.isfinite(m)
    return (x[keep], y[keep], w[keep], *[m[keep] for m in more])


def _wmedian(x, w):
    """Weighted median."""
    o = np.argsort(x, kind="stable")
    xs, cw = x[o], np.cumsum(w[o])
    tot = cw[-1]
    lo = xs[np.searchsorted(cw, (tot - 1) / 2.0, side="right")]
    hi = (
        xs[np.searchsorted(cw, tot / 2.0, side="right")] if tot % 2 == 0 else lo
    )
    return 0.5 * (lo + hi)


def _degenerate(x, y, w, min_below):
    """Status decided before fitting.

    All_hit, all_miss, too_few, separated, reverse separation.
    """
    if len(x) == 0:
        return "too_few", np.nan
    if np.all(y >= 1.0):
        return "all_hit", np.nan
    if np.all(y <= 0.0):
        return "all_miss", np.nan
    if min_below is not None and np.sum(w[x < _wmedian(x, w)]) < min_below:
        return "too_few", np.nan
    hits, misses = y > 0.0, y < 1.0
    if x[misses].max() <= x[hits].min():
        return "separated", _xexp(0.5 * (x[misses].max() + x[hits].min()))
    if x[hits].max() <= x[misses].min():
        return "unfit_decreasing", np.nan
    return None, np.nan


def _xexp(v):
    """Exponential in float64."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return float(np.exp(np.float64(v)))


def _point(level_logit, b0, b1):
    """The x at which the logit reaches a level."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return float(
            (np.float64(level_logit) - np.float64(b0)) / np.float64(b1)
        )


def _ll_logistic(X, y, w, beta):
    """Weighted logistic log-likelihood."""
    eta = X @ beta
    return float(np.sum(w * (y * eta - np.logaddexp(0.0, eta))))


def _newton(X, y, w, beta):
    """Newton-Raphson for the logistic model."""
    beta = np.asarray(beta, float)
    ll = _ll_logistic(X, y, w, beta)
    for _ in range(NEWTON_MAX_ITER):
        p = expit(X @ beta)
        info = (X * (w * p * (1.0 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(info, X.T @ (w * (y - p)))
        except np.linalg.LinAlgError:
            return beta, ll, False, None
        if not np.all(np.isfinite(step)):
            return beta, ll, False, None
        t = 1.0
        while True:
            nb = beta + t * step
            nll = _ll_logistic(X, y, w, nb)
            if nll >= ll - 1e-12 * (1.0 + abs(ll)):
                break
            t *= 0.5
            if t < 1e-15:
                return beta, ll, False, None
        dbeta, dll = float(np.max(np.abs(nb - beta))), abs(nll - ll)
        beta, ll = nb, nll
        if dbeta < 1e-10 or (t == 1.0 and dll < 1e-12):
            p = expit(X @ beta)
            if np.max(p * (1.0 - p)) < 1e-6:
                return beta, ll, False, None
            return beta, ll, True, (X * (w * p * (1.0 - p))[:, None]).T @ X
    return beta, ll, False, None


def _inv(m):
    """Inverse of a matrix, or None if singular."""
    try:
        c = np.linalg.inv(m)
        return c if np.all(np.isfinite(c)) else None
    except np.linalg.LinAlgError:
        return None


def _se(g, cov):
    """Delta-method standard error."""
    if cov is None:
        return np.nan
    with np.errstate(over="ignore", invalid="ignore"):
        v = float(np.asarray(g, float) @ cov @ np.asarray(g, float))
    return math.sqrt(v) if v >= 0 else np.nan


def _ln50_gradient(b0, b1, *rest):
    """Gradient of ln θ50 with respect to the parameters."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        b0e = np.float64(b0) + sum(np.float64(c) * r for c, r in rest)
        b1 = np.float64(b1)
        return [-1.0 / b1, b0e / b1**2] + [-r / b1 for _, r in rest]


def _quantities(fit, b0, b1):
    """θ50, θ90 and the SE of ln θ50 of a fit."""
    fit.theta50, fit.theta90 = (
        _xexp(_point(0.0, b0, b1)),
        _xexp(_point(LN9, b0, b1)),
    )
    with np.errstate(divide="ignore", over="ignore"):
        fit.sigma = float(1.0 / abs(np.float64(b1)))
    if fit.cov is not None:
        fit.se_ln_theta50 = _se(_ln50_gradient(b0, b1), fit.cov[:2, :2])


def _start(x):
    """Starting values of the logistic fit."""
    return np.array([-4.0 * float(np.median(x)), 4.0])


def fit_2p(x, y, w=None, min_below=MIN_BELOW_MEDIAN):
    """Two-parameter logistic POD on x.

    Status precedence: all_hit, all_miss, separated, reverse separation
    (unfit_decreasing), too_few, then the fit: unfit_nonconvergence,
    unfit_decreasing (β1 <= 0), ok.

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        y: Outcome per plant: 1 hit, 0 miss.
        w: Weight per plant (default 1).
        min_below: Minimum number of plants below the median covariate (else
            too_few).

    Returns:
        Fit.
    """
    x, y, w = _clean(x, y, w)
    fit = Fit("2P", "", n=len(x), n_hit=float(np.sum(w * y)))
    fit.status, fit.theta50 = _degenerate(x, y, w, min_below)
    if fit.status:
        return fit
    X = np.column_stack([np.ones_like(x), x])
    beta, ll, ok, info = _newton(X, y, w, _start(x))
    fit.beta0, fit.beta1, fit.ll = float(beta[0]), float(beta[1]), ll
    if not ok:
        fit.status = "unfit_nonconvergence"
        return fit
    if fit.beta1 <= 0:
        fit.status = "unfit_decreasing"
        return fit
    fit.status, fit.cov = "ok", _inv(info)
    _quantities(fit, fit.beta0, fit.beta1)
    return fit


def _family_nll(theta, X, y, w, gamma, lapse):
    """Negative log-likelihood and gradient of the lapse or corrected models."""
    k = X.shape[1]
    beta, lam = theta[:k], (theta[k] if lapse else 0.0)
    eta = X @ beta
    psi, psic = expit(eta), expit(-eta)
    a = (1.0 - gamma) * (1.0 - lam)
    P = np.maximum(gamma + a * psi, 1e-300)
    Q = np.maximum((1.0 - gamma) * (psic + lam * psi), 1e-300)
    ll = np.sum(w * (y * np.log(P) + (1.0 - y) * np.log(Q)))
    r = w * (y / P - (1.0 - y) / Q)
    g = X.T @ (r * a * psi * psic)
    if lapse:
        g = np.append(g, np.sum(r * (-(1.0 - gamma) * psi)))
    return -float(ll), -g


def _num_hessian(fun, theta, free):
    """Numerical Hessian."""
    idx = np.flatnonzero(free)
    Hm = np.empty((len(idx), len(idx)))
    for a, j in enumerate(idx):
        h = 1e-5 * max(1.0, abs(theta[j]))
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        Hm[:, a] = (fun(tp)[1][idx] - fun(tm)[1][idx]) / (2.0 * h)
    return 0.5 * (Hm + Hm.T)


def _fit_family(model, x, y, w, X, gamma, lapse, lam_max, start_beta):
    """Fit of the lapse or corrected models by L-BFGS-B."""
    k = X.shape[1]
    fun = lambda th: _family_nll(th, X, y, w, gamma, lapse)
    starts = (
        [np.append(start_beta, l0) for l0 in LAMBDA_STARTS]
        if lapse
        else [np.asarray(start_beta, float)]
    )
    bounds = [(None, None)] * k + ([(0.0, lam_max)] if lapse else [])
    best = None
    for s0 in starts:
        res = minimize(
            fun,
            s0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=LBFGS_OPTIONS,
        )
        if best is None or res.fun < best.fun:
            best = res
    th = best.x
    fit = Fit(
        model, "", n=len(x), n_hit=float(np.sum(w * y)), ll=-float(best.fun)
    )
    fit.beta0, fit.beta1 = float(th[0]), float(th[1])
    if k == 3:
        fit.beta2 = float(th[2])
    if lapse:
        fit.lam = float(th[k])
    grad = fun(th)[1]
    free = np.ones(len(th), bool)
    if lapse and (fit.lam <= 1e-10 or fit.lam >= lam_max - 1e-10):
        free[k] = False
        if fit.lam >= lam_max - 1e-10:
            fit.flags += ("lambda_at_bound",)
    if not (
        best.success or np.max(np.abs(grad[free])) < 1e-6 * max(1.0, len(x))
    ):
        fit.status = "unfit_nonconvergence"
        return fit
    if fit.beta1 <= 0:
        fit.status = "unfit_decreasing"
        return fit
    fit.status = "ok"
    Hm = _num_hessian(fun, th, free)
    cov = _inv(Hm)
    if cov is not None:
        full = np.full((len(th), len(th)), np.nan)
        full[np.ix_(free, free)] = cov
        fit.cov = full
    return fit


def _prefit(model, x, y, w, min_below):
    """Fit with the pre-fit status, or None to fit."""
    st, t50 = _degenerate(x, y, w, min_below)
    return (
        Fit(model, st, n=len(x), n_hit=float(np.sum(w * y)), theta50=t50)
        if st
        else None
    )


def _start_from_2p(x, y, w, min_below):
    """Start (β0, β1) from the 2P fit."""
    base = fit_2p(x, y, w, min_below)
    return (
        np.array([base.beta0, base.beta1]) if base.status == "ok" else _start(x)
    )


def fit_3p(x, y, w=None, lam_max=0.5, min_below=MIN_BELOW_MEDIAN):
    """Three-parameter lapse POD (1 - λ)Ψ.

    θ50 and θ90 are Ψ's midpoint and 90 % point; theta90_uncond is where P = 0.9
    (NaN, flagged theta90_not_reached, if 1 - λ <= 0.9).

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        y: Outcome per plant: 1 hit, 0 miss.
        w: Weight per plant (default 1).
        lam_max: Upper bound of the lapse rate λ.
        min_below: Minimum number of plants below the median covariate (else
            too_few).

    Returns:
        Fit.
    """
    x, y, w = _clean(x, y, w)
    pre = _prefit("3P", x, y, w, min_below)
    if pre is not None:
        return pre
    X = np.column_stack([np.ones_like(x), x])
    fit = _fit_family(
        "3P",
        x,
        y,
        w,
        X,
        np.zeros_like(x),
        True,
        lam_max,
        _start_from_2p(x, y, w, min_below),
    )
    if fit.status == "ok":
        _quantities(fit, fit.beta0, fit.beta1)
        _uncond90(fit)
    return fit


def _uncond90(fit):
    """Point where a lapse model reaches P = 0.9."""
    if 1.0 - fit.lam <= 0.9:
        fit.flags += ("theta90_not_reached",)
        return
    p = 0.9 / (1.0 - fit.lam)
    fit.theta90_uncond = _xexp(
        _point(math.log(p / (1.0 - p)), fit.beta0, fit.beta1)
    )


GAMMA_STEP = 50.0


def gamma_separated(x, yp):
    """Whether the placebo outcomes are separated in x.

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        yp: Placebo hit fraction per plant.

    Returns:
        +1 (chance hits at large x), -1 (at small x) or 0.
    """
    hits, misses = yp > 0.0, yp < 1.0
    if not hits.any() or not misses.any():
        return 0
    if x[misses].max() <= x[hits].min():
        return 1
    return -1 if x[hits].max() <= x[misses].min() else 0


def _gamma_limit(x, yp, w, side):
    """Limit of the γ fit for separated placebo outcomes."""
    a, b = (
        (x[yp < 1.0].max(), x[yp > 0.0].min())
        if side > 0
        else (x[yp > 0.0].max(), x[yp < 1.0].min())
    )
    lo, hi = min(a, b), max(a, b)
    if lo < hi:
        c1 = side * 2.0 * GAMMA_STEP / (hi - lo)
        return -c1 * 0.5 * (lo + hi), c1
    at = x == lo
    q = float(np.sum(w[at] * yp[at]) / np.sum(w[at]))
    others = x[~at]
    if len(others) == 0:
        return math.log(q / (1.0 - q)), 0.0
    c1 = side * GAMMA_STEP / float(np.min(np.abs(others - lo)))
    return math.log(q / (1.0 - q)) - c1 * lo, c1


def fit_gamma(x, yp_frac, n_draws):
    """Fit the chance-match rate γ(x) = logistic(c0 + c1 x) to placebo hits.

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        yp_frac: Placebo hit fraction per plant.
        n_draws: Number of placebo draws (weight).

    Returns:
        (c0, c1, status): ok, zero (no placebo hit, γ = 0), one or
        unfit_nonconvergence.
    """
    x, yp, w = _clean(x, yp_frac, np.full(len(np.ravel(x)), float(n_draws)))
    if len(x) == 0 or np.all(yp <= 0.0):
        return -np.inf, 0.0, "zero"
    if np.all(yp >= 1.0):
        return np.inf, 0.0, "one"
    side = gamma_separated(x, yp)
    if side:
        c0, c1 = _gamma_limit(x, yp, w, side)
        return c0, c1, "ok"
    X = np.column_stack([np.ones_like(x), x])
    beta, _, ok, _ = _newton(X, yp, w, _start(x))
    return (
        (float(beta[0]), float(beta[1]), "ok")
        if ok
        else (np.nan, np.nan, "unfit_nonconvergence")
    )


def gamma_values(x, c0, c1):
    """γ per plant.

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        c0: Intercept.
        c1: Slope.

    Returns:
        Array.
    """
    return expit(c0 + c1 * np.asarray(x, float))


def fit_corrected(
    x, y, gamma, lapse=False, w=None, lam_max=0.5, min_below=MIN_BELOW_MEDIAN
):
    """Chance-corrected POD.

    P = γ + (1 - γ)Ψ, or γ + (1 - γ)(1 - λ)Ψ with a lapse rate.

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        y: Outcome per plant: 1 hit, 0 miss.
        gamma: Chance-match rate γ per plant.
        lapse: Whether the model has a lapse rate λ.
        w: Weight per plant (default 1).
        lam_max: Upper bound of the lapse rate λ.
        min_below: Minimum number of plants below the median covariate (else
            too_few).

    Returns:
        Fit.
    """
    x, y, w, gamma = _clean(x, y, w, gamma)
    model = "CL" if lapse else "C"
    pre = _prefit(model, x, y, w, min_below)
    if pre is not None:
        return pre
    X = np.column_stack([np.ones_like(x), x])
    fit = _fit_family(
        model,
        x,
        y,
        w,
        X,
        gamma,
        lapse,
        lam_max,
        _start_from_2p(x, y, w, min_below),
    )
    if fit.status == "ok":
        _quantities(fit, fit.beta0, fit.beta1)
    return fit


def _as_z(fit):
    """Map a fit on -ln Z back to the distance model."""
    fit.model = "Z" if fit.model in ("2P", "C") else fit.model
    if fit.status == "separated":
        with np.errstate(divide="ignore"):
            fit.theta50 = float(np.float64(1.0) / np.float64(fit.theta50))
        return fit
    if np.isfinite(fit.beta1):
        fit.beta1 = -fit.beta1
    if fit.status == "ok":
        z0, z1 = fit.beta0, fit.beta1
        fit.theta50, fit.theta90 = (
            _xexp(_point(0.0, z0, z1)),
            _xexp(_point(LN9, z0, z1)),
        )
        if fit.cov is not None:
            cov = fit.cov[:2, :2] * np.array([[1.0, -1.0], [-1.0, 1.0]])
            fit.cov = cov
            fit.se_ln_theta50 = _se(_ln50_gradient(z0, z1), cov)
    return fit


def fit_z(z, y, w=None, min_below=MIN_BELOW_MEDIAN):
    """Distance POD logistic(ζ0 + ζ1 ln Z) with ζ1 < 0.

    Args:
        z: Distance covariate ln Z (camera heights).
        y: Outcome per plant: 1 hit, 0 miss.
        w: Weight per plant (default 1).
        min_below: Minimum number of plants below the median covariate (else
            too_few).

    Returns:
        Fit.
    """
    return _as_z(fit_2p(-np.asarray(z, float), y, w, min_below))


def fit_z_corrected(z, y, gamma, w=None, min_below=MIN_BELOW_MEDIAN):
    """Chance-corrected distance POD.

    Args:
        z: Distance covariate ln Z (camera heights).
        y: Outcome per plant: 1 hit, 0 miss.
        gamma: Chance-match rate γ per plant.
        w: Weight per plant (default 1).
        min_below: Minimum number of plants below the median covariate (else
            too_few).

    Returns:
        Fit.
    """
    return _as_z(
        fit_corrected(
            -np.asarray(z, float), y, gamma, False, w, min_below=min_below
        )
    )


def fit_joint(
    x, z_or_gap, y, w=None, lapse=False, lam_max=0.5, min_below=MIN_BELOW_MEDIAN
):
    """Joint size and distance model logistic(β0 + β1 x + β2 v).

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        z_or_gap: Second covariate v (ln Z or the neighbour gap).
        y: Outcome per plant: 1 hit, 0 miss.
        w: Weight per plant (default 1).
        lapse: Whether the model has a lapse rate λ.
        lam_max: Upper bound of the lapse rate λ.
        min_below: Minimum number of plants below the median covariate (else
            too_few).

    Returns:
        Fit.
    """
    x, y, w, v = _clean(x, y, w, z_or_gap)
    pre = _prefit("J", x, y, w, min_below)
    if pre is not None:
        return pre
    fit = Fit("J", "", n=len(x), n_hit=float(np.sum(w * y)))
    X = np.column_stack([np.ones_like(x), x, v])
    start = np.append(_start(x), 0.0)
    if lapse:
        fit = _fit_family(
            "J", x, y, w, X, np.zeros_like(x), True, lam_max, start
        )
    else:
        beta, ll, ok, info = _newton(X, y, w, start)
        fit.beta0, fit.beta1, fit.beta2, fit.ll = (
            float(beta[0]),
            float(beta[1]),
            float(beta[2]),
            ll,
        )
        fit.status = (
            "unfit_nonconvergence"
            if not ok
            else ("unfit_decreasing" if beta[1] <= 0 else "ok")
        )
        fit.cov = _inv(info) if ok else None
    if fit.status == "ok":
        ref = float(np.median(v))
        fit.cov_ref = ref
        b0 = fit.beta0 + fit.beta2 * ref
        fit.theta50, fit.theta90 = (
            _xexp(_point(0.0, b0, fit.beta1)),
            _xexp(_point(LN9, b0, fit.beta1)),
        )
        fit.sigma = 1.0 / fit.beta1
        if fit.cov is not None:
            fit.se_ln_theta50 = _se(
                _ln50_gradient(fit.beta0, fit.beta1, (fit.beta2, ref)),
                fit.cov[:3, :3],
            )
    return fit


def iso_theta50(x, y, w=None):
    """Isotonic θ50: where a non-decreasing fit of y on x first reaches 0.5.

    Args:
        x: Covariate per plant: ln θ (T, mrad) or ln of the size in input pixels
            (W).
        y: Outcome per plant: 1 hit, 0 miss.
        w: Weight per plant (default 1).

    Returns:
        (value, state): ok; left (already 0.5 at the smallest plant, an upper
        bound); right (never reached, a lower bound); empty.
    """
    x, y, w = _clean(x, y, w)
    if len(x) == 0:
        return np.nan, "empty"
    iso = IsotonicRegression(
        increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip"
    )
    iso.fit(x, y, sample_weight=w)
    xs = np.unique(x)
    fx = iso.predict(xs)
    j = int(np.argmax(fx >= 0.5)) if np.any(fx >= 0.5) else -1
    if j < 0:
        return math.exp(xs[-1]), "right"
    if j == 0:
        return math.exp(xs[0]), "left"
    xstar = xs[j - 1] + (0.5 - fx[j - 1]) / (fx[j] - fx[j - 1]) * (
        xs[j] - xs[j - 1]
    )
    return math.exp(xstar), "ok"


def _groups(x_all, ids, k):
    """Indices of the smallest and largest tenth of the plants."""
    keys = (
        (np.arange(len(x_all)), x_all)
        if ids is None
        else (np.asarray(ids), x_all)
    )
    o = np.lexsort(keys)
    return o[:k], o[len(o) - k :]


def corrected_group_recalls(x_all, y, yp, ids=None):
    """Chance-corrected recalls.

    R - r_p) / (1 - r_p) of the smallest and largest tenth.

    Args:
        x_all: Covariate of every plant.
        y: Outcome per plant: 1 hit, 0 miss.
        yp: Per-plant placebo hit fraction.
        ids: Plant ids for stable ordering.

    Returns:
        (small, large).
    """
    x_all, y, yp = (np.asarray(a, float).ravel() for a in (x_all, y, yp))
    k = math.ceil(0.1 * len(x_all))
    out = []
    for g in _groups(x_all, ids, k):
        r, rp = float(np.mean(y[g])), float(np.mean(yp[g]))
        out.append((r - rp) / (1.0 - rp) if rp < 1.0 else np.nan)
    return tuple(out)


def censor_detail(
    fit, x_all, y, rule="theta", corrected_recalls=None, ids=None
):
    """Censoring of one fit against the range of the reference labels.

    θ: left (an upper bound) if θ50 < p5 or the smallest tenth has recall >=
    0.5; right (a lower bound) if θ50 > p95 or the largest tenth has recall <
    0.5. Distance: the mirror rules. Both, or no fit: indeterminate. The
    recorded value is ln p5 or ln p95 (ln p10 or ln p90 when only the recall
    rule fired and the estimate lies inside).

    Args:
        fit: A fit (Fit).
        x_all: Covariate of every plant.
        y: Outcome per plant: 1 hit, 0 miss.
        rule: "theta" or "z".
        corrected_recalls: Corrected (small, large) recalls for the corrected
            models.
        ids: Plant ids for stable ordering.

    Returns:
        Dict with the censoring state, trigger, recorded ln value and bound
        type.
    """
    xa = np.asarray(x_all, float).ravel()
    ya = np.asarray(y, float).ravel()
    v = np.exp(xa)
    n = len(v)
    out = dict(
        state="indeterminate",
        recorded_ln=np.nan,
        bound_type="indeterminate",
        trigger="",
    )
    if n == 0:
        return dict(
            out, p5=np.nan, p95=np.nan, recall_small=np.nan, recall_large=np.nan
        )
    p5, p10, p90, p95 = np.percentile(v, [5, 10, 90, 95])
    small, large = _groups(xa, ids, math.ceil(0.1 * n))
    r_small, r_large = (
        (float(np.mean(ya[small])), float(np.mean(ya[large])))
        if corrected_recalls is None
        else corrected_recalls
    )
    out.update(
        p5=float(p5), p95=float(p95), recall_small=r_small, recall_large=r_large
    )
    low_state, high_state = (
        ("left", "right") if rule == "theta" else ("near", "far")
    )
    low = dict(state=low_state, bound_type="upper")
    high = dict(state=high_state, bound_type="lower")
    if fit.status == "all_hit":
        return dict(
            out,
            **(low if rule == "theta" else high),
            recorded_ln=math.log(p5 if rule == "theta" else p95),
            trigger="all_hit",
        )
    if fit.status == "all_miss":
        return dict(
            out,
            **(high if rule == "theta" else low),
            recorded_ln=math.log(p95 if rule == "theta" else p5),
            trigger="all_miss",
        )
    if fit.status not in ("ok", "separated"):
        return dict(out, trigger=fit.status)
    est = fit.theta50
    if math.isnan(est):
        return dict(out, trigger="non_finite")
    if rule == "theta":
        low_est, low_rec = est < p5, r_small >= 0.5
        high_est, high_rec = est > p95, r_large < 0.5
    else:
        low_est, low_rec = est < p5, r_small < 0.5
        high_est, high_rec = est > p95, r_large >= 0.5
    is_low, is_high = low_est or low_rec, high_est or high_rec
    if is_low and is_high:
        return dict(out, trigger="both")
    if is_low:
        rec = p5 if low_est else p10
        return dict(
            out,
            **low,
            recorded_ln=math.log(rec),
            trigger="estimate" if low_est else "recall",
        )
    if is_high:
        rec = p95 if high_est else p90
        return dict(
            out,
            **high,
            recorded_ln=math.log(rec),
            trigger="estimate" if high_est else "recall",
        )
    return dict(
        out, state="exact", bound_type="exact", recorded_ln=math.log(est)
    )


def iso_censor(value, state):
    """Censoring of an isotonic θ50.

    Args:
        value: θ50.
        state: State of iso_theta50.

    Returns:
        (state, recorded ln value, bound type).
    """
    if state == "empty":
        return "indeterminate", np.nan, "indeterminate"
    return (
        ("exact" if state == "ok" else state),
        math.log(value),
        {"ok": "exact", "left": "upper", "right": "lower"}[state],
    )


@dataclass
class FrameDets:
    """Detections of one frame for the per-bin evaluation.

    Attributes:
        image_id: Frame.
        conf: Confidences.
        boxes: Boxes.
        plants: Plant-table rows.
        mask: Scoring mask.
        size: (W, H).
        f: Native focal length.
        f_in: 1x focal length.
    """

    image_id: str
    conf: np.ndarray
    boxes: np.ndarray
    plants: pd.DataFrame
    mask: object
    size: tuple
    f: float
    f_in: float


def frames_from_cache(cache, plants, masks, frame_rows):
    """FrameDets of every frame of a cell.

    Args:
        cache: One scored cell (match.ScoreCache).
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        masks: Scoring masks by image_id (match.scoring_masks).
        frame_rows: frames.csv rows by image_id.

    Returns:
        List of FrameDets.
    """
    a = cache.arrays
    out = []
    for iid in a["frames"]:
        sel = a["det_image"] == iid
        fr = frame_rows[iid]
        out.append(
            FrameDets(
                str(iid),
                a["det_conf"][sel].astype(float),
                a["det_box"][sel],
                plants[plants["image_id"] == iid],
                masks[iid],
                (float(fr["width"]), float(fr["height"])),
                float(fr["f_px"]),
                float(fr["f_px"]) / match.S_IN[fr["campaign"]],
            )
        )
    return out


def detection_theta_bins(fr):
    """Size bin of each detection from its bottom and top centres.

    Args:
        fr: FrameDets.

    Returns:
        Bin per detection.
    """
    b = np.asarray(fr.boxes, float).reshape(-1, 4)
    top = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 1]])
    th = match.ray_angles_mrad(
        match.bottom_centre(b), top, fr.f, fr.size[0] / 2, fr.size[1] / 2
    )
    return theta_bins(th, np.full(len(th), fr.f_in))


def bin_outcomes(frames, b, thr=0.5):
    """COCO-style evaluation of one size bin.

    Targets are the eligible plants of the bin; other plants and ignore marks
    absorb detections. Greedy by confidence at IoU >= thr.

    Args:
        frames: FrameDets of a cell's frames.
        b: Size bin.
        thr: IoU threshold.

    Returns:
        (confidences, true-positive flags, number of targets).
    """
    confs, tps, n_t = [], [], 0
    for fr in frames:
        gt = fr.plants[fr.plants["role"] == "gt"]
        ign_marks = match.plant_boxes(fr.plants[fr.plants["role"] != "gt"])
        targets = match.plant_boxes(gt[gt["theta_bin"] == b])
        ign_gt = np.vstack(
            [match.plant_boxes(gt[gt["theta_bin"] != b]), ign_marks]
        )
        n_t += len(targets)
        conf = np.asarray(fr.conf, float)
        if len(conf) == 0:
            continue
        Mt, Mi = (
            match.iou_matrix(fr.boxes, targets),
            match.iou_matrix(fr.boxes, ign_gt),
        )
        _, neutral = match.neutral_flags(fr.boxes, ign_marks, fr.mask)
        dbin = detection_theta_bins(fr)
        used = np.zeros(len(targets), bool)
        for d in processing_order(conf):
            c = (Mt[d] >= thr) & ~used
            if c.any():
                used[int(np.argmax(np.where(c, Mt[d], -1.0)))] = True
                confs.append(conf[d])
                tps.append(True)
            elif not ((Mi[d] >= thr).any() or neutral[d] or dbin[d] != b):
                confs.append(conf[d])
                tps.append(False)
    return np.asarray(confs, float), np.asarray(tps, bool), n_t


def ap_101(conf, tp, n_targets):
    """COCO 101-point interpolated AP.

    Args:
        conf: Detection confidences (n,).
        tp: True-positive flag per detection.
        n_targets: Number of targets.

    Returns:
        AP, NaN without targets.
    """
    if n_targets == 0:
        return np.nan
    o = np.argsort(-np.asarray(conf, float), kind="mergesort")
    tp = np.asarray(tp, bool)[o]
    tps, fps = np.cumsum(tp), np.cumsum(~tp)
    rc = tps / n_targets
    pr = np.maximum.accumulate((tps / np.maximum(tps + fps, 1))[::-1])[::-1]
    inds = np.searchsorted(rc, np.linspace(0.0, 1.0, 101), side="left")
    q = np.where(
        inds < len(pr),
        pr[np.minimum(inds, len(pr) - 1)] if len(pr) else 0.0,
        0.0,
    )
    return float(np.mean(q))


def ap50_bins(frames, bins=None):
    """AP50 per size bin over a cell's frames.

    Args:
        frames: FrameDets of a cell's frames.
        bins: Bins (default all).

    Returns:
        {bin: AP}.
    """
    bins = range(len(THETA_EDGES_T) - 1) if bins is None else bins
    return {b: ap_101(*bin_outcomes(frames, b)) for b in bins}


def _covariate(pl, campaign):
    """Covariate of plant-table rows and its unit."""
    th = pl["theta_mrad"].to_numpy(float)
    if campaign == "W":
        return np.log(th * pl["f_in"].to_numpy(float) / 1000.0), "px"
    return np.log(th), "mrad"


def _theta_record(fit, cen, flags=()):
    """Row of fits_theta for one fit."""
    r = {
        k: getattr(fit, k)
        for k in (
            "n",
            "n_hit",
            "beta0",
            "beta1",
            "beta2",
            "lam",
            "c0",
            "c1",
            "ll",
            "status",
            "gamma_status",
            "theta50",
            "theta90",
            "theta90_uncond",
            "sigma",
            "se_ln_theta50",
            "cov_ref",
        )
    }
    r.update(
        {
            k: cen.get(k, np.nan)
            for k in (
                "p5",
                "p95",
                "recall_small",
                "recall_large",
                "recorded_ln",
            )
        }
    )
    r.update(
        censor_state=cen.get("state", ""),
        bound_type=cen.get("bound_type", ""),
        flags="|".join(tuple(fit.flags) + tuple(flags)),
    )
    return r


def _z_record(fit, cen):
    """Row of fits_z for one fit."""
    r = {
        k: getattr(fit, k)
        for k in (
            "n",
            "n_hit",
            "beta0",
            "beta1",
            "lam",
            "c0",
            "c1",
            "ll",
            "status",
            "gamma_status",
            "sigma",
        )
    }
    r.update(
        z50=fit.theta50,
        z90=fit.theta90,
        se_ln_z50=fit.se_ln_theta50,
        p5_z=cen.get("p5", np.nan),
        p95_z=cen.get("p95", np.nan),
        recall_near=cen.get("recall_small", np.nan),
        recall_far=cen.get("recall_large", np.nan),
        censor_state=cen.get("state", ""),
        recorded_ln=cen.get("recorded_ln", np.nan),
        bound_type=cen.get("bound_type", ""),
        flags="|".join(fit.flags),
    )
    return r


def _placebo_fraction(arrays, variant, matcher, tau):
    """Placebo hit fraction per plant at τ."""
    key = f"mc_pl_{variant}_{matcher}"
    if key not in arrays:
        return None, 0
    mp = arrays[key].astype(float)
    return np.mean(mp >= tau, axis=0), mp.shape[0]


def _corrected(x, y, yp, R, ids, z_rule):
    """Chance-corrected fit and its censoring."""
    c0, c1, gst = fit_gamma(x, yp, R)
    if gst in ("zero", "ok"):
        gamma = gamma_values(x, c0, c1)
        fit = (
            fit_z_corrected(x, y, gamma)
            if z_rule
            else fit_corrected(x, y, gamma)
        )
    else:
        fit = Fit(
            "Z" if z_rule else "C",
            "unfit_gamma",
            n=len(x),
            n_hit=float(np.sum(y)),
        )
    fit.c0, fit.c1, fit.gamma_status = c0, c1, gst
    if gst == "ok" and gamma_separated(
        np.asarray(x, float), np.asarray(yp, float)
    ):
        fit.flags += ("gamma_limit",)
    cen = censor_detail(
        fit,
        x,
        y,
        "z" if z_rule else "theta",
        corrected_group_recalls(x, y, yp, ids),
        ids,
    )
    return fit, cen


def pod_cell(cache, plants, taus, cfg=None):
    """All fits of one cell.

    For each operating point and matcher: 2P, 3P, isotonic, distance, joint and
    height-tertile fits, and the chance-corrected fits, each with its censoring.

    Args:
        cache: One scored cell (match.ScoreCache).
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        taus: Operating points (cell_taus).
        cfg: Optional {"plan": ...} to override the fits.

    Returns:
        (theta rows, z rows).

    Raises:
        ValueError: For an unknown model in the plan.
    """
    cfg = cfg or {}
    plan = cfg.get("plan", DEFAULT_PLAN)
    a, k, meta = cache.arrays, cache.key, cache.meta
    pl = plants.set_index("plant_id").loc[a["plant_id"]].reset_index()
    x, x_unit = _covariate(pl, k["campaign"])
    ids = pl["plant_id"].to_numpy(str)
    zh = pl["Z_h"].to_numpy(float)
    zvalid = pl["valid_ground"].to_numpy(bool) & (zh > 0)
    z = np.log(np.where(zvalid, zh, 1.0))
    gap = pl["gap_input_px"].to_numpy(float)
    gvalid = np.isfinite(gap) & (gap > 0)
    tert = pl["hp_tertile"].to_numpy(float)
    theta_rows, z_rows = [], []
    for (rule, op), t in taus.items():
        family = (
            "strict"
            if rule == "strict"
            else ("fixed" if op.startswith("tau") else "neutral")
        )
        base = dict(
            campaign=k["campaign"],
            unit=k["unit"],
            arm=k["arm"],
            seed=k["seed"],
            input=k["input"],
            merge=k["merge"],
            variant=k.get("variant") or "",
            gtset=meta.get("gtset", ""),
            floor=meta.get("floor_t", np.nan),
            ignore_rule=rule,
            op=op,
            tau=t["tau"],
            tertile="",
            x_unit=x_unit,
            fp_star=t["fp_star"],
            fp_per_frame=t["fp_per_frame"],
            fp_unreachable=t["flag"] == "fp_unreachable",
        )
        for matcher, models in plan.get(family, {}).items():
            y = (a[f"mc_{matcher}"].astype(float) >= t["tau"]).astype(float)
            for spec in models:
                name, _, var = spec.partition(":")
                key = dict(base, matcher=matcher)
                if name in ("2P", "3P"):
                    fit = (fit_2p if name == "2P" else fit_3p)(x, y)
                    theta_rows.append(
                        dict(
                            key,
                            bound="raw",
                            model=name,
                            **_theta_record(
                                fit, censor_detail(fit, x, y, ids=ids)
                            ),
                        )
                    )
                elif name == "ISO":
                    val, st = iso_theta50(x, y)
                    cs, rec, bt = iso_censor(val, st)
                    theta_rows.append(
                        dict(
                            key,
                            bound="raw",
                            model="ISO",
                            n=len(x),
                            n_hit=float(y.sum()),
                            status=st,
                            theta50=val,
                            censor_state=cs,
                            recorded_ln=rec,
                            bound_type=bt,
                        )
                    )
                elif name == "Z":
                    fit = fit_z(z[zvalid], y[zvalid])
                    z_rows.append(
                        dict(
                            key,
                            bound="raw",
                            model="Z",
                            **_z_record(
                                fit,
                                censor_detail(
                                    fit,
                                    z[zvalid],
                                    y[zvalid],
                                    "z",
                                    ids=ids[zvalid],
                                ),
                            ),
                        )
                    )
                elif name in ("J", "Jgap"):
                    v, s = (
                        (z, zvalid)
                        if name == "J"
                        else (np.log(np.where(gvalid, gap, 1.0)), gvalid)
                    )
                    fit = fit_joint(x[s], v[s], y[s])
                    theta_rows.append(
                        dict(
                            key,
                            bound="raw",
                            model=name,
                            **_theta_record(fit, {}),
                        )
                    )
                elif name == "TERT":
                    for q in (1, 2, 3):
                        s = tert == q
                        fit = fit_2p(x[s], y[s])
                        theta_rows.append(
                            dict(
                                key,
                                bound="raw",
                                model="2P",
                                tertile=q,
                                **_theta_record(
                                    fit,
                                    censor_detail(fit, x[s], y[s], ids=ids[s]),
                                ),
                            )
                        )
                        sz = s & zvalid
                        fz = fit_z(z[sz], y[sz])
                        z_rows.append(
                            dict(
                                key,
                                bound="raw",
                                model="Z",
                                tertile=q,
                                **_z_record(
                                    fz,
                                    censor_detail(
                                        fz, z[sz], y[sz], "z", ids=ids[sz]
                                    ),
                                ),
                            )
                        )
                elif name in ("C", "ZC"):
                    yp, R = _placebo_fraction(a, var, matcher, t["tau"])
                    if yp is None:
                        continue
                    bound = (
                        "corrected" if var == "label1" else f"corrected_{var}"
                    )
                    if name == "C":
                        fit, cen = _corrected(x, y, yp, R, ids, False)
                        theta_rows.append(
                            dict(
                                key,
                                bound=bound,
                                model="C",
                                **_theta_record(fit, cen),
                            )
                        )
                    else:
                        fit, cen = _corrected(
                            z[zvalid],
                            y[zvalid],
                            yp[zvalid],
                            R,
                            ids[zvalid],
                            True,
                        )
                        z_rows.append(
                            dict(
                                key,
                                bound=bound,
                                model="Z",
                                **_z_record(fit, cen),
                            )
                        )
                else:
                    raise ValueError(f"unknown model {spec!r} in the fit plan")
    return theta_rows, z_rows


def fit_tables(theta_rows, z_rows):
    """Tables of the fit rows with the declared column order.

    Args:
        theta_rows: Rows against plant size.
        z_rows: Rows against distance.

    Returns:
        (fits_theta, fits_z) DataFrames.
    """
    th = pd.DataFrame(theta_rows).reindex(
        columns=list(FIT_KEY) + list(FIT_THETA_VALUES)
    )
    zz = pd.DataFrame(z_rows).reindex(
        columns=list(FIT_KEY) + list(FIT_Z_VALUES)
    )
    return th, zz
