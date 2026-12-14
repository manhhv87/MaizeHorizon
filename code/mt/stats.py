"""Statistics over fields, the four tests and the result tables.

Unit values: per held-out field, the mean over seeds of a fitted quantity (ln
θ50, ln Z50, ...) at the FP-matched operating points, with a bound type (exact,
upper, lower, indeterminate) carried from the censoring. Contrasts between arms
are differences of unit values with their bound algebra. Each test is read under
several readings (raw and chance-corrected; IoU 0.3, IoU 0.5 and gap-gated
matching; FP-matched and, when triggered, fixed τ) and decided by one-sided
t-tests over fields with Holm's procedure, a refutation guard and outcome
categories. Also: the dose-response slope b and θ50 relative to the label floor,
the annotator comparison, the decomposition of A's 8K plants, frame bootstrap
intervals, and the tables written by score_run.
"""

import gzip
import hashlib
import io
import itertools
import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.optimize import minimize
from scipy.special import log_ndtr

from mt import boxmatch, labels, match, pod
from mt.geom import h_m as camera_h_m

MAGNITUDE = 1.15
LN_M = math.log(MAGNITUDE)
ALPHA = 0.05
Z975 = float(sps.norm.ppf(0.975))
MIN_UNITS = 5
MIN_POSITIVE_UNITS = 5
GUARD_MIN_EXACT = 6
MIN_SEEDS = 2
FLOOR_PRIMARY = 6.0
BOOT_B = 1000
PLACEBO_R = match.PLACEBO_R
BOUND_TYPES = ("exact", "upper", "lower", "indeterminate")
FP_OPS = tuple(pod.op_name(m) for m in pod.MS)
FIXED_OP = f"tau{pod.FIXED_TAU:g}"
OP_FAMILIES = {"fp": FP_OPS, FIXED_OP: (FIXED_OP,)}
GUARD_READINGS = (
    ("raw", "iou30"),
    ("corrected", "iou30"),
    ("raw", "iou50"),
    ("corrected", "iou50"),
)
GUARD_READINGS_FIXED = tuple((b, m, FIXED_OP) for b, m in GUARD_READINGS)
NB_RATIO = {"T": 1.0 / 6.0, "W": 1.0 / 2.0}
T_UNITS = ("A", "B", "C", "r2", "r3", "r7", "r8")
W_UNITS = ("WA", "WBC", "WD")
INPUTS = {
    "1x": ("p1x", "none"),
    "2x": ("p2x", "gated"),
    "h2x": ("ph2x", "gated"),
}
CONTRASTS = {
    "E1": (("D_1920", "1x"), ("F", "1x"), "primary"),
    "E1_2x": (("D_1920", "2x"), ("F", "2x"), "descriptive"),
    "P2D": (("D3", "1x"), ("R3", "1x"), "primary"),
    "ID2": (("D_1920", "1x"), ("R_1920", "1x"), "descriptive"),
    "dP3": (("D3", "2x"), ("F", "1x"), "primary"),
    "dP4": (("D3rem", "h2x"), ("F", "1x"), "primary"),
    "Lambda": (("D3", "2x"), ("F", "2x"), "descriptive"),
    "ML": (("D3", "1x"), ("F", "1x"), "prerequisite"),
    "D3bg_D3": (("D3_bg", "1x"), ("D3", "1x"), "secondary"),
    "D1920bg_D1920": (("D_1920_bg", "1x"), ("D_1920", "1x"), "secondary"),
    "E1_bg": (("D_1920_bg", "1x"), ("F", "1x"), "secondary"),
    "DZ_RZ": (("D_Z", "1x"), ("R_Z", "1x"), "secondary"),
    "F2x_F1x": (("F", "2x"), ("F", "1x"), "secondary"),
}
RATIOS = {
    "R": (("D3", "1x"), ("D3", "2x")),
    "R_rem": (("D3", "1x"), ("D3rem", "h2x")),
}
CLAIMS = {
    "P1": ("E1", "greater", 0.0),
    "P2": ("P2D", "greater", 0.0),
    "NI3": ("dP3", "less", LN_M),
    "INF3": ("dP3", "greater", 0.0),
    "NI4": ("dP4", "less", LN_M),
    "INF4": ("dP4", "greater", 0.0),
}
H3_CLAIMS = ("NI3", "INF3", "NI4", "INF4")
FAMILY = {
    "A": ("P1", "NI3", "INF3", "NI4", "INF4"),
    "B": ("P1", "P2", "NI3", "INF3", "NI4", "INF4"),
}
COPRIMARY_OF = {
    "P1": ("P1",),
    "P2": ("P2",),
    "NI3": ("P3",),
    "INF3": ("P3",),
    "NI4": ("P4",),
    "INF4": ("P4",),
    "ML": ("P3", "P4"),
}
T_RUNGS = {"D1": 15.0, "D2": 21.0, "D3": 30.0, "D4": 42.0, "D5": 60.0}
W_RUNGS = {"D1": 20.25, "D2": 28.35, "D3": 40.5}
NA_H3 = "n/a: no loss to recover"
H3_CATEGORY = {
    (True, False): "substitutes",
    (True, True): "partial",
    (False, True): "does not substitute",
    (False, False): "inconclusive",
}
OPTIMISTIC = "optimistic (frames share plants)"
W_CONSISTENT = "consistent in direction in a second campaign"
W_ERROR = "1/8 (exact if the 3 units are independent)"
SIGN_FLIP_MAX_N = 20
PI_T_QUANTILE = 0.975
PI_OK, PI_NOT_COMPUTABLE = "ok", "not computable"


@dataclass(frozen=True)
class TResult:
    """One-sample t-test on per-field values.

    Attributes:
        n: Number of values.
        mean: Mean.
        sd: Standard deviation (ddof 1).
        se: Standard error.
        t: t statistic.
        df: Degrees of freedom.
        p: One-sided p.
        lb95: One-sided 95 % lower bound.
        ub95: One-sided 95 % upper bound.
        lo95: Two-sided 95 % lower limit.
        hi95: Two-sided 95 % upper limit.
    """

    n: int
    mean: float
    sd: float
    se: float
    t: float
    df: int
    p: float
    lb95: float
    ub95: float
    lo95: float
    hi95: float


def _finite(c):
    """Finite values as a float array."""
    x = np.asarray(c, float).ravel()
    if not np.all(np.isfinite(x)):
        raise ValueError(
            "unit values must be finite (drop indeterminate units before"
            " testing)"
        )
    return x


def _t_core(x, mu0, alternative, se_factor=1.0):
    """t-test with an optional inflation of the standard error."""
    if alternative not in ("greater", "less"):
        raise ValueError(
            f"alternative must be 'greater' or 'less', not {alternative!r}"
        )
    nan, n = float("nan"), len(x)
    if n == 0:
        return TResult(0, nan, nan, nan, nan, 0, nan, nan, nan, nan, nan)
    mean = float(np.mean(x))
    if n < 2:
        return TResult(n, mean, nan, nan, nan, 0, nan, nan, nan, nan, nan)
    sd = float(np.std(x, ddof=1))
    se, df = se_factor * sd / math.sqrt(n), n - 1
    q95, q975 = float(sps.t.ppf(0.95, df)), float(sps.t.ppf(0.975, df))
    if se == 0.0:
        on_alt = mean > mu0 if alternative == "greater" else mean < mu0
        t, p = (
            (0.0 if mean == mu0 else math.copysign(math.inf, mean - mu0)),
            (0.0 if on_alt else 1.0),
        )
    else:
        t = (mean - mu0) / se
        p = (
            float(sps.t.sf(t, df))
            if alternative == "greater"
            else float(sps.t.cdf(t, df))
        )
    return TResult(
        n,
        mean,
        sd,
        se,
        t,
        df,
        p,
        mean - q95 * se,
        mean + q95 * se,
        mean - q975 * se,
        mean + q975 * se,
    )


def one_sample_t(c, mu0=0.0, alternative="greater"):
    """One-sample t-test.

    Args:
        c: Per-field values of a contrast.
        mu0: Value of the mean under the null hypothesis.
        alternative: "greater" or "less": the one-sided alternative.

    Returns:
        TResult.
    """
    return _t_core(_finite(c), float(mu0), alternative)


def nb_factor(J, ratio):
    """Inflation of the standard error by the Nadeau-Bengio correction.

    √(1 + J·ratio).

    Args:
        J: Number of field values.
        ratio: n_test/n_train of the leave-one-field-out design.

    Returns:
        Factor.
    """
    return math.sqrt(1.0 + J * ratio)


def nadeau_bengio(c, ratio, mu0=0.0, alternative="greater"):
    """t-test with the Nadeau-Bengio correction for overlapping training sets.

    Reported only.

    Args:
        c: Per-field values of a contrast.
        ratio: n_test/n_train of the leave-one-field-out design.
        mu0: Value of the mean under the null hypothesis.
        alternative: "greater" or "less": the one-sided alternative.

    Returns:
        TResult.
    """
    x = _finite(c)
    return _t_core(
        x,
        float(mu0),
        alternative,
        nb_factor(len(x), ratio) if len(x) >= 2 else 1.0,
    )


def sign_flip_p(c, mu0=0.0, alternative="greater"):
    """Exact one-sided sign-flip p of the mean.

    Args:
        c: Per-field values of a contrast.
        mu0: Value of the mean under the null hypothesis.
        alternative: "greater" or "less": the one-sided alternative.

    Returns:
        p (at least 1/2^n).

    Raises:
        ValueError: Without values.
    """
    d = _finite(c) - float(mu0)
    n = len(d)
    if n == 0:
        return float("nan")
    if n > SIGN_FLIP_MAX_N:
        raise ValueError(
            f"sign-flip enumeration of 2^{n} vectors refused (n >"
            f" {SIGN_FLIP_MAX_N})"
        )
    signs = 1.0 - 2.0 * (
        (np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1
    )
    s = signs @ d
    tol = 1e-12 * (1.0 + float(np.abs(d).sum()))
    hits = s >= s[0] - tol if alternative == "greater" else s <= s[0] + tol
    return float(np.count_nonzero(hits)) / 2**n


def fixed_field(c, var_u):
    """Fixed-field interval over these fields: mean ± 1.96·√(Σ var_u)/J.

    Args:
        c: Per-field values of a contrast.
        var_u: Variance of each field's value.

    Returns:
        Dict with mean, se, lo95, hi95.

    Raises:
        ValueError: If the lengths differ or no value is finite.
    """
    c, v = _finite(c), _finite(var_u)
    J = len(c)
    if J == 0 or len(v) != J:
        raise ValueError("fixed_field needs one variance per unit value")
    mean, se = float(c.mean()), math.sqrt(float(v.sum())) / J
    return dict(n=J, mean=mean, se=se, lo=mean - Z975 * se, hi=mean + Z975 * se)


def prediction_interval(rows):
    """95 % prediction interval for a new field: ȳ ± t·s·√(1 + 1/n).

    Args:
        rows: Per-field rows (unit, value, bound type).

    Returns:
        Dict with lo, hi, status and reason.

    Raises:
        ValueError: For malformed rows.
    """
    units = [str(u) for u, _, _ in rows]
    if len(set(units)) != len(units):
        raise ValueError(
            f"prediction_interval needs one value per unit, got {units}"
        )
    nan = float("nan")
    out = dict(
        status=PI_NOT_COMPUTABLE,
        reason="",
        n=len(units),
        mean=nan,
        sd=nan,
        t=nan,
        half_width=nan,
        lo=nan,
        hi=nan,
    )
    bounds = [f"{u} ({bt})" for u, _, bt in rows if bt in ("upper", "lower")]
    other = [
        f"{u} ({'not finite' if bt == 'exact' else bt})"
        for u, v, bt in rows
        if bt not in ("upper", "lower")
        and not (bt == "exact" and v is not None and np.isfinite(v))
    ]
    why = (
        (
            [f"censored unit values (bounds): {', '.join(bounds)}"]
            if bounds
            else []
        )
        + ([f"no exact value: {', '.join(other)}"] if other else [])
        + ([f"fewer than 2 units (n = {len(units)})"] if len(units) < 2 else [])
    )
    if why:
        return dict(out, reason="; ".join(why))
    y = np.array([float(v) for _, v, _ in rows])
    n, mean, sd = len(y), float(y.mean()), float(np.std(y, ddof=1))
    t = float(sps.t.ppf(PI_T_QUANTILE, n - 1))
    half = t * sd * math.sqrt(1.0 + 1.0 / n)
    return dict(
        out,
        status=PI_OK,
        mean=mean,
        sd=sd,
        t=t,
        half_width=half,
        lo=mean - half,
        hi=mean + half,
    )


def _exp_or_inf(x):
    """exp, inf on overflow."""
    return math.exp(x) if x < 709.0 else math.inf


def pi_ratio(pi):
    """A prediction interval on the ln scale as a ratio.

    Args:
        pi: Result of prediction_interval.

    Returns:
        (exp lo, exp hi).
    """
    if pi["status"] != PI_OK:
        return float("nan"), float("nan")
    return _exp_or_inf(pi["lo"]), _exp_or_inf(pi["hi"])


def _pi_fields(pi, prefix="pi95", suffix="", ratio=False):
    """Columns of a prediction interval for the tables."""
    out = {f"{prefix}_lo{suffix}": pi["lo"], f"{prefix}_hi{suffix}": pi["hi"]}
    if ratio:
        out[f"{prefix}_ratio_lo"], out[f"{prefix}_ratio_hi"] = pi_ratio(pi)
    out[f"{prefix}_status"], out[f"{prefix}_reason"] = (
        pi["status"],
        pi["reason"],
    )
    return out


def _tobit_ll_grad(theta, x, kind):
    """Log-likelihood and gradient of the censored-normal model."""
    mu, s = theta
    with np.errstate(all="ignore"):
        sig = math.exp(min(s, 700.0))
        z = (x - mu) / sig
        ex, lo, up = kind == 0, kind == 1, kind == 2
        ll = float(
            np.sum(-0.5 * z[ex] ** 2 - s - 0.5 * math.log(2.0 * math.pi))
        )
        gmu, gs = float(np.sum(z[ex])) / sig, float(np.sum(z[ex] ** 2 - 1.0))
        logphi = -0.5 * z**2 - 0.5 * math.log(2.0 * math.pi)
        for sel, sign in ((lo, -1.0), (up, 1.0)):
            if sel.any():
                lc = log_ndtr(sign * z[sel])
                lam = np.exp(logphi[sel] - lc)
                ll += float(np.sum(lc))
                gmu -= sign * float(np.sum(lam)) / sig
                gs -= sign * float(np.sum(lam * z[sel]))
    if not math.isfinite(ll):
        return -math.inf, np.array([np.nan, np.nan])
    return ll, np.array([gmu, gs])


TOBIT_GRAD_TOL = 1e-7


def _newton_polish(fun, theta, max_iter=50):
    """Newton steps to polish a maximum."""
    ll, g = fun(theta)
    for _ in range(max_iter):
        H = _num_jacobian(lambda th: fun(th)[1], theta)
        if not np.all(np.isfinite(H)) or np.any(np.linalg.eigvalsh(H) >= 0):
            break
        step = -np.linalg.solve(H, g)
        t = 1.0
        while t >= 1e-12:
            nll, ng = fun(theta + t * step)
            if nll >= ll:
                theta, ll, g = theta + t * step, nll, ng
                break
            t *= 0.5
        else:
            break
        if np.max(np.abs(t * step)) < 1e-14:
            break
    return theta


def tobit_mean(values, bound_types):
    """Censored-normal.

    Tobit) estimate of the mean of per-field contrasts (a sensitivity check.

    Args:
        values: Per-field values (recorded bounds for censored ones).
        bound_types: Their bound types.

    Returns:
        Dict with the mean, its interval and the counts by type.
    """
    v = np.asarray(values, float).ravel()
    bt = np.asarray(bound_types, object).ravel()
    keep = np.isin(bt, ("exact", "lower", "upper")) & np.isfinite(v)
    x = v[keep]
    kind = np.select([bt[keep] == "exact", bt[keep] == "lower"], [0, 1], 2)
    nan = float("nan")
    out = dict(
        n=int(keep.sum()),
        n_exact=int((kind == 0).sum()),
        n_lower=int((kind == 1).sum()),
        n_upper=int((kind == 2).sum()),
        n_dropped=int((~keep).sum()),
        mu=nan,
        sigma=nan,
        se=nan,
        lo=nan,
        hi=nan,
        loglik=nan,
        status="insufficient",
    )
    xe = x[kind == 0]
    if len(xe) < 2 or np.ptp(xe) == 0.0:
        return out
    fun = lambda th: _tobit_ll_grad(th, x, kind)

    def neg(th):
        ll, g = fun(th)
        return -ll, -g

    s0 = math.log(float(np.std(xe)))
    best = None
    for m0 in (float(x.mean()), float(xe.mean()), float(np.median(x))):
        for ds in (0.0, 1.0, -1.0):
            r = minimize(
                neg,
                np.array([m0, s0 + ds]),
                jac=True,
                method="BFGS",
                options=dict(gtol=1e-10, maxiter=2000),
            )
            if (
                np.all(np.isfinite(r.x))
                and np.isfinite(r.fun)
                and (best is None or r.fun < best.fun)
            ):
                best = r
    if best is None:
        out["status"] = "failed"
        return out
    theta = _newton_polish(fun, np.asarray(best.x, float))
    ll, g = fun(theta)
    H = _num_jacobian(lambda th: fun(th)[1], theta)
    ok = bool(
        np.isfinite(ll) and np.all(np.isfinite(g)) and np.all(np.isfinite(H))
    )
    ok = (
        ok
        and float(np.max(np.abs(g))) <= TOBIT_GRAD_TOL * len(x)
        and bool(np.all(np.linalg.eigvalsh(H) < 0))
    )
    se = nan
    if ok:
        cov = np.linalg.inv(-H)
        se = math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else nan
        ok = math.isfinite(se)
    out["loglik"] = float(ll)
    if not ok:
        out["status"] = "failed"
        return out
    mu = float(theta[0])
    out.update(
        mu=mu,
        sigma=math.exp(float(theta[1])),
        se=se,
        lo=mu - Z975 * se,
        hi=mu + Z975 * se,
        status="ok",
    )
    return out


def _num_jacobian(grad, theta):
    """Numerical Jacobian."""
    k = len(theta)
    J = np.empty((k, k))
    for j in range(k):
        h = 1e-6 * max(1.0, abs(theta[j]))
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (grad(tp) - grad(tm)) / (2.0 * h)
    return 0.5 * (J + J.T)


@dataclass(frozen=True)
class UnitValue:
    """Value of one field for one cell group.

    Attributes:
        value: Mean over seeds.
        bound_type: exact, upper, lower or indeterminate.
        n_seeds: Seeds that entered.
        seed_sd: Standard deviation over seeds.
        seed_values: Value of each seed.
        components: Per-seed details.
    """

    value: float
    bound_type: str
    n_seeds: int = 0
    seed_sd: float = float("nan")
    seed_values: tuple = ()
    components: tuple = ()


def combine_bound_types(types):
    """Bound type of a mean of values.

    Args:
        types: Bound types of the components.

    Returns:
        exact if all are exact; upper (lower) if some are upper (lower) and none
        of the other kind; else indeterminate.
    """
    t = {x if x in BOUND_TYPES else "indeterminate" for x in types}
    if not t or "indeterminate" in t or {"upper", "lower"} <= t:
        return "indeterminate"
    if t == {"exact"}:
        return "exact"
    return "upper" if "upper" in t else "lower"


def _vb(x):
    """Value and bound type of a fit record."""
    if isinstance(x, UnitValue):
        return x.value, x.bound_type
    if isinstance(x, tuple):
        return float(x[0]), str(x[1])
    return float(x), "exact"


def _components(rows, quantity):
    """Per-seed components of a cell group."""
    bt = rows["bound_type"].fillna("").astype(str).to_numpy(object)
    if quantity in ("L", "M", "Liso"):
        ln = pd.to_numeric(rows["recorded_ln"], errors="coerce").to_numpy(float)
    else:
        col = "theta90" if quantity == "lnT90" else "z90"
        val = (
            pd.to_numeric(rows[col], errors="coerce").to_numpy(float)
            if col in rows
            else np.full(len(rows), np.nan)
        )
        ok = (bt == "exact") & (val > 0)
        ln = np.where(ok, np.log(np.where(ok, val, 1.0)), np.nan)
        bt = np.where(ok, "exact", "indeterminate").astype(object)
    bt = np.where(np.isfinite(ln), bt, "indeterminate")
    return pd.DataFrame(
        {
            "seed": rows["seed"].astype(int).to_numpy(),
            "op": rows["op"].astype(str).to_numpy(),
            "ln": ln,
            "bt": bt,
        }
    )


def unit_value(
    fit_records, key=None, ops=FP_OPS, min_seeds=MIN_SEEDS, quantity="L"
):
    """Value of one field for one cell group.

    The mean over seeds of the log-average over the operating points, with its
    bound type.

    Args:
        fit_records: Fit rows of the cell group.
        key: Optional column filter.
        ops: Operating points to average.
        min_seeds: Minimum number of seeds with a fit for a field value.
        quantity: Fitted quantity.

    Returns:
        UnitValue.

    Raises:
        ValueError: If the rows mix cell groups.
    """
    rows = fit_records
    for k, v in (key or {}).items():
        rows = rows[rows[k] == v]
    comps = _components(rows, quantity)
    comps = comps[comps["op"].isin(ops)]
    if comps.duplicated(["seed", "op"]).any():
        raise ValueError(
            "fit records hold several rows per (seed, op): select one cell"
            " group first"
        )
    seeds, used = [], []
    for seed, g in comps.groupby("seed", sort=True):
        if set(g["op"]) == set(ops):
            seeds.append((int(seed), float(np.mean(g["ln"].to_numpy(float)))))
            used.append(g)
    n = len(seeds)
    vals = np.array([v for _, v in seeds], float)
    comp_rows = pd.concat(used) if used else comps.iloc[0:0]
    finite = n > 0 and bool(np.all(np.isfinite(vals)))
    bt = combine_bound_types(comp_rows["bt"]) if n else "indeterminate"
    if n < min_seeds or not finite:
        bt = "indeterminate"
    return UnitValue(
        value=float(vals.mean()) if finite else float("nan"),
        bound_type=bt,
        n_seeds=n,
        seed_sd=(
            float(np.std(vals, ddof=1)) if n >= 2 and finite else float("nan")
        ),
        seed_values=tuple(seeds),
        components=tuple(
            (int(r.seed), r.op, float(r.ln), r.bt)
            for r in comp_rows.itertuples()
        ),
    )


UV_KEY = (
    "campaign",
    "unit",
    "arm",
    "input",
    "merge",
    "variant",
    "gtset",
    "floor",
    "ignore_rule",
    "matcher",
    "bound",
    "model",
    "tertile",
    "op",
    "quantity",
)
UNIT_VALUE_COLUMNS = UV_KEY + (
    "value",
    "bound_type",
    "n_seeds",
    "seed_sd",
    "seed_values",
    "boot_lo",
    "boot_hi",
    "boot_frac_censored",
    "per_plant_ok",
)
_GROUP = (
    "campaign",
    "unit",
    "arm",
    "input",
    "merge",
    "variant",
    "gtset",
    "floor",
    "ignore_rule",
    "matcher",
    "bound",
    "model",
    "tertile",
)
_NO_UNIT_VALUE = ("J", "Jgap")


def _norm_fits(df):
    """Fit rows with normalised key columns."""
    df = df.copy()
    for col in ("variant", "tertile"):
        if col not in df:
            df[col] = ""
        df[col] = [
            (
                ""
                if v is None
                or (not isinstance(v, str) and pd.isna(v))
                or v == ""
                else (str(int(float(v))) if col == "tertile" else str(v))
            )
            for v in df[col]
        ]
    df["floor"] = df["floor"].astype(float)
    df["seed"] = df["seed"].astype(int)
    df["op_family"] = ["fp" if o in FP_OPS else str(o) for o in df["op"]]
    return df


class UnitTable:
    """Unit values of a campaign, keyed by cell group."""

    def __init__(self, values=None):
        """Table of unit values.

        Args:
            values: {key: UnitValue}.
        """
        self.values = dict(values or {})

    @classmethod
    def from_fits(cls, fits_theta, fits_z=None, min_seeds=MIN_SEEDS):
        """Unit values of every cell group of the fit tables.

        Args:
            fits_theta: Fit rows against plant size (pod.fit_tables).
            fits_z: Fit rows against distance (pod.fit_tables).
            min_seeds: Minimum number of seeds with a fit for a field value.

        Returns:
            UnitTable.
        """
        vals = {}
        for df, quants in ((fits_theta, None), (fits_z, ("M", "lnZ90"))):
            if df is None or len(df) == 0:
                continue
            df = _norm_fits(df)
            df = df[~df["model"].isin(_NO_UNIT_VALUE)]
            for gkey, g in df.groupby(
                list(_GROUP) + ["op_family"], sort=True, dropna=False
            ):
                fam = gkey[-1]
                qs = quants or (
                    ("Liso",)
                    if gkey[_GROUP.index("model")] == "ISO"
                    else ("L", "lnT90")
                )
                for q in qs:
                    uv = unit_value(
                        g,
                        ops=OP_FAMILIES.get(fam, (fam,)),
                        min_seeds=min_seeds,
                        quantity=q,
                    )
                    vals[tuple(gkey[:-1]) + (fam, q)] = uv
        return cls(vals)

    def get(
        self,
        unit,
        arm,
        input_key,
        bound="raw",
        op="fp",
        matcher="iou30",
        quantity="L",
        model=None,
        campaign="T",
        gtset="A",
        floor=6.0,
        ignore_rule="neutral",
        variant="",
        tertile="",
        inputs=INPUTS,
    ):
        """Unit value of one cell.

        Args:
            unit: Held-out field (unit).
            arm: Arm (training label set), e.g. "D3".
            input_key: Input key (e.g. "1x") or an (input, merge) pair.
            bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
            op: Operating point: "fp" (log-average over the FP-matched points)
                or "tau0.25" (fixed τ = 0.25).
            matcher: Matcher: "iou30" or "gap" (or "iou50").
            quantity: Fitted quantity: "L" (ln θ50), "M" (ln Z50 in camera
                heights), "Liso" (isotonic ln θ50), "lnT90" or "lnZ90".
            model: Fit model (default by quantity).
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            gtset: Reference label set.
            floor: T floor in mrad.
            ignore_rule: False-positive rule.
            variant: Sweep variant (empty).
            tertile: Height tertile (empty).
            inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
                "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.

        Returns:
            UnitValue, or None.
        """
        inp, merge = (
            input_key if isinstance(input_key, tuple) else inputs[input_key]
        )
        if model is None:
            model = (
                "Z"
                if quantity in ("M", "lnZ90")
                else (
                    "ISO"
                    if quantity == "Liso"
                    else "2P"
                    if bound == "raw"
                    else "C"
                )
            )
        key = (
            campaign,
            unit,
            arm,
            inp,
            merge,
            variant,
            gtset,
            float(floor),
            ignore_rule,
            matcher,
            bound,
            model,
            str(tertile),
            op,
            quantity,
        )
        return self.values.get(key)

    def frame(self, boot=None):
        """The unit values as a table.

        Args:
            boot: Optional bootstrap summaries by key.

        Returns:
            DataFrame.
        """
        rows = []
        for key, uv in sorted(
            self.values.items(), key=lambda kv: tuple(map(str, kv[0]))
        ):
            r = dict(zip(UV_KEY, key))
            b = (boot or {}).get(key, {})
            ok = np.nan
            if (
                r["quantity"] == "L"
                and r["bound"] == "raw"
                and r["model"] == "2P"
                and r["matcher"] == "iou30"
            ):
                sel = dict(
                    campaign=r["campaign"],
                    gtset=r["gtset"],
                    floor=r["floor"],
                    ignore_rule=r["ignore_rule"],
                    variant=r["variant"],
                    tertile=r["tertile"],
                )
                corr = self.get(
                    r["unit"],
                    r["arm"],
                    (r["input"], r["merge"]),
                    "corrected",
                    r["op"],
                    **sel,
                )
                gap = self.get(
                    r["unit"],
                    r["arm"],
                    (r["input"], r["merge"]),
                    "raw",
                    r["op"],
                    "gap",
                    **sel,
                )
                ok = (
                    per_plant_ok(uv, corr, gap)
                    if corr is not None and gap is not None
                    else False
                )
            rows.append(
                dict(
                    r,
                    value=uv.value,
                    bound_type=uv.bound_type,
                    n_seeds=uv.n_seeds,
                    seed_sd=uv.seed_sd,
                    seed_values=json.dumps(
                        {str(s): v for s, v in uv.seed_values}
                    ),
                    boot_lo=b.get("lo", np.nan),
                    boot_hi=b.get("hi", np.nan),
                    boot_frac_censored=b.get("frac_censored", np.nan),
                    per_plant_ok=ok,
                )
            )
        return pd.DataFrame(rows, columns=list(UNIT_VALUE_COLUMNS))


def contrast_bound(ta, tb):
    """Bound type of a difference a - b.

    Args:
        ta: Bound type of a.
        tb: Bound type of b.

    Returns:
        exact if both are exact; lower if a is exact or lower and b exact or
        upper; upper in the mirror case; else indeterminate.
    """
    if ta == "exact" and tb == "exact":
        return "exact"
    if ta in ("exact", "lower") and tb in ("exact", "upper"):
        return "lower"
    if ta in ("exact", "upper") and tb in ("exact", "lower"):
        return "upper"
    return "indeterminate"


def contrast(a, b):
    """Difference of two values with its bound type.

    Args:
        a: First value.
        b: Second value.

    Returns:
        (value, bound type).
    """
    (va, ta), (vb, tb) = _vb(a), _vb(b)
    bt = contrast_bound(ta, tb)
    v = va - vb
    return (v, bt) if np.isfinite(v) else (float("nan"), "indeterminate")


def unit_contrasts(
    table,
    cid,
    units,
    bound="raw",
    op="fp",
    matcher="iou30",
    campaign="T",
    inputs=INPUTS,
    **sel,
):
    """Per-field values of a contrast for one reading.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        cid: Contrast identifier, a key of stats.CONTRASTS.
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
        op: Operating point: "fp" (log-average over the FP-matched points) or
            "tau0.25" (fixed τ = 0.25).
        matcher: Matcher: "iou30" or "gap" (or "iou50").
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        Rows (unit, value, bound type); a missing cell gives an indeterminate
        field.
    """
    (arm_a, in_a), (arm_b, in_b), _ = CONTRASTS[cid]
    out = []
    for u in units:
        a = table.get(
            u,
            arm_a,
            in_a,
            bound,
            op,
            matcher,
            campaign=campaign,
            inputs=inputs,
            **sel,
        )
        b = table.get(
            u,
            arm_b,
            in_b,
            bound,
            op,
            matcher,
            campaign=campaign,
            inputs=inputs,
            **sel,
        )
        out.append(
            (
                u,
                *(
                    contrast(a, b)
                    if a is not None and b is not None
                    else (float("nan"), "indeterminate")
                ),
            )
        )
    return out


def recovery_ratio(
    table,
    rid,
    units,
    bound="raw",
    op="fp",
    matcher="iou30",
    campaign="T",
    inputs=INPUTS,
    **sel,
):
    """Share of the masking loss recovered by a 2x input.

    Σ[L(D3, 1x) - L(D3, 2x)] / Σ[L(D3, 1x) - L(F, 1x)] over the fields where all
    three are exact.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        rid: Ratio key of RATIOS.
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
        op: Operating point: "fp" (log-average over the FP-matched points) or
            "tau0.25" (fixed τ = 0.25).
        matcher: Matcher: "iou30" or "gap" (or "iou50").
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        (ratio, number of fields).
    """
    (na, ia), (nb, ib) = RATIOS[rid]
    num = den = 0.0
    n = 0
    for u in units:
        cells = [
            table.get(
                u,
                arm,
                inp,
                bound,
                op,
                matcher,
                campaign=campaign,
                inputs=inputs,
                **sel,
            )
            for arm, inp in ((na, ia), (nb, ib), ("F", "1x"))
        ]
        if any(c is None or c.bound_type != "exact" for c in cells):
            continue
        num += cells[0].value - cells[1].value
        den += cells[0].value - cells[2].value
        n += 1
    return (num / den if n and den != 0.0 else float("nan")), n


def _valid(rows):
    """Rows with a finite value and a known bound type."""
    return [
        (u, float(v), bt)
        for u, v, bt in rows
        if bt in ("exact", "upper", "lower") and np.isfinite(v)
    ]


def reading_test(rows, alternative, mu0, min_units=MIN_UNITS, nb_ratio=None):
    """One reading of a directional claim.

    One-sided t-test over the fields, and again without the fields whose bound
    type favours the claim; the larger p counts.

    Args:
        rows: Rows (unit, value, bound type).
        alternative: "greater" or "less": the one-sided alternative.
        mu0: Value of the mean under the null hypothesis.
        min_units: Minimum number of fields.
        nb_ratio: n_test/n_train for the Nadeau-Bengio test (reported only).

    Returns:
        Dict with the test results and p.
    """
    U = _valid(rows)
    anti = "upper" if alternative == "greater" else "lower"
    D = [r for r in U if r[2] != anti]
    vals = [v for _, v, _ in U]
    full = one_sample_t(vals, mu0, alternative)
    drop = (
        one_sample_t([v for _, v, _ in D], mu0, alternative)
        if len(D) < len(U)
        else full
    )
    p = full.p if len(U) >= min_units else 1.0
    p_drop = (drop.p if len(D) >= min_units else 1.0) if len(D) < len(U) else p
    nb = (
        nadeau_bengio(vals, nb_ratio, mu0, alternative)
        if vals and nb_ratio is not None
        else None
    )
    tob = tobit_mean([v for _, v, _ in U], [bt for _, _, bt in U])
    return dict(
        n=full.n,
        mean=full.mean,
        sd=full.sd,
        se=full.se,
        t=full.t,
        df=full.df,
        p=p,
        p_t=full.p,
        lb95=full.lb95,
        ub95=full.ub95,
        lo95=full.lo95,
        hi95=full.hi95,
        n_drop_set=len(D),
        p_drop=p_drop,
        mean_drop=drop.mean,
        lb95_drop=drop.lb95,
        ub95_drop=drop.ub95,
        sign_flip_p=(
            sign_flip_p(vals, mu0, alternative) if vals else float("nan")
        ),
        nb_t=nb.t if nb else float("nan"),
        nb_p=nb.p if nb else float("nan"),
        nb_lo95=nb.lo95 if nb else float("nan"),
        nb_hi95=nb.hi95 if nb else float("nan"),
        tobit_mean=tob["mu"],
        tobit_lo=tob["lo"],
        tobit_hi=tob["hi"],
        tobit_status=tob["status"],
        indeterminate_units=[
            u
            for u, v, bt in rows
            if not (bt in BOUND_TYPES[:3] and np.isfinite(v))
        ],
        anti_conservative_units=[u for u, _, bt in U if bt == anti],
        values={u: v for u, v, _ in U},
        types={u: bt for u, _, bt in rows},
    )


def _open_count(open_set, option):
    """Hypotheses still open in Holm's procedure with Shaffer's rule."""
    t = int("P1" in open_set) + (int("P2" in open_set) if option == "B" else 0)
    return t + sum(
        1 for j in "34" if f"NI{j}" in open_set or f"INF{j}" in open_set
    )


def family_steps(p, option="A", alpha=ALPHA):
    """Holm's procedure over the claims.

    Option A tests P2 alone at α and P1, NI3, INF3, NI4, INF4 by Holm with
    Shaffer's logical restriction; option B puts P2 in the family.

    Args:
        p: {claim: p}.
        option: Family option: "A" (P2 tested alone) or "B" (P2 inside the
            family).
        alpha: One-sided level of the tests.

    Returns:
        Steps with level and rejection.

    Raises:
        ValueError: For an unknown option.
    """
    if option not in FAMILY:
        raise ValueError(f"family option must be 'A' or 'B', not {option!r}")
    order = [h for h in FAMILY[option] if h in p]
    order.sort(key=lambda h: (p[h], FAMILY[option].index(h)))
    steps, open_set, stopped = [], set(order), False
    for h in order:
        t = _open_count(open_set, option)
        level = alpha / t
        rej = (not stopped) and p[h] <= level
        steps.append(
            dict(
                name=h,
                p=p[h],
                level=level if not stopped else float("nan"),
                t=t if not stopped else 0,
                rejected=rej,
            )
        )
        if rej:
            open_set.discard(h)
        else:
            stopped = True
    if option == "A" and "P2" in p:
        steps.append(
            dict(
                name="P2",
                p=p["P2"],
                level=alpha,
                t=1,
                rejected=p["P2"] <= alpha,
            )
        )
    return steps


@dataclass
class Decision:
    """Outcome category of one test with its evidence.

    Attributes:
        test: Test name.
        category: Outcome category.
        rejected: Whether the null was rejected.
        details: Evidence per reading.
    """

    test: str
    category: str
    rejected: bool = False
    details: dict = field(default_factory=dict)


def refutation_guard(
    F_states, min_exact=GUARD_MIN_EXACT, readings=GUARD_READINGS
):
    """Number of fields whose L(F, 1x) is exact under every guard reading.

    Args:
        F_states: Bound types of F at 1x per field and reading.
        min_exact: Fields needed for the guard to hold.
        readings: Readings, as (bound, matcher[, operating point]) tuples.

    Returns:
        (holds, number of fields).
    """
    n = sum(
        1
        for st in F_states.values()
        if all(st.get(r) == "exact" for r in readings)
    )
    return n >= min_exact, n


def guard_states(table, units, campaign="T", inputs=INPUTS, fixed=False, **sel):
    """Bound types of F at 1x per field under the guard readings.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        fixed: Also at τ = 0.25.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        {unit: {reading: bound type}}.
    """
    out = {}
    for u in units:
        st = {}
        for bound, m in GUARD_READINGS:
            for op, key in (("fp", (bound, m)),) + (
                ((FIXED_OP, (bound, m, FIXED_OP)),) if fixed else ()
            ):
                v = table.get(
                    u,
                    "F",
                    "1x",
                    bound,
                    op,
                    m,
                    campaign=campaign,
                    inputs=inputs,
                    **sel,
                )
                st[key] = v.bound_type if v is not None else "indeterminate"
        out[u] = st
    return out


def decide_p1p2(test, readings, rejected, guard):
    """Outcome category of P1 (labelling resolution) or P2 (label floor).

    Supported: rejected, the mean contrast at least ln 1.15 and at least five
    fields with a guaranteed positive contrast, under every reading. Refuted:
    the upper bound below ln 1.15 under every reading and the guard holds.
    Otherwise inconclusive: measurement-range limit.

    Args:
        test: Test name, P1 to P4.
        readings: Per-reading rows.
        rejected: Whether the family rejected the claim.
        guard: Whether the refutation guard holds.

    Returns:
        Decision.
    """
    supported, refuted, det = (
        bool(rejected) and bool(readings),
        bool(guard) and bool(readings),
        {},
    )
    for rho, rows in readings.items():
        U = _valid(rows)
        D = [r for r in U if r[2] != "lower"]
        S = [r for r in U if r[2] != "upper"]
        t = one_sample_t([v for _, v, _ in U], LN_M, "less")
        td = one_sample_t([v for _, v, _ in D], LN_M, "less")
        ts = one_sample_t([v for _, v, _ in S], LN_M, "less")
        n_pos = sum(1 for _, v, _ in U if v > 0)
        n_sure = sum(1 for _, v, bt in U if v > 0 and bt in ("exact", "lower"))
        mag = bool(U) and math.exp(t.mean) >= MAGNITUDE
        mag_drop = len(S) >= MIN_UNITS and math.exp(ts.mean) >= MAGNITUDE
        ref = (
            len(U) >= MIN_UNITS
            and t.ub95 < LN_M
            and len(D) >= MIN_UNITS
            and td.ub95 < LN_M
        )
        supported &= mag and mag_drop and n_sure >= MIN_POSITIVE_UNITS
        refuted &= ref
        det[rho] = dict(
            n=len(U),
            mean=t.mean,
            exp_mean=math.exp(t.mean) if U else float("nan"),
            n_positive=n_pos,
            n_guaranteed_positive=n_sure,
            n_drop_upper=len(S),
            exp_mean_drop_upper=math.exp(ts.mean) if S else float("nan"),
            ub95=t.ub95,
            n_drop_lower=len(D),
            ub95_drop_lower=td.ub95,
            refute_ok=ref,
        )
    if supported:
        cat = "supported"
    elif refuted:
        cat = "refuted"
    elif not guard:
        cat = "inconclusive: measurement-range limit"
    else:
        cat = "inconclusive"
    return Decision(
        test, cat, bool(rejected), dict(readings=det, guard=bool(guard))
    )


def h3_prerequisite(readings_ml, min_units=MIN_UNITS):
    """Whether the masking loss L(D3, 1x) - L(F, 1x) is shown.

    Args:
        readings_ml: Per-reading rows of the masking loss.
        min_units: Minimum number of fields.

    Returns:
        (holds, details).
    """
    ok, det = bool(readings_ml), {}
    for rho, rows in readings_ml.items():
        U = _valid(rows)
        D = [r for r in U if r[2] != "upper"]
        t = one_sample_t([v for _, v, _ in U], 0.0, "greater")
        td = (
            one_sample_t([v for _, v, _ in D], 0.0, "greater")
            if len(D) < len(U)
            else t
        )
        r_ok = (
            len(U) >= min_units
            and t.lb95 > 0
            and len(D) >= min_units
            and td.lb95 > 0
        )
        ok &= r_ok
        det[rho] = dict(
            n=len(U),
            mean=t.mean,
            lb95=t.lb95,
            n_drop_upper=len(D),
            lb95_drop_upper=td.lb95,
            ok=r_ok,
        )
    return ok, det


def decide_h3(test, readings_ml, rejected_ni, rejected_inf, prereq):
    """Outcome category of P3 or P4 (test-time input).

    Args:
        test: Test name, P1 to P4.
        readings_ml: Per-reading rows of the masking loss.
        rejected_ni: NI rejected.
        rejected_inf: INF rejected.
        prereq: Whether the masking loss is shown.

    Returns:
        Decision: substitutes, partial, does not substitute, inconclusive, or
        n/a without a loss to recover.
    """
    cat = (
        H3_CATEGORY[(bool(rejected_ni), bool(rejected_inf))]
        if prereq
        else NA_H3
    )
    ml = {
        rho: one_sample_t([v for _, v, _ in _valid(r)]).mean
        for rho, r in readings_ml.items()
    }
    return Decision(
        test,
        cat,
        bool(rejected_ni or rejected_inf),
        dict(
            prerequisite=bool(prereq),
            rejected_ni=bool(rejected_ni),
            rejected_inf=bool(rejected_inf),
            ml_mean=ml,
        ),
    )


def coprimary_tests(neg_controls):
    """Tests whose fixed-τ reading becomes co-primary.

    Triggered by the negative controls.

    Args:
        neg_controls: Result of pod.negative_controls.

    Returns:
        Set of test names.
    """
    if neg_controls is None or len(neg_controls) == 0:
        return set()
    out = set()
    for v in neg_controls["tests_triggered"].dropna():
        out |= {t for t in str(v).split("|") if t}
    return out


def _readings_for(names, coprimary):
    """Readings of a claim, with the fixed-τ ones when co-primary."""
    ops = ["fp"] + ([FIXED_OP] if any(t in coprimary for t in names) else [])
    return [(b, op) for op in ops for b in ("raw", "corrected")]


def decide_campaign(
    table,
    units=T_UNITS,
    neg_controls=None,
    option="A",
    alpha=ALPHA,
    campaign="T",
    raw_matcher="iou30",
    excluded_units=(),
    inputs=INPUTS,
    check_per_plant=True,
    **sel,
):
    """All decisions of a campaign.

    The readings of each claim, the family under options A and B, the refutation
    guard and the outcome category of each test; per_plant_ok compares each
    category with the gap-gated one.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        neg_controls: Result of pod.negative_controls.
        option: Family option: "A" (P2 tested alone) or "B" (P2 inside the
            family).
        alpha: One-sided level of the tests.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        raw_matcher: Matcher of the raw readings.
        excluded_units: Fields left out.
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        check_per_plant: Also decide with the gap-gated matcher.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        Dict with the claims, family steps, guard, prerequisite and decisions.
    """
    cop = coprimary_tests(neg_controls)
    used = [u for u in units if u not in set(excluded_units)]

    def rows(cid, bound, op):
        return unit_contrasts(
            table,
            cid,
            used,
            bound,
            op,
            raw_matcher if bound == "raw" else "iou30",
            campaign,
            inputs,
            **sel,
        )

    ml = {
        f"{b}|{op}": rows("ML", b, op)
        for b, op in _readings_for(COPRIMARY_OF["ML"], cop)
    }
    prereq, prereq_det = h3_prerequisite(ml)
    claims, p = {}, {}
    for name, (cid, alt, mu0) in CLAIMS.items():
        reads = {
            f"{b}|{op}": rows(cid, b, op)
            for b, op in _readings_for(COPRIMARY_OF[name], cop)
        }
        tests = {
            rho: reading_test(r, alt, mu0, nb_ratio=NB_RATIO.get(campaign))
            for rho, r in reads.items()
        }
        blocked = name in H3_CLAIMS and not prereq
        pf = (
            1.0
            if blocked
            else max(max(t["p"], t["p_drop"]) for t in tests.values())
        )
        claims[name] = dict(
            contrast=cid,
            alternative=alt,
            mu0=mu0,
            readings=tests,
            rows=reads,
            p_final=pf,
            blocked=blocked,
        )
        p[name] = pf
    steps = {opt: family_steps(p, opt, alpha) for opt in ("A", "B")}
    rejected = {
        opt: {s["name"] for s in st if s["rejected"]}
        for opt, st in steps.items()
    }
    states = guard_states(
        table, units, campaign, inputs, fixed=bool(cop & {"P1", "P2"}), **sel
    )
    guard_ok, n_unc = refutation_guard(states)
    guard = {
        t: refutation_guard(
            states,
            readings=GUARD_READINGS
            + (GUARD_READINGS_FIXED if t in cop else ()),
        )
        for t in ("P1", "P2")
    }

    def categories(rej):
        return {
            "P1": decide_p1p2(
                "P1", claims["P1"]["rows"], "P1" in rej, guard["P1"][0]
            ),
            "P2": decide_p1p2(
                "P2", claims["P2"]["rows"], "P2" in rej, guard["P2"][0]
            ),
            "P3": decide_h3("P3", ml, "NI3" in rej, "INF3" in rej, prereq),
            "P4": decide_h3("P4", ml, "NI4" in rej, "INF4" in rej, prereq),
        }

    dec = {opt: categories(rejected[opt]) for opt in ("A", "B")}
    out = dict(
        campaign=campaign,
        units=list(used),
        option=option,
        coprimary=sorted(cop),
        raw_matcher=raw_matcher,
        guard=dict(
            holds=guard_ok,
            n_uncensored=n_unc,
            of=len(units),
            by_test={
                t: dict(
                    holds=g[0], n_uncensored=g[1], fixed_tau_readings=t in cop
                )
                for t, g in guard.items()
            },
        ),
        prerequisite=dict(holds=prereq, readings=prereq_det),
        claims=claims,
        family=steps,
        rejected=rejected,
        decisions=dec[option],
        decisions_sensitivity=dec["B" if option == "A" else "A"],
    )
    if check_per_plant:
        gap = decide_campaign(
            table,
            units,
            neg_controls,
            option,
            alpha,
            campaign,
            "gap",
            excluded_units,
            inputs,
            False,
            **sel,
        )
        out["per_plant_ok"] = {
            t: d.category == gap["decisions"][t].category
            for t, d in out["decisions"].items()
        }
        out["gap_categories"] = {
            t: d.category for t, d in gap["decisions"].items()
        }
    return out


def _rung_items(L_by_rung):
    """Exact (ln t, L) pairs of the rungs."""
    return sorted((float(t), *_vb(v)) for t, v in L_by_rung.items())


def slope_b(L_by_rung):
    """Dose-response slope b of one field.

    b = (L(D_top) - L(D_next)) / (ln t_top - ln t_next) over the two highest
    exact rungs at 1x.

    Args:
        L_by_rung: {label floor t (mrad): (L(D_t, 1x), bound type)} of one
            field.

    Returns:
        Dict with b and its status.
    """
    it = _rung_items(L_by_rung)
    nan = float("nan")
    if len(it) < 2:
        return dict(b=nan, status="insufficient", t_top=nan, t_next=nan)
    (tn, ln_, bn), (tt, lt, btt) = it[-2], it[-1]
    if bn != "exact" or btt != "exact":
        return dict(b=nan, status="excluded", t_top=tt, t_next=tn)
    return dict(
        b=(lt - ln_) / (math.log(tt) - math.log(tn)),
        status="ok",
        t_top=tt,
        t_next=tn,
    )


def _ols(x, y):
    """Least-squares slope."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    return float(np.sum(xc * (y - y.mean())) / np.sum(xc * xc))


def ols_slope(L_by_rung, min_rungs=3):
    """Least-squares slope of L(D_t) on ln t over the exact rungs.

    Args:
        L_by_rung: {label floor t (mrad): (L(D_t, 1x), bound type)} of one
            field.
        min_rungs: Minimum number of exact rungs.

    Returns:
        Slope, or NaN.
    """
    ex = [(t, v) for t, v, bt in _rung_items(L_by_rung) if bt == "exact"]
    if len(ex) < min_rungs:
        return dict(b=float("nan"), n=len(ex), status="insufficient")
    return dict(
        b=_ols(np.log([t for t, _ in ex]), [v for _, v in ex]),
        n=len(ex),
        status="ok",
    )


def count_controlled_slope(L_D, L_R, min_rungs=3):
    """Slope of L(D_t) - L(R_t) on ln t over the exact pairs.

    Args:
        L_D: L of the D arms by rung.
        L_R: L of the R arms by rung.
        min_rungs: Minimum number of exact rungs.

    Returns:
        Slope, or NaN.
    """
    d, r = (
        {float(k): v for k, v in L_D.items()},
        {float(k): v for k, v in L_R.items()},
    )
    pairs = [(t, contrast(d[t], r[t])) for t in sorted(set(d) & set(r))]
    pairs = [(t, v) for t, (v, bt) in pairs if bt == "exact"]
    if len(pairs) < min_rungs:
        return dict(b=float("nan"), n=len(pairs), status="insufficient")
    return dict(
        b=_ols(np.log([t for t, _ in pairs]), [v for _, v in pairs]),
        n=len(pairs),
        status="ok",
    )


def k_ratio(L_by_rung):
    """θ50 relative to the label floor, exp(L(D_t, 1x) - ln t), per exact rung.

    Args:
        L_by_rung: {label floor t (mrad): (L(D_t, 1x), bound type)} of one
            field.

    Returns:
        {t: ratio}.
    """
    return {
        t: math.exp(v - math.log(t)) if bt == "exact" else float("nan")
        for t, v, bt in _rung_items(L_by_rung)
    }


def knee_hinge(L_F, L_by_rung, min_rungs=2):
    """Knee of the dose-response.

    The hinge max(L_F, c + ln t) fitted by least squares.

    Args:
        L_F: L(F, 1x) of the field.
        L_by_rung: {label floor t (mrad): (L(D_t, 1x), bound type)} of one
            field.
        min_rungs: Minimum number of exact rungs.

    Returns:
        Dict with c, the knee t* and the fit.
    """
    nan = float("nan")
    lf, bf = _vb(L_F)
    ex = [(t, v) for t, v, bt in _rung_items(L_by_rung) if bt == "exact"]
    out = dict(c=nan, k=nan, t_star=nan, sse=nan, n_rungs=len(ex), on_slope=0)
    if bf != "exact" or not np.isfinite(lf):
        return dict(out, status="F_not_exact")
    if len(ex) < min_rungs:
        return dict(out, status="insufficient")
    lt = np.log([t for t, _ in ex])
    L = np.array([v for _, v in ex])

    def sse(c):
        return float(np.sum((L - np.maximum(lf, c + lt)) ** 2))

    bps = np.sort(lf - lt)
    cands = list(bps)
    edges = list(bps) + [np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        on = (lf - lt) < 0.5 * (lo + hi) if np.isfinite(hi) else (lf - lt) <= lo
        cs = float(np.mean(L[on] - lt[on]))
        if lo < cs < hi:
            cands.append(cs)
    vals = np.array([sse(c) for c in cands])
    best = float(vals.min())
    c_hat = min(
        c for c, v in zip(cands, vals) if v <= best + 1e-12 * (1.0 + best)
    )
    n_on = int(np.sum(c_hat + lt > lf + 1e-12 * (1.0 + abs(lf))))
    if n_on == 0:
        return dict(
            out, c=c_hat, k=math.exp(c_hat), sse=sse(c_hat), status="flat"
        )
    return dict(
        out,
        c=c_hat,
        k=math.exp(c_hat),
        t_star=math.exp(lf - c_hat),
        sse=sse(c_hat),
        on_slope=n_on,
        status="ok",
    )


def knee_rule(theta50_F, p5, factor=1.3, min_units=5):
    """Whether knees are interpreted.

    Θ50(F, 1x) >= factor x p5 in at least min_units fields.

    Args:
        theta50_F: {unit: θ50 of F at 1x}.
        p5: {unit: 5th percentile of θ}.
        factor: Required factor.
        min_units: Minimum number of fields.

    Returns:
        Dict with the decision and counts.
    """
    ok = sorted(
        u
        for u in theta50_F
        if np.isfinite(theta50_F[u])
        and np.isfinite(p5.get(u, np.nan))
        and theta50_F[u] >= factor * p5[u]
    )
    return dict(holds=len(ok) >= min_units, n_units=len(ok), units=ok)


def knee_rule_from_fits(table, fits_theta, units, campaign="T", inputs=INPUTS):
    """Inputs of the knee rule from the fits.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        fits_theta: Fit rows against plant size (pod.fit_tables).
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.

    Returns:
        Result of knee_rule.

    Raises:
        ValueError: If a field lacks a value.
    """
    inp, merge = inputs["1x"]
    f = _norm_fits(fits_theta)
    f = f[
        (f["campaign"] == campaign)
        & (f["arm"] == "F")
        & (f["input"] == inp)
        & (f["merge"] == merge)
        & (f["bound"] == "raw")
        & (f["model"] == "2P")
        & (f["matcher"] == "iou30")
        & (f["ignore_rule"] == "neutral")
        & f["op"].isin(FP_OPS)
        & (f["gtset"] == "A")
        & (f["floor"] == FLOOR_PRIMARY)
        & (f["tertile"] == "")
        & (f["variant"] == "")
    ]
    th, p5 = {}, {}
    for u in units:
        g = f[f["unit"] == u]
        if g.duplicated(["seed", "op"]).any():
            raise ValueError(
                f"{u}: several primary F@1x fit records per (seed, op); p5"
                " would mix plant sets"
            )
        uv = table.get(
            u, "F", "1x", "raw", "fp", "iou30", campaign=campaign, inputs=inputs
        )
        th[u] = (
            math.exp(uv.value)
            if uv is not None and uv.bound_type != "indeterminate"
            else float("nan")
        )
        v = pd.to_numeric(g["p5"], errors="coerce").dropna()
        p5[u] = float(v.median()) if len(v) else float("nan")
    return knee_rule(th, p5)


def knee_summary(t_stars, campaign="T", B=BOOT_B):
    """Median knee over fields with a field-bootstrap interval.

    Args:
        t_stars: {unit: t*}.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        B: Number of bootstrap replicates.

    Returns:
        Dict with the median and its interval.
    """
    v = np.array(
        [
            t_stars[u] if np.isfinite(t_stars[u]) else np.inf
            for u in sorted(t_stars)
        ],
        float,
    )
    n = len(v)
    if n == 0:
        return dict(
            median=float("nan"),
            lo=float("nan"),
            hi=float("nan"),
            n_units=0,
            n_flat=0,
        )
    reps = np.empty(B)
    for b in range(B):
        idx = np.random.default_rng(
            match.derive_seed("knee_boot", campaign, b)
        ).integers(0, n, n)
        reps[b] = _median_inf(v[idx])
    return dict(
        median=_median_inf(v),
        lo=float(np.percentile(reps, 2.5, method="lower")),
        hi=float(np.percentile(reps, 97.5, method="higher")),
        n_units=n,
        n_flat=int(np.isinf(v).sum()),
    )


def _median_inf(v):
    """Median allowing infinite values."""
    s = np.sort(np.asarray(v, float))
    n = len(s)
    lo, hi = s[(n - 1) // 2], s[n // 2]
    return float(hi) if np.isinf(hi) else float(0.5 * (lo + hi))


def e2_unit_table(
    table,
    units,
    campaign="T",
    rungs=None,
    bound="raw",
    op="fp",
    matcher="iou30",
    inputs=INPUTS,
    **sel,
):
    """Per field at 1x.

    Slope b, OLS and count-controlled slopes, θ50/floor per rung, knee.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        rungs: {D arm: floor t} (default T_RUNGS or W_RUNGS).
        bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
        op: Operating point: "fp" (log-average over the FP-matched points) or
            "tau0.25" (fixed τ = 0.25).
        matcher: Matcher: "iou30" or "gap" (or "iou50").
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        DataFrame.
    """
    rungs = rungs or (T_RUNGS if campaign == "T" else W_RUNGS)

    def g(u, arm):
        return table.get(
            u,
            arm,
            "1x",
            bound,
            op,
            matcher,
            campaign=campaign,
            inputs=inputs,
            **sel,
        )

    run = {
        a: t
        for a, t in rungs.items()
        if any(g(u, a) is not None for u in units)
    }
    missing_cell = (float("nan"), "indeterminate")
    rows = []
    for u in units:
        L_D = {
            t: g(u, a) if g(u, a) is not None else missing_cell
            for a, t in run.items()
        }
        L_R = {
            t: g(u, "R" + a[1:])
            for a, t in run.items()
            if g(u, "R" + a[1:]) is not None
        }
        F = g(u, "F")
        b, ols, cc_ = (
            slope_b(L_D),
            ols_slope(L_D),
            count_controlled_slope(L_D, L_R),
        )
        knee = knee_hinge(F if F is not None else missing_cell, L_D)
        r = dict(
            campaign=campaign,
            unit=u,
            bound=bound,
            op=op,
            matcher=matcher,
            b=b["b"],
            b_status=b["status"],
            b_ols=ols["b"],
            n_ols=ols["n"],
            b_cc=cc_["b"],
            n_cc=cc_["n"],
            knee_c=knee["c"],
            knee_k=knee["k"],
            t_star=knee["t_star"],
            knee_status=knee["status"],
            knee_sse=knee["sse"],
            missing_rungs="|".join(a for a in run if g(u, a) is None),
        )
        r.update({f"k_{t:g}": k for t, k in k_ratio(L_D).items()})
        rows.append(r)
    return pd.DataFrame(rows)


E2_MISSING = {
    "b": {
        "excluded": "b excluded: a rung is not exact",
        "insufficient": "b insufficient: fewer than 2 rungs",
    },
    "b_ols": "b_ols: fewer than 3 exact rungs",
    "b_cc": "b_cc: fewer than 3 exact pairs",
    "k": "k: the rung is not exact",
}


def _e2_pi_rows(per_unit, col):
    """Prediction-interval columns of a per-field column."""
    units, v = (
        per_unit["unit"].astype(str).tolist(),
        per_unit[col].to_numpy(float),
    )
    if col.startswith("k_"):
        ok = np.isfinite(v) & (v > 0)
        return [
            (
                u,
                math.log(x) if k else float("nan"),
                "exact" if k else E2_MISSING["k"],
            )
            for u, x, k in zip(units, v, ok)
        ]
    why = (
        [E2_MISSING["b"].get(str(s), f"b {s}") for s in per_unit["b_status"]]
        if col == "b"
        else [E2_MISSING[col]] * len(units)
    )
    return [
        (u, x, "exact" if np.isfinite(x) else w)
        for u, x, w in zip(units, v, why)
    ]


def e2_summary(
    per_unit,
    campaign="T",
    theta_self50=None,
    theta_ann50=None,
    knee_rule_result=None,
    B=BOOT_B,
):
    """Summaries over fields of the slopes, size ratios and knee.

    Args:
        per_unit: Per-field rows.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        theta_self50: θ_self50 of B (annotator comparison).
        theta_ann50: θ_ann50 of B@1920 against A@8K.
        knee_rule_result: Result of knee_rule.
        B: Number of bootstrap replicates.

    Returns:
        DataFrame.
    """
    rows = []
    for q in ("b", "b_ols", "b_cc"):
        v = per_unit[q].to_numpy(float)
        t = one_sample_t(v[np.isfinite(v)]) if np.isfinite(v).any() else None
        rows.append(
            dict(
                campaign=campaign,
                quantity=q,
                n=int(np.isfinite(v).sum()),
                n_excluded=int((~np.isfinite(v)).sum()),
                estimate=t.mean if t else np.nan,
                lo95=t.lo95 if t else np.nan,
                hi95=t.hi95 if t else np.nan,
                **_pi_fields(prediction_interval(_e2_pi_rows(per_unit, q))),
            )
        )
    for col in sorted(c for c in per_unit.columns if c.startswith("k_")):
        v = per_unit[col].to_numpy(float)
        v = v[np.isfinite(v) & (v > 0)]
        t = one_sample_t(np.log(v)) if len(v) else None
        pi = prediction_interval(_e2_pi_rows(per_unit, col))
        lo, hi = pi_ratio(pi)
        rows.append(
            dict(
                campaign=campaign,
                quantity=col,
                n=len(v),
                n_excluded=len(per_unit) - len(v),
                estimate=math.exp(t.mean) if t else np.nan,
                lo95=math.exp(t.lo95) if t and np.isfinite(t.lo95) else np.nan,
                hi95=math.exp(t.hi95) if t and np.isfinite(t.hi95) else np.nan,
                **_pi_fields(dict(pi, lo=lo, hi=hi)),
            )
        )
    ks = knee_summary(
        {
            r.unit: r.t_star if r.knee_status in ("ok", "flat") else np.nan
            for r in per_unit.itertuples()
            if r.knee_status in ("ok", "flat")
        },
        campaign,
        B,
    )
    rule = knee_rule_result or {}
    rows.append(
        dict(
            campaign=campaign,
            quantity="t_star_median",
            n=ks["n_units"],
            n_excluded=len(per_unit) - ks["n_units"],
            estimate=ks["median"],
            lo95=ks["lo"],
            hi95=ks["hi"],
            n_flat=ks["n_flat"],
            knee_rule_units=rule.get("n_units", np.nan),
            knee_rule_holds=rule.get("holds", np.nan),
        )
    )
    for name, ref in (
        ("t_star_over_theta_self50", theta_self50),
        ("t_star_over_theta_ann50", theta_ann50),
    ):
        if ref is not None and np.isfinite(ref):
            rows.append(
                dict(
                    campaign=campaign,
                    quantity=name,
                    n=ks["n_units"],
                    estimate=ks["median"] / ref,
                    lo95=ks["lo"] / ref,
                    hi95=ks["hi"] / ref,
                    note="descriptive",
                )
            )
    return pd.DataFrame(rows)


def e2_table(per_unit, summary):
    """e2.csv: per-field rows followed by the summaries.

    Args:
        per_unit: Per-field rows.
        summary: Result of e2_summary.

    Returns:
        DataFrame.
    """
    return pd.concat(
        [per_unit.assign(row_type="unit"), summary.assign(row_type="summary")],
        ignore_index=True,
    )


def per_plant_ok(raw, corr, gap):
    """Whether an estimate agrees across readings within ln 1.15.

    Args:
        raw: Raw value.
        corr: Chance-corrected value.
        gap: Gap-gated value.

    Returns:
        bool.
    """
    (r, tr), (c, tc), (g, tg) = _vb(raw), _vb(corr), _vb(gap)
    if "indeterminate" in (tr, tc, tg) or not np.all(np.isfinite([r, c, g])):
        return False
    return abs(g - r) <= LN_M and abs(c - r) <= LN_M


def shifted_record(rec, image_geom, pbar_h, f, variant, draw):
    """Copy of a label record shifted by one placebo draw.

    Args:
        rec: One label record (a dict as read from labels/).
        image_geom: Geometry of the frame for the placebo shifts
            (match.ShiftGeom).
        pbar_h: In-row plant spacing of the field divided by the camera height
            (p̄/h).
        f: Native focal length.
        variant: Placebo variant (e.g. "label1").
        draw: Index of the draw.

    Returns:
        Record dict.
    """
    nb = [m for m in rec["marks"] if not m["border"]]
    boxes = np.array([m["box"] for m in nb], float).reshape(-1, 4)
    rng = np.random.default_rng(
        match.derive_seed("placebo", variant, rec["image_id"], draw)
    )
    sb, keep, _ = match.placebo_shift(
        boxes,
        np.arange(len(nb)),
        image_geom,
        pbar_h,
        f,
        match.PLACEBO_VARIANTS[variant][1],
        rng,
    )
    marks = [m for m in rec["marks"] if m["border"]]
    for m, b0, b1, k in zip(nb, boxes, sb, keep):
        if k:
            dx, dy = float(b1[0] - b0[0]), float(b1[1] - b0[1])
            marks.append(
                dict(
                    m,
                    base=[m["base"][0] + dx, m["base"][1] + dy],
                    top=[m["top"][0] + dx, m["top"][1] + dy],
                    box=[float(v) for v in b1],
                )
            )
    return dict(rec, marks=marks)


def _abbott(r, rp):
    """Abbott's correction (r - r_p) / (1 - r_p)."""
    return (
        (r - rp) / (1.0 - rp) if np.isfinite(rp) and rp < 1.0 else float("nan")
    )


def band_edge_points(rec, strips):
    """Strip centres and edge rows of a record's far band.

    Args:
        rec: One label record (a dict as read from labels/).
        strips: Number of strips of the far-band edge (16).

    Returns:
        (x, rows), or None.
    """
    b = rec["band"].get(str(int(strips))) if rec.get("band") else None
    if b is None:
        return None
    W = float(rec["native_size"][0])
    n = len(b["edge_rows"])
    return np.array([(j + 0.5) * W / n for j in range(n)]), np.asarray(
        b["edge_rows"], float
    )


ANNOT_PAIRS = (
    ("A@1920", "A@8K"),
    ("B@1920", "A@8K"),
    ("B@8K", "A@8K"),
    ("A@1920", "B@8K"),
    ("A@8K", "B@8K"),
    ("B@1920", "B@8K"),
)
ANNOT_LABEL = {
    ("B@8K", "A@8K"): "consensus depth, censored by construction",
    ("A@8K", "B@8K"): "consensus depth, censored by construction",
    ("B@1920", "B@8K"): "theta_self50 (B)",
    ("A@1920", "A@8K"): "theta_self50 (A)",
    ("B@1920", "A@8K"): "theta_ann50 (B@1920 vs A@8K)",
    ("A@1920", "B@8K"): "",
}


def covariate(theta_mrad, f_in, campaign):
    """Covariate of plant sizes: ln θ (T) or ln of the size in input pixels (W).

    Args:
        theta_mrad: Angular plant size in mrad.
        f_in: Focal length of the 1x input in pixels.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        Array.
    """
    th = np.asarray(theta_mrad, float)
    return (
        np.log(th * np.asarray(f_in, float) / 1000.0)
        if campaign == "W"
        else np.log(th)
    )


def _test_boxes(rec):
    """Boxes of a record's non-border marks."""
    return np.array(
        [m["box"] for m in rec["marks"] if not m["border"]], float
    ).reshape(-1, 4)


def _gate_on_boxes(ref_gt, boxes, geom, image_id):
    """Gap gate between reference plants and boxes."""
    rx, rz, rv = (
        np.asarray(a)
        for a in geom.to_ground(
            image_id, ref_gt[["bc_x", "bc_y"]].to_numpy(float)
        )
    )
    tx, tz, tv = (
        np.asarray(a)
        for a in geom.to_ground(image_id, match.bottom_centre(boxes))
    )
    ref_pts = np.where(rv[:, None], np.column_stack([rx, rz]), np.nan)
    return match.gap_gate(
        np.column_stack([tx, tz]),
        tv,
        ref_pts,
        ref_gt["gap_ground_h"].to_numpy(float),
    ).T


def _ref_plants(ref_rec, frame_row, geom, strips, floor_t=6.0, gtset="ref"):
    """Eligible plants of a reference record."""
    floor = match.floor_mrad_for(
        frame_row["campaign"], frame_row["f_px"], floor_t
    )
    pt = match.plant_table(ref_rec, frame_row, geom, floor, strips, None, gtset)
    return pt[pt["role"] == "gt"].reset_index(drop=True)


def annotator_outcomes(
    ref_rec,
    test_rec,
    frame_row,
    geom,
    strips,
    gated=False,
    pbar_h=None,
    R=PLACEBO_R,
    floor_t=6.0,
):
    """Outcome of each reference plant against a test label set.

    Args:
        ref_rec: Reference record.
        test_rec: Test label record.
        frame_row: frames.csv row of the frame.
        geom: Geometry of the frames (match.GeomSet).
        strips: Number of strips of the far-band edge (16).
        gated: Use the gap gate.
        pbar_h: p̄/h of the field (for the placebo).
        R: Number of placebo draws per frame.
        floor_t: T floor of the reading in mrad.

    Returns:
        DataFrame of outcomes with placebo hits.
    """
    iid = ref_rec["image_id"]
    gt = _ref_plants(ref_rec, frame_row, geom, strips, floor_t)
    gate = match.label_gate(gt, test_rec, geom, strips) if gated else None
    oc = match.label_outcomes(gt, test_rec, strips, gate)
    yp = np.full(len(gt), np.nan)
    if pbar_h is not None and len(gt):
        sg = match.shift_geom(geom, iid, "label", float(frame_row["width"]))
        gate_fn = (
            (lambda sb: _gate_on_boxes(gt, sb, geom, iid)) if gated else None
        )
        hits = match.label_placebo_hits(
            match.plant_boxes(gt),
            _test_boxes(test_rec),
            sg,
            pbar_h,
            float(frame_row["f_px"]),
            "label1",
            iid,
            R,
            gate_fn,
        )
        yp = hits.mean(axis=0)
    return pd.DataFrame(
        {
            "plant_id": gt["plant_id"].to_numpy(),
            "image_id": iid,
            "campaign": frame_row["campaign"],
            "theta_mrad": gt["theta_mrad"].to_numpy(float),
            "f_in": gt["f_in"].to_numpy(float),
            "gap_input_px": gt["gap_input_px"].to_numpy(float),
            "hai_cay": gt["hai_cay"].to_numpy(),
            "Z_h": gt["Z_h"].to_numpy(float),
            "theta_bin": gt["theta_bin"].to_numpy(int),
            "outcome": oc["outcome"].to_numpy(),
            "yp": yp,
        }
    )


def annotator_fit(oc, bound="raw", bo_qua_as_hit=False, R=PLACEBO_R):
    """Detection model of a test label set against a reference.

    Args:
        oc: Outcomes (annotator_outcomes).
        bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
        bo_qua_as_hit: Count plants in skip boxes as found.
        R: Number of placebo draws per frame.

    Returns:
        Dict with θ50, its bound and the search-miss rate λ.
    """
    nan = float("nan")
    camp = oc["campaign"].iloc[0] if len(oc) else "T"
    x = covariate(oc["theta_mrad"], oc["f_in"], camp)
    hit = (
        oc["outcome"]
        .isin(("hit", "bo_qua") if bo_qua_as_hit else ("hit",))
        .to_numpy(float)
    )
    ids = oc["plant_id"].to_numpy(str)
    if bound == "raw":
        fit = pod.fit_3p(x, hit)
        cen = pod.censor_detail(fit, x, hit, ids=ids)
    else:
        yp = oc["yp"].to_numpy(float)
        c0, c1, gst = pod.fit_gamma(x, yp, R)
        if gst in ("zero", "ok"):
            fit = pod.fit_corrected(
                x, hit, pod.gamma_values(x, c0, c1), lapse=True
            )
        else:
            fit = pod.Fit("CL", "unfit_gamma", n=len(x), n_hit=float(hit.sum()))
        fit.c0, fit.c1, fit.gamma_status = c0, c1, gst
        cen = pod.censor_detail(
            fit,
            x,
            hit,
            "theta",
            pod.corrected_group_recalls(x, hit, yp, ids),
            ids,
        )
    return dict(
        model=fit.model,
        status=fit.status,
        n=fit.n,
        n_hit=fit.n_hit,
        theta50=fit.theta50,
        theta90=fit.theta90,
        theta90_uncond=fit.theta90_uncond,
        lam=fit.lam,
        sigma=fit.sigma,
        gamma_status=fit.gamma_status,
        censor_state=cen["state"],
        recorded_ln=cen.get("recorded_ln", nan),
        bound_type=cen["bound_type"],
        p5=cen.get("p5", nan),
        p95=cen.get("p95", nan),
    )


def boot_frame_indices(campaign, unit, n_frames, B=BOOT_B):
    """Frame resamples of a field.

    The same for every arm, input, seed and bound.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        unit: Held-out field (unit).
        n_frames: Number of frames of the cell.
        B: Number of bootstrap replicates.

    Returns:
        Array (B, n_frames) of indices.
    """
    return (
        np.stack(
            [
                np.random.default_rng(
                    match.derive_seed("boot", campaign, unit, b)
                ).integers(0, n_frames, n_frames)
                for b in range(B)
            ]
        )
        if n_frames
        else np.zeros((B, 0), int)
    )


def boot_summary(values, types):
    """2.5 and 97.5 percentiles of bootstrap values and the share not exact.

    Args:
        values: Replicate values.
        types: Their bound types.

    Returns:
        Dict.
    """
    v = np.asarray(values, float)
    t = np.asarray(types, object)
    fin = np.isfinite(v)
    return dict(
        lo=float(np.percentile(v[fin], 2.5)) if fin.any() else float("nan"),
        hi=float(np.percentile(v[fin], 97.5)) if fin.any() else float("nan"),
        frac_censored=float(np.mean(t != "exact")) if len(t) else float("nan"),
        n_finite=int(fin.sum()),
        B=len(v),
        label=OPTIMISTIC,
    )


def _annot_boot(oc, bound, campaign, B, R):
    """Frame bootstrap of an annotator fit."""
    frames = sorted(oc["image_id"].unique())
    by = {f: oc[oc["image_id"] == f] for f in frames}
    vals, types = [], []
    # Fixed key of the random stream of the annotator bootstrap; changing it
    # changes the draws.
    for idx in boot_frame_indices(campaign, "H2b", len(frames), B):
        r = annotator_fit(
            pd.concat([by[frames[i]] for i in idx], ignore_index=True),
            bound,
            False,
            R,
        )
        vals.append(r["recorded_ln"])
        types.append(r["bound_type"])
    return boot_summary(vals, types)


ANNOT_COLUMNS = (
    "test",
    "reference",
    "matcher",
    "bound",
    "y_rule",
    "scope",
    "split",
    "model",
    "status",
    "n",
    "n_hit",
    "n_boqua",
    "theta50",
    "theta90",
    "theta90_uncond",
    "lam",
    "sigma",
    "beta2",
    "gamma_status",
    "censor_state",
    "recorded_ln",
    "bound_type",
    "boot_lo",
    "boot_hi",
    "boot_frac_censored",
    "label",
    "version",
)


def annotator_pod_table(
    sets,
    frame_rows,
    geom,
    strips,
    pbar_h,
    campaign="T",
    pairs=ANNOT_PAIRS,
    matchers=("iou30", "gap"),
    B=BOOT_B,
    R=PLACEBO_R,
    version="first_complete",
    floor_t=6.0,
):
    """annot_2x2.csv: each test set against each reference, by matcher.

    Args:
        sets: {"A@1920" | "A@8K" | "B@1920" | "B@8K": {image_id: record}}.
        frame_rows: frames.csv rows by image_id.
        geom: Geometry of the frames (match.GeomSet).
        strips: Number of strips of the far-band edge (16).
        pbar_h: {image_id: p̄/h of its field}.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        pairs: (test, reference) pairs.
        matchers: Matchers to tabulate.
        B: Number of bootstrap replicates.
        R: Number of placebo draws per frame.
        version: Label version of the sets.
        floor_t: T floor of the reading in mrad.

    Returns:
        DataFrame of pooled raw and corrected fits with bootstrap intervals.
    """
    rows = []
    for (test, ref), m in itertools.product(pairs, matchers):
        frames = sorted(set(sets.get(test, {})) & set(sets.get(ref, {})))
        if not frames:
            continue
        oc = pd.concat(
            [
                annotator_outcomes(
                    sets[ref][f],
                    sets[test][f],
                    frame_rows[f],
                    geom,
                    strips,
                    m == "gap",
                    pbar_h[f],
                    R,
                    floor_t,
                )
                for f in frames
            ],
            ignore_index=True,
        )
        base = dict(
            test=test,
            reference=ref,
            matcher=m,
            label=ANNOT_LABEL.get((test, ref), ""),
            version=version,
        )

        def add(sub, bound, y_rule, scope, split, boot=None):
            r = annotator_fit(sub, bound, y_rule == "bo_qua=hit", R)
            b = boot or {}
            rows.append(
                dict(
                    base,
                    bound=bound,
                    y_rule=y_rule,
                    scope=scope,
                    split=split,
                    n_boqua=int((sub["outcome"] == "bo_qua").sum()),
                    boot_lo=b.get("lo", np.nan),
                    boot_hi=b.get("hi", np.nan),
                    boot_frac_censored=b.get("frac_censored", np.nan),
                    **{
                        k: r[k]
                        for k in (
                            "model",
                            "status",
                            "n",
                            "n_hit",
                            "theta50",
                            "theta90",
                            "theta90_uncond",
                            "lam",
                            "sigma",
                            "gamma_status",
                            "censor_state",
                            "recorded_ln",
                            "bound_type",
                        )
                    },
                )
            )

        for bound in ("raw", "corrected"):
            add(
                oc,
                bound,
                "bo_qua=miss",
                "pooled",
                "all",
                _annot_boot(oc, bound, campaign, B, R) if B else None,
            )
            add(oc, bound, "bo_qua=hit", "pooled", "all")
            for f in frames:
                add(oc[oc["image_id"] == f], bound, "bo_qua=miss", f, "all")
            for hv in (True, False, None):
                sub = oc[[_hai_key(h) is hv for h in oc["hai_cay"]]]
                if len(sub):
                    add(sub, bound, "bo_qua=miss", "pooled", f"hai_cay={hv}")
        ok = np.isfinite(oc["gap_input_px"]) & (oc["gap_input_px"] > 0)
        sub = oc[ok]
        if len(sub):
            j = pod.fit_joint(
                covariate(sub["theta_mrad"], sub["f_in"], campaign),
                np.log(sub["gap_input_px"]),
                (sub["outcome"] == "hit").to_numpy(float),
                lapse=True,
            )
            rows.append(
                dict(
                    base,
                    bound="raw",
                    y_rule="bo_qua=miss",
                    scope="pooled",
                    split="gap_model",
                    model="J",
                    status=j.status,
                    n=j.n,
                    n_hit=j.n_hit,
                    n_boqua=int((sub["outcome"] == "bo_qua").sum()),
                    theta50=j.theta50,
                    theta90=j.theta90,
                    lam=j.lam,
                    sigma=j.sigma,
                    beta2=j.beta2,
                )
            )
    return pd.DataFrame(rows).reindex(columns=list(ANNOT_COLUMNS))


def _hai_key(h):
    """Key of the two-plant flag."""
    return (
        None
        if h is None or (isinstance(h, float) and math.isnan(h))
        else bool(h)
    )


def annotator_ratio(annot):
    """θ_ann50 of B@1920 against A@8K divided by θ50 of B@8K against A@8K.

    Args:
        annot: Table of annotator_pod_table.

    Returns:
        DataFrame.
    """
    sel = annot[
        (annot["scope"] == "pooled")
        & (annot["split"] == "all")
        & (annot["y_rule"] == "bo_qua=miss")
    ]
    rows = []
    for (m, b), g in sel.groupby(["matcher", "bound"]):
        num = g[(g["test"] == "B@1920") & (g["reference"] == "A@8K")]
        den = g[(g["test"] == "B@8K") & (g["reference"] == "A@8K")]
        if len(num) and len(den):
            ln_ratio = num["recorded_ln"].iloc[0] - den["recorded_ln"].iloc[0]
            rows.append(
                dict(
                    matcher=m,
                    bound=b,
                    ratio=math.exp(ln_ratio),
                    num_state=num["censor_state"].iloc[0],
                    den_state=den["censor_state"].iloc[0],
                    label="lower bound only",
                )
            )
    return pd.DataFrame(rows)


def self_theta(annot):
    """θ_self50 rows.

    Each annotator's 1920-px labels against their own 8K labels.

    Args:
        annot: Table of annotator_pod_table.

    Returns:
        DataFrame.
    """
    return annot[
        ((annot["test"] == "B@1920") & (annot["reference"] == "B@8K"))
        | ((annot["test"] == "A@1920") & (annot["reference"] == "A@8K"))
    ].reset_index(drop=True)


def strip_depths(rec, geom, strips):
    """Per strip.

    The distance of the band edge and θ of the farthest non-border mark.

    Args:
        rec: One label record (a dict as read from labels/).
        geom: Geometry of the frames (match.GeomSet).
        strips: Number of strips of the far-band edge (16).

    Returns:
        DataFrame.
    """
    n = int(strips)
    W = float(rec["native_size"][0])
    pts = band_edge_points(rec, n)
    z = np.full(n, np.nan)
    if pts is not None:
        _, zz, ok = (
            np.asarray(v)
            for v in geom.to_ground(rec["image_id"], np.column_stack(pts))
        )
        z = np.where(ok, zz, np.nan)
    theta, nm = np.full(n, np.nan), np.zeros(n, int)
    best = np.full(n, np.inf)
    for m in rec["marks"]:
        if m["border"]:
            continue
        j = min(n - 1, max(0, int(m["base"][0] // (W / n))))
        nm[j] += 1
        if m["base"][1] < best[j]:
            best[j] = m["base"][1]
            theta[j] = (
                np.nan if m["theta_mrad"] is None else float(m["theta_mrad"])
            )
    return pd.DataFrame(
        {
            "strip": np.arange(n),
            "Z_h": z,
            "theta_far_mrad": theta,
            "n_marks": nm,
        }
    )


def reffree_depth(pairs, geom, strips, h_m, annotator):
    """Reference-free label depth of one annotator (8K minus 1920 px).

    Args:
        pairs: {image_id: (1920-px record, 8K record)}.
        geom: Geometry of the frames (match.GeomSet).
        strips: Number of strips of the far-band edge (16).
        h_m: Camera height in metres.
        annotator: Annotator, "A" or "B".

    Returns:
        (per-frame rows, summary rows).
    """
    per = []
    for iid, (r19, r8) in sorted(pairs.items()):
        a, b = strip_depths(r19, geom, strips), strip_depths(r8, geom, strips)
        both = (a["n_marks"] > 0) & (b["n_marks"] > 0)
        dz = (b["Z_h"] - a["Z_h"])[both]
        dt = (b["theta_far_mrad"] - a["theta_far_mrad"])[both]
        per.append(
            dict(
                annotator=annotator,
                image_id=iid,
                n_strips=int(both.sum()),
                dZ_h=float(dz.mean()) if np.isfinite(dz).any() else np.nan,
                dtheta_mrad=(
                    float(dt.mean()) if np.isfinite(dt).any() else np.nan
                ),
            )
        )
    per = pd.DataFrame(per)
    rows = []
    for q, col, scale in (
        ("bandedge_Z_h", "dZ_h", 1.0),
        ("bandedge_Z_m", "dZ_h", h_m),
        ("theta_far_mrad", "dtheta_mrad", 1.0),
    ):
        v = per[col].to_numpy(float) * scale if len(per) else np.zeros(0)
        t = one_sample_t(v[np.isfinite(v)], 0.0, "greater")
        rows.append(
            dict(
                annotator=annotator,
                quantity=q,
                n_frames=t.n,
                mean_8k_minus_1920=t.mean,
                lo95=t.lo95,
                hi95=t.hi95,
                df=t.df,
            )
        )
    return per, pd.DataFrame(rows)


DECOMP_CATEGORIES = ("kept", "sampling", "annotator", "inconsistent")


def decomposition_plants(
    a_rec,
    b1920_rec,
    b8k_rec,
    frame_row,
    geom,
    strips,
    gated=False,
    pbar_h=None,
    R=PLACEBO_R,
    floor_t=6.0,
):
    """Classification of each eligible 8K plant of A by B's two label sets.

    Kept (matched by B's 1920-px labels), resolution (by B's 8K labels only) or
    annotator (by neither).

    Args:
        a_rec: A's 8K record.
        b1920_rec: B's 1920-px record.
        b8k_rec: B's 8K record.
        frame_row: frames.csv row of the frame.
        geom: Geometry of the frames (match.GeomSet).
        strips: Number of strips of the far-band edge (16).
        gated: Use the gap gate.
        pbar_h: p̄/h of the field.
        R: Number of placebo draws per frame.
        floor_t: T floor of the reading in mrad.

    Returns:
        DataFrame, one row per plant.
    """
    iid = a_rec["image_id"]
    gt = _ref_plants(a_rec, frame_row, geom, strips, floor_t)
    hit = {}
    for name, rec in (("1920", b1920_rec), ("8k", b8k_rec)):
        gate = match.label_gate(gt, rec, geom, strips) if gated else None
        hit[name] = (
            match.label_outcomes(gt, rec, strips, gate)["outcome"] == "hit"
        ).to_numpy()
    out = pd.DataFrame(
        {
            "plant_id": gt["plant_id"].to_numpy(),
            "image_id": iid,
            "theta_bin": gt["theta_bin"].to_numpy(int),
            "Z_h": gt["Z_h"].to_numpy(float),
            "m1920": hit["1920"],
            "m8k": hit["8k"],
        }
    )
    out["category"] = np.where(
        out["m1920"], "kept", np.where(out["m8k"], "sampling", "annotator")
    )
    out["inconsistent"] = out["m1920"] & ~out["m8k"]
    out["p1920"], out["p_any"] = np.nan, np.nan
    if pbar_h is not None and len(gt):
        sg = match.shift_geom(geom, iid, "label", float(frame_row["width"]))
        f = float(frame_row["f_px"])
        gate_fn = (
            (lambda sb: _gate_on_boxes(gt, sb, geom, iid)) if gated else None
        )
        h19 = match.label_placebo_hits(
            match.plant_boxes(gt),
            _test_boxes(b1920_rec),
            sg,
            pbar_h,
            f,
            "label1",
            iid,
            R,
            gate_fn,
        )
        h8 = match.label_placebo_hits(
            match.plant_boxes(gt),
            _test_boxes(b8k_rec),
            sg,
            pbar_h,
            f,
            "label1",
            iid,
            R,
            gate_fn,
        )
        out["p1920"], out["p_any"] = h19.mean(axis=0), (h19 | h8).mean(axis=0)
    return out


def _bin_index(v, edges):
    """Bin index of values."""
    v = np.asarray(v, float)
    idx = np.searchsorted(np.asarray(edges, float), v, side="right") - 1
    return np.where(
        np.isfinite(v) & (idx >= 0) & (idx < len(edges) - 1), idx, -1
    )


def decomposition_table(plants, matcher="iou30"):
    """decomposition.csv.

    Counts and shares by size and distance bin, chance-corrected.

    Args:
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        matcher: Matcher: "iou30" or "gap" (or "iou50").

    Returns:
        DataFrame.
    """
    df = plants.assign(
        z_bin=_bin_index(plants["Z_h"], pod.Z_BINS_H),
        any=plants["m1920"] | plants["m8k"],
    )
    rows = []
    for scope, sub in [("pooled", df)] + [
        (f, g) for f, g in df.groupby("image_id", sort=True)
    ]:
        for by in ("theta_bin", "z_bin"):
            for b, g in [("all", sub)] + [
                (int(k), x) for k, x in sub.groupby(by, sort=True)
            ]:
                n = len(g)
                c = {
                    k: int((g["category"] == k).sum())
                    for k in DECOMP_CATEGORIES[:3]
                }
                c["inconsistent"] = int(g["inconsistent"].sum())
                kept, anys = c["kept"] / n, float(g["any"].mean())
                k_c, a_c = (
                    _abbott(kept, float(g["p1920"].mean())),
                    _abbott(anys, float(g["p_any"].mean())),
                )
                rows.append(
                    dict(
                        matcher=matcher,
                        scope=scope,
                        by=by,
                        bin=b,
                        n=n,
                        **c,
                        **{f"share_{k}": c[k] / n for k in DECOMP_CATEGORIES},
                        p1920=float(g["p1920"].mean()),
                        p_any=float(g["p_any"].mean()),
                        kept_c=k_c,
                        sampling_c=a_c - k_c,
                        annotator_c=1.0 - a_c,
                    )
                )
    return pd.DataFrame(rows)


def _z50_m(uv, h_m):
    """Z50 in metres of a unit value."""
    if uv is None or not np.isfinite(uv.value):
        return float("nan"), "indeterminate"
    return h_m * math.exp(uv.value), uv.bound_type


def unit_dz50_m(
    table,
    cid,
    units,
    bound="raw",
    op="fp",
    matcher="iou30",
    campaign="T",
    h_m=None,
    inputs=INPUTS,
    **sel,
):
    """Per field Z50(b) - Z50(a) in metres for a contrast L_a - L_b.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        cid: Contrast identifier, a key of stats.CONTRASTS.
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
        op: Operating point: "fp" (log-average over the FP-matched points) or
            "tau0.25" (fixed τ = 0.25).
        matcher: Matcher: "iou30" or "gap" (or "iou50").
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        h_m: Camera height.
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        Rows.
    """
    (arm_a, in_a), (arm_b, in_b), _ = CONTRASTS[cid]
    hm = camera_h_m(campaign) if h_m is None else h_m
    out = []
    for u in units:
        za = _z50_m(
            table.get(
                u,
                arm_a,
                in_a,
                bound,
                op,
                matcher,
                "M",
                campaign=campaign,
                inputs=inputs,
                **sel,
            ),
            hm,
        )
        zb = _z50_m(
            table.get(
                u,
                arm_b,
                in_b,
                bound,
                op,
                matcher,
                "M",
                campaign=campaign,
                inputs=inputs,
                **sel,
            ),
            hm,
        )
        out.append((u, *contrast(zb, za)))
    return out


def bound_sentence(rows, what, unit="m", digits=2, min_units=MIN_UNITS):
    """Sentence stating the bounds of a mean over fields.

    The sentence reads "<what>: at least L, at most U (95 %)" for the mean of
    per-field values with bounds.

    Args:
        rows: Rows (unit, value, bound type).
        what: What is measured.
        unit: Unit of the values.
        digits: Decimals.
        min_units: Minimum number of fields.

    Returns:
        Sentence.
    """
    V = _valid(rows)
    lo_set = [v for _, v, bt in V if bt in ("exact", "lower")]
    hi_set = [v for _, v, bt in V if bt in ("exact", "upper")]
    lo = one_sample_t(lo_set).lo95 if len(lo_set) >= min_units else float("nan")
    hi = one_sample_t(hi_set).hi95 if len(hi_set) >= min_units else float("nan")
    fmt = lambda x: (
        f"{x:.{digits}f} {unit}" if np.isfinite(x) else "not estimable"
    )
    return dict(
        lo=lo,
        hi=hi,
        n_lo=len(lo_set),
        n_hi=len(hi_set),
        sentence=f"{what}: at least {fmt(lo)}, at most {fmt(hi)} (95 %)",
    )


def d1920_kept(a_gt, b_rec, gate=None):
    """D_1920 rule on plant-table rows.

    Which of A's eligible plants B also labelled at 1920 px.

    Args:
        a_gt: A's eligible plants.
        b_rec: B's 1920-px record.
        gate: Optional gap gate.

    Returns:
        bool array.
    """
    tb = _test_boxes(b_rec)
    elig = np.array(
        [
            not boxmatch.in_boxes(b, b_rec["bo_qua"])
            for b in a_gt[["base_x", "base_y"]].to_numpy(float)
        ],
        bool,
    )
    kept = np.zeros(len(a_gt), bool)
    idx = np.flatnonzero(elig)
    if len(idx) and len(tb):
        g = None if gate is None else np.asarray(gate, bool)[idx]
        iou = match.iou_matrix(match.plant_boxes(a_gt.iloc[idx]), tb)
        for i, _, _ in match.hungarian_match(iou, match.IOU_PRIMARY, g):
            kept[idx[i]] = True
    return kept


def d1920_diagnostics(frames, geom, strips, pbar_h, R=PLACEBO_R, floor_t=6.0):
    """Per size bin of A's eligible plants.

    The share kept in D_1920 and its placebo rate.

    Args:
        frames: (frames.csv row, A's record, B's record) per T frame.
        geom: Geometry of the frames (match.GeomSet).
        strips: Number of strips of the far-band edge (16).
        pbar_h: {image_id: p̄/h}.
        R: Number of placebo draws per frame.
        floor_t: T floor of the reading in mrad.

    Returns:
        DataFrame.
    """
    per = []
    for frow, ra, rb in frames:
        iid = ra["image_id"]
        gt = _ref_plants(ra, frow, geom, strips, floor_t)
        if not len(gt):
            continue
        kept = d1920_kept(gt, rb)
        kept_gap = d1920_kept(gt, rb, match.label_gate(gt, rb, geom, strips))
        oc = match.label_outcomes(gt, rb, strips)
        near = match.label_near_miss(gt, rb, strips, oc)
        sg = match.shift_geom(geom, iid, "label", float(frow["width"]))
        pl = np.zeros(len(gt))
        for r in range(R):
            pl += d1920_kept(
                gt,
                shifted_record(
                    rb, sg, pbar_h[iid], float(frow["f_px"]), "label1", r
                ),
            )
        per.append(
            pd.DataFrame(
                {
                    "theta_bin": gt["theta_bin"].to_numpy(int),
                    "kept": kept,
                    "kept_gap": kept_gap,
                    "placebo": pl / R,
                    "near_miss": near & ~kept,
                }
            )
        )
    df = (
        pd.concat(per, ignore_index=True)
        if per
        else pd.DataFrame(
            columns=["theta_bin", "kept", "kept_gap", "placebo", "near_miss"]
        )
    )
    rows = []
    for b, g in [("all", df)] + [
        (int(k), x) for k, x in df.groupby("theta_bin", sort=True)
    ]:
        rows.append(
            dict(
                theta_bin=b,
                n=len(g),
                share_kept=float(g["kept"].mean()) if len(g) else np.nan,
                placebo_rate=float(g["placebo"].mean()) if len(g) else np.nan,
                share_kept_gap=(
                    float(g["kept_gap"].mean()) if len(g) else np.nan
                ),
                near_miss_rate=(
                    float(g["near_miss"].mean()) if len(g) else np.nan
                ),
            )
        )
    out = pd.DataFrame(rows)
    out["base_distance_sensitivity_needed"] = out["near_miss_rate"] > 0.05
    return out


W_RULES = {
    ("P2", "supported"): ("ge", LN_M),
    ("P2", "refuted"): ("lt", LN_M),
    ("P3", "does not substitute"): ("gt", 0.0),
    ("P3", "substitutes"): ("lt", LN_M),
    ("P3", "partial"): ("between", (0.0, LN_M)),
    ("P4", "does not substitute"): ("gt", 0.0),
    ("P4", "substitutes"): ("lt", LN_M),
    ("P4", "partial"): ("between", (0.0, LN_M)),
}
W_CONTRAST = {"P2": "P2D", "P3": "dP3", "P4": "dP4"}


def w_on_side(value, bound_type, side, thr):
    """Whether a W value lies on T's side of a threshold, given its bound type.

    Args:
        value: W value.
        bound_type: Its bound type.
        side: ">=", ">" or "<".
        thr: Threshold.

    Returns:
        True, False or None (undetermined).
    """
    if bound_type not in ("exact", "upper", "lower") or not np.isfinite(value):
        return False
    if side == "ge":
        return value >= thr and bound_type in ("exact", "lower")
    if side == "gt":
        return value > thr and bound_type in ("exact", "lower")
    if side == "lt":
        return value < thr and bound_type in ("exact", "upper")
    return thr[0] < value < thr[1] and bound_type == "exact"


def _side_prob(mu, sd, side, thr):
    """Probability of a value being on a side under a normal model."""
    if side in ("ge", "gt"):
        return float(sps.norm.cdf((mu - thr) / sd))
    if side == "lt":
        return float(sps.norm.cdf((thr - mu) / sd))
    return float(
        sps.norm.cdf((thr[1] - mu) / sd) - sps.norm.cdf((thr[0] - mu) / sd)
    )


def w_claim(test, t_category, w_readings, t_mean=None, t_sd=None):
    """Whether W agrees in direction with a T conclusion.

    Args:
        test: Test name, P1 to P4.
        t_category: T's outcome category.
        w_readings: W values per reading.
        t_mean: T's mean.
        t_sd: T's SD between fields.

    Returns:
        Dict with the claim.
    """
    rule = W_RULES.get((test, t_category))
    if rule is None:
        return dict(
            test=test,
            t_category=t_category,
            claim="none",
            consistent=None,
            statement="T inconclusive or n/a: W claims nothing on this test",
            error=None,
        )
    side, thr = rule
    n_units = max((len(r) for r in w_readings.values()), default=0)
    ok = bool(w_readings) and all(
        len(r) == n_units and all(w_on_side(v, bt, side, thr) for _, v, bt in r)
        for r in w_readings.values()
    )
    err = 2.0 ** (-n_units) if n_units else float("nan")
    if ok:
        return dict(
            test=test,
            t_category=t_category,
            claim="consistent",
            consistent=True,
            error=err,
            statement=f"{W_CONSISTENT}; error {W_ERROR}",
        )
    power = (
        _side_prob(t_mean, t_sd, side, thr) ** n_units
        if t_mean is not None and t_sd and t_sd > 0
        else float("nan")
    )
    return dict(
        test=test,
        t_category=t_category,
        claim="not reproduced",
        consistent=False,
        error=err,
        power=power,
        statement=f"not reproduced at unit level; power ~ {power:.2f}",
    )


def w_claims(
    t_result, w_table, t_table, w_units=W_UNITS, t_units=T_UNITS, inputs=INPUTS
):
    """The W check of each test with a T conclusion (P2, P3, P4).

    Args:
        t_result: Result of decide_campaign for T.
        w_table: Unit values of W.
        t_table: Unit values of T.
        w_units: W fields.
        t_units: T fields.
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.

    Returns:
        DataFrame.
    """
    rows = []
    for test, cid in W_CONTRAST.items():
        cat = t_result["decisions"][test].category
        reads = {
            f"{b}|fp": unit_contrasts(
                w_table, cid, w_units, b, "fp", "iou30", "W", inputs
            )
            for b in ("raw", "corrected")
        }
        tv = [
            v
            for _, v, _ in _valid(
                unit_contrasts(
                    t_table, cid, t_units, "raw", "fp", "iou30", "T", inputs
                )
            )
        ]
        tt = one_sample_t(tv)
        r = w_claim(test, cat, reads, tt.mean, tt.sd)
        r["w_values"] = json.dumps(
            {rho: [(u, v, bt) for u, v, bt in rr] for rho, rr in reads.items()}
        )
        rows.append(r)
    return pd.DataFrame(rows)


BOOT_PLAN = {"neutral": {"iou30": ("2P", "C:label1")}}
BOOT_CELLS = (
    ("F", "1x"),
    ("D_1920", "1x"),
    ("R_1920", "1x"),
    ("D3", "1x"),
    ("D3", "2x"),
    ("R3", "1x"),
    ("D3rem", "h2x"),
)


def _cache_frames(cache):
    """Frame list of a cache."""
    a = cache.arrays
    img = np.array([p.rsplit("#", 1)[0] for p in a["plant_id"]], dtype=object)
    return {
        str(f): (np.flatnonzero(img == f), np.flatnonzero(a["det_image"] == f))
        for f in a["frames"]
    }


def resample_cache(cache, frame_idx):
    """A ScoreCache over resampled frames (duplicates allowed).

    Args:
        cache: One scored cell (match.ScoreCache).
        frame_idx: Indices into the cache's frames.

    Returns:
        ScoreCache.
    """
    a = cache.arrays
    per = _cache_frames(cache)
    frames = [str(a["frames"][i]) for i in frame_idx]
    pi = (
        np.concatenate([per[f][0] for f in frames])
        if frames
        else np.zeros(0, int)
    )
    di = (
        np.concatenate([per[f][1] for f in frames])
        if frames
        else np.zeros(0, int)
    )
    out = dict(
        plant_id=a["plant_id"][pi],
        det_conf=a["det_conf"][di],
        det_image=a["det_image"][di],
        n_frames=np.int64(len(frames)),
        frames=np.array(frames, dtype=str),
    )
    for k, v in a.items():
        if k.startswith("mc_") and v.ndim == 1:
            out[k] = v[pi]
        elif k.startswith("mc_pl_"):
            out[k] = v[:, pi]
        elif k.startswith("det_status_"):
            out[k] = v[di]
    return match.ScoreCache(
        key=dict(cache.key), arrays=out, meta=dict(cache.meta)
    )


def bootstrap_unit(
    caches, plants, fp_star, B=BOOT_B, plan=BOOT_PLAN, min_seeds=MIN_SEEDS
):
    """Frame bootstrap of one field × arm × input.

    Each replicate resamples the field's test frames (the same draws for every
    arm, input, seed and bound, so contrasts are paired); τ is re-matched with
    FP* fixed and the fits are redone.

    Args:
        caches: Scored cells of the field's seeds.
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        fp_star: FP*: the false positives per frame that set the operating
            points.
        B: Number of bootstrap replicates.
        plan: Fits per false-positive rule and matcher.
        min_seeds: Minimum number of seeds with a fit for a field value.

    Returns:
        Replicate rows.

    Raises:
        ValueError: If the seeds' frame lists differ.
    """
    frames = [tuple(map(str, c.arrays["frames"])) for c in caches]
    if len(set(frames)) != 1:
        raise ValueError(
            "bootstrap pairing needs the same frames in every cache of the unit"
        )
    k = caches[0].key
    fsha = hashlib.sha256("|".join(frames[0]).encode()).hexdigest()[:16]
    idx_all = boot_frame_indices(k["campaign"], k["unit"], len(frames[0]), B)
    rows = []
    for b, idx in enumerate(idx_all):
        recs = []
        for c in caches:
            cb = resample_cache(c, idx)
            th, _ = pod.pod_cell(
                cb,
                plants,
                pod.cell_taus(cb, {"neutral": fp_star}),
                dict(plan=plan),
            )
            recs += th
        fits = pd.DataFrame(recs)
        for bound in sorted(fits["bound"].unique()):
            uv = unit_value(
                fits[(fits["bound"] == bound) & (fits["matcher"] == "iou30")],
                min_seeds=min_seeds,
            )
            rows.append(
                dict(
                    b=b,
                    bound=bound,
                    value=uv.value,
                    bound_type=uv.bound_type,
                    n_seeds=uv.n_seeds,
                    frames_sha=fsha,
                )
            )
    return pd.DataFrame(
        rows,
        columns=["b", "bound", "value", "bound_type", "n_seeds", "frames_sha"],
    )


def boot_unit_summaries(boot, campaign="T", inputs=INPUTS):
    """Bootstrap summaries of the key cells for UnitTable.frame.

    Args:
        boot: Bootstrap replicates of the key cells, {(unit, arm, input key):
            rows} (score_run.bootstrap_key_cells).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.

    Returns:
        {key: summary}.
    """
    out = {}
    for (u, arm, ik), reps in boot.items():
        inp, merge = inputs[ik]
        for bound, g in reps.groupby("bound"):
            key = (
                campaign,
                u,
                arm,
                inp,
                merge,
                "",
                "A",
                6.0,
                "neutral",
                "iou30",
                bound,
                "2P" if bound == "raw" else "C",
                "",
                "fp",
                "L",
            )
            out[key] = boot_summary(g["value"], g["bound_type"])
    return out


def paired_boot_contrast(reps_a, reps_b):
    """Replicate contrasts a - b of two bootstrapped cells of one field.

    Args:
        reps_a: Replicates of a.
        reps_b: Replicates of b.

    Returns:
        List of (value, bound type).

    Raises:
        ValueError: If the two cells resampled different frames.
    """
    if "frames_sha" not in reps_a or "frames_sha" not in reps_b:
        raise ValueError(
            "bootstrap replicates without a frame-list hash cannot be paired"
        )
    fa, fb = set(reps_a["frames_sha"]), set(reps_b["frames_sha"])
    if len(fa) != 1 or fa != fb:
        raise ValueError(
            f"the two cells resampled different frame lists ({sorted(fa)} vs"
            f" {sorted(fb)}); no paired contrast"
        )
    m = reps_a.merge(reps_b, on=["b", "bound"], suffixes=("_a", "_b"))
    vb = [
        contrast((r.value_a, r.bound_type_a), (r.value_b, r.bound_type_b))
        for r in m.itertuples(index=False)
    ]
    return pd.DataFrame(
        {
            "b": m["b"],
            "bound": m["bound"],
            "value": [v for v, _ in vb],
            "bound_type": [t for _, t in vb],
        }
    )


def seed_contrast_var(a, b):
    """Seed variance of a contrast divided by the number of seeds.

    Args:
        a: First value.
        b: Second value.

    Returns:
        Value, or NaN.
    """
    sa, sb = dict(a.seed_values), dict(b.seed_values)
    c = np.array([sa[s] - sb[s] for s in sorted(set(sa) & set(sb))], float)
    c = c[np.isfinite(c)]
    return float(np.var(c, ddof=1) / len(c)) if len(c) >= 2 else float("nan")


def fixed_field_contrast(
    table, cid, units, boot, bound="raw", campaign="T", inputs=INPUTS, **sel
):
    """Fixed-field interval of a contrast from bootstrap and seed variances.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        cid: Contrast identifier, a key of stats.CONTRASTS.
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        boot: Bootstrap replicates of the key cells, {(unit, arm, input key):
            rows} (score_run.bootstrap_key_cells).
        bound: Reading of the fit: "raw" or "corrected" (chance-corrected).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        Result of fixed_field.
    """
    (arm_a, in_a), (arm_b, in_b), _ = CONTRASTS[cid]
    c, var, left = [], [], 0
    for u in units:
        a = table.get(
            u, arm_a, in_a, bound, "fp", campaign=campaign, inputs=inputs, **sel
        )
        b = table.get(
            u, arm_b, in_b, bound, "fp", campaign=campaign, inputs=inputs, **sel
        )
        ra, rb = boot.get((u, arm_a, in_a)), boot.get((u, arm_b, in_b))
        if (
            a is None
            or b is None
            or ra is None
            or rb is None
            or contrast(a, b)[1] != "exact"
        ):
            left += 1
            continue
        rep = paired_boot_contrast(
            ra[ra["bound"] == bound], rb[rb["bound"] == bound]
        )["value"].to_numpy(float)
        rep = rep[np.isfinite(rep)]
        sv = seed_contrast_var(a, b)
        if len(rep) < 2 or not np.isfinite(sv):
            left += 1
            continue
        c.append(contrast(a, b)[0])
        var.append(float(np.var(rep, ddof=1)) + sv)
    if not c:
        return dict(
            n=0,
            mean=float("nan"),
            se=float("nan"),
            lo=float("nan"),
            hi=float("nan"),
            n_left_out=left,
        )
    return dict(fixed_field(c, var), n_left_out=left)


def unit_codecs(frame_rows, campaign="T"):
    """Video codec of each field from frames.csv.

    Args:
        frame_rows: frames.csv rows by image_id.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        {unit: codec}.

    Raises:
        ValueError: If the frames of a field disagree.
    """
    out = {}
    for r in frame_rows:
        if r["campaign"] != campaign or r["role"] in (
            "practice",
            "calib",
            "reserve",
        ):
            continue
        u = labels.analysis_unit(r)
        if out.setdefault(u, r["codec"]) != r["codec"]:
            raise ValueError(f"unit {u} mixes codecs {out[u]} and {r['codec']}")
    return out


DECISION_COLUMNS = (
    "test",
    "option",
    "category",
    "p_final",
    "rejected",
    "level",
    "guard_holds",
    "guard_n_uncensored",
    "prerequisite",
    "coprimary",
    "per_plant_ok",
    "category_gap",
)
ESTIMAND_COLUMNS = (
    "contrast_id",
    "role",
    "reading",
    "matcher",
    "n",
    "mean",
    "t_lo95",
    "t_hi95",
    "pi95_lo",
    "pi95_hi",
    "pi95_ratio_lo",
    "pi95_ratio_hi",
    "pi95_status",
    "pi95_reason",
    "nb_lo95",
    "nb_hi95",
    "ff_lo95",
    "ff_hi95",
    "tobit_mean",
    "tobit_lo95",
    "tobit_hi95",
    "n_censored",
    "n_indeterminate",
    "codec_means",
    "per_unit",
    "per_plant_ok",
    "dZ50_m",
    "dZ50_lo95_m",
    "dZ50_hi95_m",
    "dZ50_pi95_lo_m",
    "dZ50_pi95_hi_m",
    "dZ50_pi95_status",
    "dZ50_pi95_reason",
    "bound_lo_m",
    "bound_hi_m",
    "bound_sentence",
)
ROUTE_COLUMNS = (
    "route",
    "arm",
    "input",
    "Z50_m",
    "Z50_lo",
    "Z50_hi",
    "Z90_m",
    "theta50",
    "theta90",
    "dZ50_vs_F_m",
    "dZ50_lo",
    "dZ50_hi",
    "rows_per_pass",
    "rows_per_pass_tertiles",
    "compute_ms",
    "gflops",
    "per_plant_ok",
    "Z50_sentence",
    "dZ50_sentence",
)
ROUTES = (
    ("8K labels", "F", "1x"),
    ("1920 labels", "D_1920", "1x"),
    ("1920 labels, background", "D_1920_bg", "1x"),
    ("shallow labels", "D3", "1x"),
    ("shallow + real 2x", "D3", "2x"),
    ("shallow + remedy + interpolated 2x", "D3rem", "h2x"),
    ("near-only labels", "D_Z", "1x"),
)


def decisions_table(result):
    """decisions.csv: P1-P4 under the chosen option and the other one.

    Args:
        result: Result of decide_campaign.

    Returns:
        DataFrame.
    """
    rows = []
    for opt, dec in (
        (result["option"], result["decisions"]),
        (
            "B" if result["option"] == "A" else "A",
            result["decisions_sensitivity"],
        ),
    ):
        lv = {s["name"]: s for s in result["family"][opt]}
        for test, d in dec.items():
            names = {
                "P1": ("P1",),
                "P2": ("P2",),
                "P3": ("NI3", "INF3"),
                "P4": ("NI4", "INF4"),
            }[test]
            rows.append(
                dict(
                    test=test,
                    option=opt,
                    category=d.category,
                    p_final="|".join(
                        f"{n}={result['claims'][n]['p_final']:.6g}"
                        for n in names
                    ),
                    rejected="|".join(
                        n for n in names if n in result["rejected"][opt]
                    ),
                    level="|".join(
                        f"{n}={lv[n]['level']:.6g}" for n in names if n in lv
                    ),
                    guard_holds=result["guard"]["by_test"].get(
                        test, result["guard"]
                    )["holds"],
                    guard_n_uncensored=result["guard"]["by_test"].get(
                        test, result["guard"]
                    )["n_uncensored"],
                    prerequisite=result["prerequisite"]["holds"],
                    coprimary=test in result["coprimary"],
                    per_plant_ok=result.get("per_plant_ok", {}).get(
                        test, np.nan
                    ),
                    category_gap=result.get("gap_categories", {}).get(test, ""),
                )
            )
    return pd.DataFrame(rows, columns=list(DECISION_COLUMNS))


def estimands_table(
    table,
    units,
    campaign="T",
    cids=tuple(CONTRASTS),
    matchers=("iou30", "iou50", "gap"),
    codecs=None,
    boot=None,
    inputs=INPUTS,
    **sel,
):
    """estimands.csv.

    Per contrast, reading and matcher, the mean with its intervals.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        cids: Contrasts.
        matchers: Matchers to tabulate.
        codecs: Codec by field.
        boot: Bootstrap replicates of the key cells.
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        DataFrame.
    """
    rows = []
    for cid, m, b, op in itertools.product(
        cids, matchers, ("raw", "corrected"), ("fp", FIXED_OP)
    ):
        rs = unit_contrasts(
            table, cid, units, b, op, m, campaign, inputs, **sel
        )
        U = _valid(rs)
        if not U:
            continue
        v = [x for _, x, _ in U]
        t, nb = one_sample_t(v), nadeau_bengio(v, NB_RATIO[campaign])
        tob = tobit_mean(v, [bt for *_, bt in U])
        ff = (
            fixed_field_contrast(
                table, cid, units, boot, b, campaign, inputs, **sel
            )
            if boot and op == "fp" and m == "iou30"
            else {}
        )
        cm = {}
        for codec in sorted(set((codecs or {}).values())):
            cv = [x for u, x, _ in U if codecs.get(u) == codec]
            cm[codec] = float(np.mean(cv)) if cv else None
        ok = np.nan
        if m == "iou30" and b == "raw":
            means = []
            for bb, mm in (
                ("raw", "iou30"),
                ("corrected", "iou30"),
                ("raw", "gap"),
            ):
                rr = unit_contrasts(
                    table, cid, units, bb, op, mm, campaign, inputs, **sel
                )
                vv = _valid(rr)
                means.append(
                    (
                        float(np.mean([x for _, x, _ in vv])) if vv else np.nan,
                        "indeterminate" if len(vv) < len(rr) else "exact",
                    )
                )
            ok = per_plant_ok(*means)
        dz = unit_dz50_m(
            table, cid, units, b, op, m, campaign, None, inputs, **sel
        )
        tz = one_sample_t([x for _, x, _ in _valid(dz)])
        (arm_a, in_a), (arm_b, in_b), _ = CONTRASTS[cid]
        bs = bound_sentence(dz, f"Z50({arm_b}@{in_b}) - Z50({arm_a}@{in_a})")
        rows.append(
            dict(
                contrast_id=cid,
                role=CONTRASTS[cid][2],
                reading=f"{b}|{op}",
                matcher=m,
                n=t.n,
                mean=t.mean,
                t_lo95=t.lo95,
                t_hi95=t.hi95,
                nb_lo95=nb.lo95,
                nb_hi95=nb.hi95,
                ff_lo95=ff.get("lo", np.nan),
                ff_hi95=ff.get("hi", np.nan),
                tobit_mean=tob["mu"],
                tobit_lo95=tob["lo"],
                tobit_hi95=tob["hi"],
                n_censored=sum(bt != "exact" for *_, bt in U),
                n_indeterminate=len(rs) - len(U),
                codec_means=json.dumps(cm),
                per_unit=json.dumps({u: [x, bt] for u, x, bt in rs}),
                per_plant_ok=ok,
                dZ50_m=tz.mean,
                dZ50_lo95_m=tz.lo95,
                dZ50_hi95_m=tz.hi95,
                bound_lo_m=bs["lo"],
                bound_hi_m=bs["hi"],
                bound_sentence=bs["sentence"],
                **_pi_fields(prediction_interval(rs), ratio=True),
                **_pi_fields(prediction_interval(dz), "dZ50_pi95", "_m"),
            )
        )
    for rid in RATIOS:
        ratio, n = recovery_ratio(
            table, rid, units, campaign=campaign, inputs=inputs, **sel
        )
        rows.append(
            dict(
                contrast_id=rid,
                role="descriptive",
                reading="raw|fp",
                matcher="iou30",
                n=n,
                mean=ratio,
                bound_sentence="n/a (ratio, no metres)",
            )
        )
    return pd.DataFrame(rows, columns=list(ESTIMAND_COLUMNS))


def _reading_mean(
    table, units, arm, inp, bound, matcher, campaign, inputs, **sel
):
    """Mean over fields of one arm and input for a reading."""
    vals = [
        table.get(
            u,
            arm,
            inp,
            bound,
            "fp",
            matcher,
            campaign=campaign,
            inputs=inputs,
            **sel,
        )
        for u in units
    ]
    ok = [
        v.value
        for v in vals
        if v is not None
        and v.bound_type != "indeterminate"
        and np.isfinite(v.value)
    ]
    return (float(np.mean(ok)) if ok else float("nan")), (
        "exact" if len(ok) == len(units) else "indeterminate"
    )


def routes_table(
    table,
    units,
    campaign="T",
    h_m=None,
    rows_per_pass=None,
    compute=None,
    extra_routes=(),
    inputs=INPUTS,
    **sel,
):
    """routes.csv.

    Per labelling route (arm and input), Z50, Z90, θ50, θ90 and ΔZ50 against F.

    Args:
        table: Unit values of a campaign (stats.UnitTable).
        units: Held-out fields (units) to use, e.g. stats.T_UNITS.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        h_m: Camera height (default the campaign's).
        rows_per_pass: Rows per pass by arm.
        compute: Optional (ms per image, GFLOPs) by input.
        extra_routes: More (name, arm, input).
        inputs: Input keys of the cells, as stats.INPUTS: {"1x": ("p1x",
            "none"), "2x": ("p2x", "gated"), "h2x": ("ph2x", "gated")}.
        **sel: Further key columns of the unit values (e.g. gtset, floor).

    Returns:
        DataFrame.
    """
    h_m = camera_h_m(campaign) if h_m is None else h_m
    rows = []
    for name, arm, inp in ROUTES + tuple(extra_routes):

        def mean_ln(q, bound="raw", matcher="iou30"):
            vals = [
                table.get(
                    u,
                    arm,
                    inp,
                    bound,
                    "fp",
                    matcher,
                    q,
                    campaign=campaign,
                    inputs=inputs,
                    **sel,
                )
                for u in units
            ]
            return one_sample_t(
                [
                    x.value
                    for x in vals
                    if x is not None and x.bound_type != "indeterminate"
                ]
            )

        tz, tz90, tl, tl90 = (
            mean_ln("M"),
            mean_ln("lnZ90"),
            mean_ln("L"),
            mean_ln("lnT90"),
        )
        z_route = {
            u: _z50_m(
                table.get(
                    u,
                    arm,
                    inp,
                    "raw",
                    "fp",
                    "iou30",
                    "M",
                    campaign=campaign,
                    inputs=inputs,
                    **sel,
                ),
                h_m,
            )
            for u in units
        }
        z_f = {
            u: _z50_m(
                table.get(
                    u,
                    "F",
                    "1x",
                    "raw",
                    "fp",
                    "iou30",
                    "M",
                    campaign=campaign,
                    inputs=inputs,
                    **sel,
                ),
                h_m,
            )
            for u in units
        }
        dz = [(u, *contrast(z_route[u], z_f[u])) for u in units]
        tdz = one_sample_t([x for _, x, _ in _valid(dz)])
        zs = bound_sentence([(u, *z_route[u]) for u in units], f"Z50 {name}")
        ds = bound_sentence(dz, f"Z50({arm}@{inp}) - Z50(F@1x)")
        ex = lambda t, s=1.0: s * math.exp(t) if np.isfinite(t) else np.nan
        ok = per_plant_ok(
            *[
                _reading_mean(
                    table, units, arm, inp, b, m, campaign, inputs, **sel
                )
                for b, m in (
                    ("raw", "iou30"),
                    ("corrected", "iou30"),
                    ("raw", "gap"),
                )
            ]
        )
        rp = (rows_per_pass or {}).get(arm, {})
        cp = (compute or {}).get(inp, (np.nan, np.nan))
        rows.append(
            dict(
                route=name,
                arm=arm,
                input=inp,
                Z50_m=ex(tz.mean, h_m),
                Z50_lo=ex(tz.lo95, h_m),
                Z50_hi=ex(tz.hi95, h_m),
                Z90_m=ex(tz90.mean, h_m),
                theta50=ex(tl.mean),
                theta90=ex(tl90.mean),
                dZ50_vs_F_m=tdz.mean,
                dZ50_lo=tdz.lo95,
                dZ50_hi=tdz.hi95,
                rows_per_pass=rp.get("median"),
                rows_per_pass_tertiles=json.dumps(rp.get("tertiles")),
                compute_ms=cp[0],
                gflops=cp[1],
                per_plant_ok=ok,
                Z50_sentence=zs["sentence"],
                dZ50_sentence=ds["sentence"],
            )
        )
    return pd.DataFrame(rows, columns=list(ROUTE_COLUMNS))


def _json_default(o):
    """JSON encoding of numpy and other values."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (set, tuple, np.ndarray)):
        return list(o)
    if isinstance(o, Decision):
        return dict(
            test=o.test,
            category=o.category,
            rejected=o.rejected,
            details=o.details,
        )
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _gzip_bytes(data, name):
    """Gzip with a fixed name and time, so equal tables give equal bytes."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=buf, mtime=0) as g:
        g.write(data)
    return buf.getvalue()
