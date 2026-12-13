"""
Analysis primitives: plain maths on pandas Series, no plant knowledge and no plotting.

These are the small building blocks the chat tools in tools.py are made of, and
the same functions a later JSON planner can chain one by one:

    parse_expression("compactor 1 amps - compactor 2 amps")  -> Expression
    Expression.evaluate({name: series})                       -> Series
    smooth(series, "1min")                                    rolling average
    resample(series, "1h")                                    time averages
    correlation(x, y)  /  lag_scan(x, y, max_lag)             Pearson r and best lag
    regression(X, y)                                          multiple linear regression (OLS)
    fit_curves(x, y)                                          linear, log, exp, power ... ranked by error

Every number the chatbot reports comes from here, never from the language model.
Only numpy and pandas are used, so nothing new has to be installed.
"""

import ast
import math
import re

import numpy as np
import pandas as pd


class AnalysisError(ValueError):
    """Bad input the caller can fix (an unreadable formula, too little data, ...)."""


# ---------------------------------------------------------------------------
# Formulas between signals:  "compactor 1 amps - compactor 2 amps",
# "(product tph / elevator amps) * 100", "abs(c1 temp - c2 temp)"
# ---------------------------------------------------------------------------

FUNCTIONS = {"abs": np.abs, "sqrt": np.sqrt, "log": np.log, "ln": np.log, "log10": np.log10, "exp": np.exp}
_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


class Expression:
    """A parsed formula. `names` are the signal names in it, in order of first use."""

    def __init__(self, text, tree, names):
        self.text = text
        self.tree = tree
        self.names = names

    @property
    def is_single(self):
        """True when the formula is just one signal name."""
        return isinstance(self.tree.body, ast.Name) and len(self.names) == 1

    def operators(self):
        return {type(n.op) for n in ast.walk(self.tree) if isinstance(n, (ast.BinOp, ast.UnaryOp))}

    def evaluate(self, values):
        """values: {signal name: Series or number}. Returns a Series (or a number)."""
        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                return values[self.names[int(node.id[1:])]]
            if isinstance(node, ast.UnaryOp):
                v = ev(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            if isinstance(node, ast.BinOp):
                a, b = ev(node.left), ev(node.right)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    out = _OPS[type(node.op)](a, b)
                return out.replace([np.inf, -np.inf], np.nan) if isinstance(out, pd.Series) else out
            if isinstance(node, ast.Call):
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    out = FUNCTIONS[node.func.id](ev(node.args[0]))
                return out.replace([np.inf, -np.inf], np.nan) if isinstance(out, pd.Series) else out
            raise AnalysisError("unsupported formula")
        return ev(self.tree)


def _tokens(text):
    """Split a formula into operators, brackets, function names and operand text.

    A '-' is only a minus sign when it has a space before it or starts a bracket,
    so names like 'CV-101 amps' stay whole.
    """
    out, buf, i = [], "", 0
    while i < len(text):
        ch = text[i]
        prev = text[i - 1] if i else " "
        is_op = ch in "+*/^()," or (ch == "-" and (prev.isspace() or not buf.strip()))
        if ch == "*" and text[i:i + 2] == "**":
            is_op = True
        if is_op:
            if buf.strip():
                out.append(("name", buf.strip()))
            buf = ""
            if ch == "*" and text[i:i + 2] == "**":
                out.append(("op", "**"))
                i += 2
                continue
            out.append(("op", "**" if ch == "^" else ch))
        else:
            buf += ch
        i += 1
    if buf.strip():
        out.append(("name", buf.strip()))
    # "abs" followed by "(" is a function, not a signal name
    for k, (kind, val) in enumerate(out):
        if kind == "name" and val.lower() in FUNCTIONS and k + 1 < len(out) and out[k + 1] == ("op", "("):
            out[k] = ("func", val.lower())
    return out


def parse_expression(text):
    """Parse a formula of signal names, numbers, + - * / ^, brackets and abs/sqrt/log/exp."""
    if not isinstance(text, str) or not text.strip():
        raise AnalysisError("empty formula")
    names, code = [], []
    for kind, val in _tokens(text):
        if kind == "op":
            code.append(val)
        elif kind == "func":
            code.append(val)
        elif _NUMBER.fullmatch(val):
            code.append(val)
        else:
            if val not in names:
                names.append(val)
            code.append(f"v{names.index(val)}")
    try:
        tree = ast.parse(" ".join(code), mode="eval")
    except SyntaxError:
        raise AnalysisError(f"Could not read the formula {text!r}. Write it like "
                            "'compactor 1 amps - compactor 2 amps' with spaces around + - * /.")
    for node in ast.walk(tree):
        ok = isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
                               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd))
        if isinstance(node, ast.Call):
            ok = isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and len(node.args) == 1 \
                and not node.keywords
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            ok = False
        if not ok:
            raise AnalysisError(f"Formula {text!r} uses something other than signals, numbers, "
                                "+ - * / ^, brackets and abs/sqrt/log/exp.")
    if not names:
        raise AnalysisError(f"Formula {text!r} has no signal in it.")
    return Expression(text.strip(), tree, names)


def formula_unit(expr, units):
    """Unit of a formula's result when it is obvious, else ''.

    units: {signal name: unit}. Sums and differences of one unit keep it,
    a ratio of two signals with the same unit is a 'ratio'.
    """
    used = {units.get(n, "") for n in expr.names}
    ops = expr.operators()
    if expr.is_single:
        return units.get(expr.names[0], "")
    if len(used) == 1 and ops <= {ast.Add, ast.Sub, ast.USub, ast.UAdd} and \
            not any(isinstance(n, ast.Call) for n in ast.walk(expr.tree)):
        return used.pop()
    if len(used) == 1 and ops == {ast.Div} and len(expr.names) == 2:
        return "ratio"
    return ""


# ---------------------------------------------------------------------------
# Smoothing and resampling
# ---------------------------------------------------------------------------

def parse_window(text, what="window"):
    try:
        td = pd.Timedelta(str(text).strip().replace(" ", ""))
    except Exception:
        raise AnalysisError(f"Bad {what} {text!r}. Use e.g. '1min', '15min', '1h', '1d'.")
    if td <= pd.Timedelta(0):
        raise AnalysisError(f"The {what} must be longer than zero.")
    return td


def smooth(series, window):
    """Trailing rolling average over a time window (like an Excel moving average)."""
    return series.rolling(parse_window(window), min_periods=1).mean()


def resample(series, interval, how="mean"):
    """One value per interval (mean, min, max, first, last)."""
    return getattr(series.resample(parse_window(interval, "interval"), label="left"), how)()


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def _clean_pair(x, y):
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    return df["x"], df["y"]


def correlation(x, y):
    """Pearson r, R² and the straight line y = a + b·x for two aligned Series."""
    x, y = _clean_pair(x, y)
    n = len(x)
    if n < 10:
        raise AnalysisError(f"Only {n} points where both signals have good data; need at least 10.")
    if x.std() == 0 or y.std() == 0:
        raise AnalysisError("One of the signals is constant in this period, so there is no correlation to compute.")
    r = float(np.corrcoef(x, y)[0, 1])
    b, a = np.polyfit(x.to_numpy(), y.to_numpy(), 1)
    rank_r = float(np.corrcoef(x.rank(), y.rank())[0, 1])
    return {"pearson_r": r, "r_squared": r * r, "spearman_r": rank_r, "slope": float(b),
            "intercept": float(a), "points": n}


def strength(r):
    a = abs(r)
    word = ("very strong" if a >= 0.9 else "strong" if a >= 0.7 else "moderate" if a >= 0.5
            else "weak" if a >= 0.3 else "very weak or none")
    if a >= 0.3:
        word += " positive" if r > 0 else " negative"
    return word


def lag_scan(x, y, step, max_lag):
    """r for x shifted later by 0..max_lag (and earlier by the same), on a regular grid.

    A positive best lag means changes in x show up in y that much later.
    Returns (best_lag Timedelta, best_r, table of (lag, r)).
    """
    step, max_lag = pd.Timedelta(step), pd.Timedelta(max_lag)
    k_max = int(max_lag / step)
    if k_max < 1:
        raise AnalysisError(f"max lag {max_lag} is shorter than the data step {step}.")
    k_step = max(1, k_max // 60)        # at most ~120 lags tried

    def scan(ks):
        out = []
        for k in ks:
            xs, ys = _clean_pair(x.shift(k), y)
            if len(xs) >= 10 and xs.std() > 0 and ys.std() > 0:
                out.append((k * step, float(np.corrcoef(xs, ys)[0, 1])))
        return out
    rows = scan(range(-k_max, k_max + 1, k_step))
    if not rows:
        raise AnalysisError("Not enough overlapping data to test lags.")
    best = max(rows, key=lambda t: abs(t[1]))
    if k_step > 1:                      # the scan skipped lags: look at every one next to the best
        mid = int(best[0] / step)
        near = range(max(-k_max, mid - k_step + 1), min(k_max, mid + k_step - 1) + 1)
        rows = sorted(rows + scan([k for k in near if k != mid]), key=lambda t: t[0])
        best = max(rows, key=lambda t: abs(t[1]))
    return best[0], best[1], rows


# ---------------------------------------------------------------------------
# Multiple linear regression (ordinary least squares)
# ---------------------------------------------------------------------------

def _p_value(t):
    """Two-sided p-value from the normal distribution (fine for the large n of plant data)."""
    return math.erfc(abs(t) / math.sqrt(2))


def regression(X, y):
    """y = b0 + b1·x1 + ... + bn·xn.  X: DataFrame of inputs, y: Series. Rows with gaps are dropped.

    Returns coefficients with standard errors, standardized coefficients (which input
    matters most), R², adjusted R², RMSE, MAE and pairs of inputs that move together.
    """
    df = pd.concat([X, y.rename("__y__")], axis=1).dropna()
    n, k = len(df), X.shape[1]
    if n < k + 10:
        raise AnalysisError(f"Only {n} rows with good data for {k} inputs; need at least {k + 10}.")
    const = [c for c in X.columns if df[c].std() == 0]
    if const:
        raise AnalysisError(f"These inputs are constant in this period: {const}.")
    A = np.column_stack([np.ones(n), df[X.columns].to_numpy()])
    yv = df["__y__"].to_numpy()
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    pred = A @ beta
    resid = yv - pred
    sse = float(resid @ resid)
    sst = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    dof = max(n - k - 1, 1)
    sigma2 = sse / dof
    try:
        cov = sigma2 * np.linalg.inv(A.T @ A)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
    coefs = []
    for i, name in enumerate(["intercept", *X.columns]):
        t = beta[i] / se[i] if se[i] > 0 else float("nan")
        row = {"input": name, "coefficient": float(beta[i]), "std_error": float(se[i]),
               "t": float(t), "p_value": _p_value(t) if not math.isnan(t) else None}
        if i:
            row["standardized"] = float(beta[i] * df[name].std() / df["__y__"].std())
        coefs.append(row)
    corr = df[X.columns].corr()
    collinear = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(X.columns)
                 for b in X.columns[i + 1:] if abs(corr.loc[a, b]) >= 0.8]
    return {
        "coefficients": coefs, "r_squared": r2,
        "adjusted_r_squared": 1 - (1 - r2) * (n - 1) / dof if not math.isnan(r2) else float("nan"),
        "rmse": math.sqrt(sse / n), "mae": float(np.abs(resid).mean()), "points": n,
        "collinear_inputs": collinear,
        "fitted": pd.Series(pred, index=df.index), "actual": df["__y__"],
    }


# ---------------------------------------------------------------------------
# Curve fits: which shape of y = f(x) fits best
# ---------------------------------------------------------------------------

def _lm(f, p0, x, y, iters=60):
    """Small Levenberg-Marquardt least squares, numpy only. Returns the refined parameters."""
    p = np.asarray(p0, float)
    lam = 1e-3

    def sse(q):
        with np.errstate(all="ignore"):
            r = y - f(x, q)
        return float(r @ r) if np.all(np.isfinite(r)) else np.inf

    cur = sse(p)
    for _ in range(iters):
        with np.errstate(all="ignore"):
            r = y - f(x, p)
            J = np.empty((len(x), len(p)))
            for j in range(len(p)):
                h = 1e-6 * max(abs(p[j]), 1e-6)
                q = p.copy()
                q[j] += h
                J[:, j] = (f(x, q) - f(x, p)) / h
        if not np.all(np.isfinite(J)):
            break
        JtJ, Jtr = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            try:
                step = np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ) + 1e-12), Jtr)
            except np.linalg.LinAlgError:
                break
            new = sse(p + step)
            if new < cur:
                p, cur, lam, improved = p + step, new, lam / 3, True
                break
            lam *= 4
        if not improved or abs(cur) < 1e-30:
            break
    return p


def _g(v):
    return f"{v:.4g}"


def _pm(v):
    """' + 2.5' or ' - 2.5' for writing the next term of an equation."""
    return f" {'-' if v < 0 else '+'} {_g(abs(v))}"


def _poly_eq(c):
    terms = [_g(c[0])]
    for i, v in enumerate(c[1:], 1):
        terms.append(f"{'-' if v < 0 else '+'} {_g(abs(v))}·x" + (f"^{i}" if i > 1 else ""))
    return "y = " + " ".join(terms)


def _fit_poly(deg):
    def fit(x, y):
        c = np.polynomial.Polynomial.fit(x, y, deg).convert().coef
        c = np.pad(c, (0, deg + 1 - len(c)))
        return (lambda xx: np.polynomial.polynomial.polyval(xx, c)), _poly_eq(c), list(c)
    return fit


def _fit_log(x, y):
    if np.any(x <= 0):
        raise AnalysisError("needs x > 0")
    b, a = np.polyfit(np.log(x), y, 1)
    return (lambda xx: a + b * np.log(xx)), f"y = {_g(a)}{_pm(b)}·ln(x)", [a, b]


def _fit_exp(x, y):
    if np.any(y <= 0):
        raise AnalysisError("needs y > 0")
    b, ln_a = np.polyfit(x, np.log(y), 1)
    a, b = _lm(lambda xx, p: p[0] * np.exp(p[1] * xx), [math.exp(ln_a), b], x, y)
    return (lambda xx: a * np.exp(b * xx)), f"y = {_g(a)}·e^({_g(b)}·x)", [a, b]


def _fit_power(x, y):
    if np.any(x <= 0) or np.any(y <= 0):
        raise AnalysisError("needs x > 0 and y > 0")
    b, ln_a = np.polyfit(np.log(x), np.log(y), 1)
    a, b = _lm(lambda xx, p: p[0] * np.power(xx, p[1]), [math.exp(ln_a), b], x, y)
    return (lambda xx: a * np.power(xx, b)), f"y = {_g(a)}·x^{_g(b)}", [a, b]


def _fit_reciprocal(x, y):
    if np.any(x == 0):
        raise AnalysisError("needs x ≠ 0")
    b, a = np.polyfit(1 / x, y, 1)
    return (lambda xx: a + b / xx), f"y = {_g(a)}{_pm(b)}/x", [a, b]


# name -> (fit function, number of parameters, description)
CURVES = {
    "linear": (_fit_poly(1), 2, "straight line"),
    "quadratic": (_fit_poly(2), 3, "2nd order polynomial"),
    "cubic": (_fit_poly(3), 4, "3rd order polynomial"),
    "logarithmic": (_fit_log, 2, "y = a + b·ln(x)"),
    "exponential": (_fit_exp, 2, "y = a·e^(b·x)"),
    "power": (_fit_power, 2, "y = a·x^b"),
    "reciprocal": (_fit_reciprocal, 2, "y = a + b/x"),
}
CURVE_ALIASES = {"line": "linear", "lin": "linear", "log": "logarithmic", "ln": "logarithmic",
                 "exp": "exponential", "polynomial": "quadratic", "poly": "quadratic", "poly2": "quadratic",
                 "poly3": "cubic", "2nd order": "quadratic", "3rd order": "cubic", "inverse": "reciprocal",
                 "hyperbolic": "reciprocal"}


def curve_names(requested=None):
    if not requested:
        return list(CURVES)
    if isinstance(requested, str):
        requested = re.split(r"[,;]\s*|\s+and\s+", requested)
    out = []
    for r in requested:
        key = str(r).strip().lower()
        key = CURVE_ALIASES.get(key, key)
        if key not in CURVES:
            raise AnalysisError(f"Unknown curve {r!r}. Available: {list(CURVES)}")
        if key not in out:
            out.append(key)
    return out


def fit_curves(x, y, models=None, max_points=20000):
    """Fit each curve shape to y = f(x) and rank them by RMSE (lowest error first).

    Returns (ranked list of fits, list of skipped models with the reason).
    Each fit: model, equation, rmse, mae, r_squared, parameters, predict (function).
    Also names the simplest model whose error is within 2% of the best one.
    """
    x, y = _clean_pair(x, y)
    if len(x) < 20:
        raise AnalysisError(f"Only {len(x)} points where both signals have good data; need at least 20.")
    if x.std() == 0:
        raise AnalysisError("x is constant in this period, so no curve can be fitted.")
    if len(x) > max_points:     # even thinning keeps the shape, keeps the fits fast
        idx = np.linspace(0, len(x) - 1, max_points).astype(int)
        x, y = x.iloc[idx], y.iloc[idx]
    xv, yv = x.to_numpy(float), y.to_numpy(float)
    sst = float(((yv - yv.mean()) ** 2).sum())
    fits, skipped = [], []
    for name in curve_names(models):
        fn, n_par, desc = CURVES[name]
        try:
            predict, eq, params = fn(xv, yv)
            with np.errstate(all="ignore"):
                pred = predict(xv)
            if not np.all(np.isfinite(pred)):
                raise AnalysisError("fit did not converge")
        except (AnalysisError, np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            skipped.append({"model": name, "reason": str(exc)})
            continue
        resid = yv - pred
        sse = float(resid @ resid)
        fits.append({"model": name, "description": desc, "equation": eq, "parameters": n_par,
                     "rmse": math.sqrt(sse / len(yv)), "mae": float(np.abs(resid).mean()),
                     "r_squared": 1 - sse / sst if sst > 0 else float("nan"),
                     "coefficients": [float(p) for p in params], "predict": predict})
    if not fits:
        raise AnalysisError(f"No curve could be fitted: {skipped}")
    fits.sort(key=lambda f: f["rmse"])
    best = fits[0]["rmse"]
    order = list(CURVES)    # among near-equal fits prefer fewer parameters, then the more familiar shape
    simplest = min((f for f in fits if f["rmse"] <= best * 1.02),
                   key=lambda f: (f["parameters"], order.index(f["model"])))
    return fits, skipped, simplest["model"], (x, y)
