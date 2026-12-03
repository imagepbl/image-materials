"""Survival tables for transport infrastructure.

The survival table ``sf[t, c]`` is the share of the inflow of cohort ``c`` still in
service at the end of year ``t`` (positions in the year axis). It is either

* cohort-based: every cohort keeps the lifetime parameters of its construction year
  (``DynamicStockModel.compute_sf`` of the ODYM dynamic_stock_model), or
* period-based: from calendar year ``t0`` on, the conditional survival of every cohort
  in service follows the parameters of the calendar year, used
  when a slowing scenario also extends the life of existing infrastructure.

"""
import numpy as np
import scipy.stats as sps


def _sf_values(dist, age, p1, p2):
    age = np.asarray(age, dtype=float)
    if dist == 'weibull':        # p1 = shape, p2 = scale
        v = sps.weibull_min.sf(age, c=p1, loc=0, scale=p2)
    elif dist == 'foldnorm':     # p1 = mean, p2 = standard deviation
        v = sps.foldnorm.sf(age, p1 / p2, 0, scale=p2)
    else:
        raise ValueError(f"unknown lifetime distribution {dist!r}")
    return v


def cohort_survival(dist, p1, p2):
    """Cohort-based survival table (ODYM compute_sf); p1/p2 are per-cohort arrays."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n = len(p1)
    sf = np.zeros((n, n))
    for c in range(n):
        if p1[c] != 0:           # lifetime 0 -> survival 0
            sf[c:, c] = _sf_values(dist, np.arange(0, n - c), p1[c], p2[c])
    return sf


def period_survival(dist, p1, p2, years, t0):
    """Survival table with a lifetime change for all cohorts in service from t0."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    def S(a, i):
        a = np.asarray(a, dtype=float)
        return np.where(a < 0, 1.0, _sf_values(dist, a, p1[i], p2[i]))

    n = len(years)
    sf = np.zeros((n, n))
    for c in range(n):
        sf[c:, c] = S(np.arange(0, n - c), c)
    yrs = np.asarray([int(y) for y in years])
    k0 = int(np.searchsorted(yrs, t0))
    for t in range(max(k0, 1), n):
        ages = t - np.arange(0, t)
        s_now, s_prev = S(ages, t), S(ages - 1, t)
        ratio = np.divide(s_now, s_prev, out=np.zeros_like(s_now), where=s_prev > 0)
        sf[t, :t] = sf[t - 1, :t] * ratio
        sf[t, t] = S(0, t)
    return sf


def varies_after(values, years, t0):
    """True if the lifetime parameters change at or after t0."""
    v = np.asarray(values, dtype=float)
    yrs = np.asarray([int(y) for y in years])
    k = int(np.searchsorted(yrs, t0))
    return bool(k < len(v) and np.ptp(v[max(k - 1, 0):]) > 1e-12)


def survival_table(dist, p1, p2, years, existing_stock_extension=False, t0=2025):
    """Survival table of one element."""
    if existing_stock_extension and (varies_after(p1, years, t0) or varies_after(p2, years, t0)):
        return period_survival(dist, p1, p2, years, t0)
    return cohort_survival(dist, p1, p2)
