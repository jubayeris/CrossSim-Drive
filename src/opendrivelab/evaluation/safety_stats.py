"""Safety metric helpers and zero-dependency paired statistical analysis."""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

# Exact two-sided 95% Student's t critical values (alpha = 0.05) for df = 1..30.
_T_CRIT_95: dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    11: 2.2010,
    12: 2.1788,
    13: 2.1604,
    14: 2.1448,
    15: 2.1314,
    16: 2.1199,
    17: 2.1098,
    18: 2.1009,
    19: 2.0930,
    20: 2.0860,
    21: 2.0796,
    22: 2.0739,
    23: 2.0687,
    24: 2.0639,
    25: 2.0595,
    26: 2.0555,
    27: 2.0518,
    28: 2.0484,
    29: 2.0452,
    30: 2.0423,
}


def compute_ttc(relative_distance_m: float | None, closing_speed_m_s: float | None) -> float | None:
    """Compute Time-To-Collision (seconds) only when distance and closing speed are valid.

    Returns None if either input is missing/non-finite, distance is negative, or
    the vehicle is not closing (closing_speed_m_s <= 0).
    """
    if relative_distance_m is None or closing_speed_m_s is None:
        return None
    if not (math.isfinite(relative_distance_m) and math.isfinite(closing_speed_m_s)):
        return None
    if relative_distance_m < 0.0 or closing_speed_m_s <= 0.0:
        return None
    return float(relative_distance_m / closing_speed_m_s)


def compute_collision_rate_per_km(
    collision_count: int | None,
    distance_traveled_m: float | None,
) -> float | None:
    """Compute collisions per kilometer traveled, or None if inputs are unavailable/zero."""
    if collision_count is None or distance_traveled_m is None:
        return None
    if not math.isfinite(distance_traveled_m) or distance_traveled_m <= 0.0:
        return None
    return float((collision_count / distance_traveled_m) * 1000.0)


def compute_action_smoothness(actions: list[NDArray[np.float32]]) -> float | None:
    """Mean L2 norm between consecutive action vectors (lower = smoother).

    Returns None if fewer than 2 actions were recorded.
    """
    if len(actions) < 2:
        return None
    deltas = [
        float(
            np.linalg.norm(
                np.asarray(actions[i], dtype=np.float64)
                - np.asarray(actions[i - 1], dtype=np.float64)
            )
        )
        for i in range(1, len(actions))
    ]
    return float(statistics.fmean(deltas))


def student_t_critical_95(df: int) -> float:
    """Return two-sided 95% Student's t critical value for the given degrees of freedom."""
    if df < 1:
        raise ValueError("Degrees of freedom must be >= 1")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher approximation for df > 30 (accurate to < 1e-4).
    z = 1.959963984540054
    t1 = (z**3 + z) / (4.0 * df)
    t2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df**2)
    return float(z + t1 + t2)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return float(bt * _betacf(a, b, x) / a)
    return float(1.0 - bt * _betacf(b, a, 1.0 - x) / b)


def two_sided_t_pvalue(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for a Student's t-statistic with `df` degrees of freedom."""
    if df < 1:
        raise ValueError("Degrees of freedom must be >= 1")
    if not math.isfinite(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    return float(max(0.0, min(1.0, _regularized_incomplete_beta(x, 0.5 * df, 0.5))))


class SummaryCI(BaseModel):
    """Summary statistics with 95% Student's t confidence interval."""

    available: bool
    count: int
    mean: float | None = None
    std: float | None = None
    ci95_low: float | None = None
    ci95_high: float | None = None
    min: float | None = None
    max: float | None = None


class PairedComparisonResult(BaseModel):
    """Result of a paired statistical comparison (B - A) on identical episode seeds."""

    metric: str
    agent_a: str
    agent_b: str
    n_pairs: int
    mean_a: float | None = None
    mean_b: float | None = None
    mean_diff_b_minus_a: float | None = None
    std_diff: float | None = None
    ci95_diff_low: float | None = None
    ci95_diff_high: float | None = None
    t_statistic: float | None = None
    p_value_two_sided: float | None = None
    cohens_dz: float | None = None
    significant_alpha_0_05: bool | None = None
    test_name: str = "paired_student_t"
    note: str = ""
    assumptions: str = (
        "Paired observations matched by identical episode seed; assumes independent "
        "seed pairs and approximately normal paired differences."
    )


def summarize_with_ci(values: list[float]) -> SummaryCI:
    """Compute mean, sample std, 95% CI, min, and max for observed values."""
    clean = [float(v) for v in values if math.isfinite(v)]
    if not clean:
        return SummaryCI(available=False, count=0)
    n = len(clean)
    mean_val = float(statistics.fmean(clean))
    if n == 1:
        return SummaryCI(
            available=True,
            count=1,
            mean=mean_val,
            std=0.0,
            ci95_low=None,
            ci95_high=None,
            min=mean_val,
            max=mean_val,
        )
    std_val = float(statistics.stdev(clean))
    t_crit = student_t_critical_95(n - 1)
    half_width = t_crit * std_val / math.sqrt(n)
    return SummaryCI(
        available=True,
        count=n,
        mean=mean_val,
        std=std_val,
        ci95_low=mean_val - half_width,
        ci95_high=mean_val + half_width,
        min=float(min(clean)),
        max=float(max(clean)),
    )


def paired_comparison(
    metric: str,
    agent_a: str,
    values_a: list[float | None],
    agent_b: str,
    values_b: list[float | None],
) -> PairedComparisonResult:
    """Perform a paired two-sided Student's t-test (B - A) on seed-matched observations."""
    if len(values_a) != len(values_b):
        raise ValueError("Paired value lists must have identical length")

    pairs: list[tuple[float, float]] = [
        (float(a), float(b))
        for a, b in zip(values_a, values_b, strict=True)
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)
    ]
    n = len(pairs)
    if n < 2:
        return PairedComparisonResult(
            metric=metric,
            agent_a=agent_a,
            agent_b=agent_b,
            n_pairs=n,
            note="Insufficient paired observations (n < 2) for paired t-test.",
        )

    vals_a = [p[0] for p in pairs]
    vals_b = [p[1] for p in pairs]
    diffs = [b - a for a, b in pairs]
    mean_a = float(statistics.fmean(vals_a))
    mean_b = float(statistics.fmean(vals_b))
    mean_diff = float(statistics.fmean(diffs))
    std_diff = float(statistics.stdev(diffs))

    if std_diff == 0.0:
        return PairedComparisonResult(
            metric=metric,
            agent_a=agent_a,
            agent_b=agent_b,
            n_pairs=n,
            mean_a=mean_a,
            mean_b=mean_b,
            mean_diff_b_minus_a=mean_diff,
            std_diff=0.0,
            ci95_diff_low=mean_diff,
            ci95_diff_high=mean_diff,
            t_statistic=None,
            p_value_two_sided=1.0 if mean_diff == 0.0 else 0.0,
            cohens_dz=None,
            significant_alpha_0_05=(mean_diff != 0.0),
            note="Zero variance in paired differences (all diffs identical).",
        )

    se = std_diff / math.sqrt(n)
    t_stat = mean_diff / se
    p_val = two_sided_t_pvalue(t_stat, n - 1)
    t_crit = student_t_critical_95(n - 1)
    half_width = t_crit * se
    cohens_dz = mean_diff / std_diff

    return PairedComparisonResult(
        metric=metric,
        agent_a=agent_a,
        agent_b=agent_b,
        n_pairs=n,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff_b_minus_a=mean_diff,
        std_diff=std_diff,
        ci95_diff_low=mean_diff - half_width,
        ci95_diff_high=mean_diff + half_width,
        t_statistic=float(t_stat),
        p_value_two_sided=float(p_val),
        cohens_dz=float(cohens_dz),
        significant_alpha_0_05=bool(p_val < 0.05),
    )


def safe_dict_row(data: dict[str, Any]) -> dict[str, str]:
    """Convert None values to empty strings for CSV export without fabricating zeros."""
    return {k: ("" if v is None else str(v)) for k, v in data.items()}


def wilson_ci_95(successes: int, n: int) -> tuple[float | None, float | None]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0 or successes < 0 or successes > n:
        return (None, None)
    z = 1.959963984540054
    z2 = z * z
    p_hat = successes / n
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


class McNemarResult(BaseModel):
    """Exact two-sided McNemar test for paired binary outcomes (A vs B)."""

    metric: str
    agent_a: str
    agent_b: str
    n_pairs: int
    count_a1_b1: int
    count_a1_b0: int  # c
    count_a0_b1: int  # b
    count_a0_b0: int
    prop_a: float | None = None
    prop_b: float | None = None
    ci95_a_low: float | None = None
    ci95_a_high: float | None = None
    ci95_b_low: float | None = None
    ci95_b_high: float | None = None
    p_value_exact_two_sided: float | None = None
    significant_alpha_0_05: bool | None = None
    test_name: str = "mcnemar_exact_binomial"
    note: str = ""


def _exact_binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided p-value under Binomial(n, 0.5)."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(0, m + 1))
    return float(min(1.0, 2.0 * tail))


def mcnemar_exact_test(
    metric: str,
    agent_a: str,
    outcomes_a: list[bool | None],
    agent_b: str,
    outcomes_b: list[bool | None],
) -> McNemarResult:
    """Run exact two-sided McNemar test on seed-paired binary outcomes."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired binary lists must have identical length")

    a1b1 = a1b0 = a0b1 = a0b0 = 0
    for a, b in zip(outcomes_a, outcomes_b, strict=True):
        if a is None or b is None:
            continue
        if a and b:
            a1b1 += 1
        elif a and not b:
            a1b0 += 1
        elif not a and b:
            a0b1 += 1
        else:
            a0b0 += 1

    n = a1b1 + a1b0 + a0b1 + a0b0
    if n == 0:
        return McNemarResult(
            metric=metric,
            agent_a=agent_a,
            agent_b=agent_b,
            n_pairs=0,
            count_a1_b1=0,
            count_a1_b0=0,
            count_a0_b1=0,
            count_a0_b0=0,
            note="No valid paired binary observations.",
        )

    succ_a = a1b1 + a1b0
    succ_b = a1b1 + a0b1
    ci_a_lo, ci_a_hi = wilson_ci_95(succ_a, n)
    ci_b_lo, ci_b_hi = wilson_ci_95(succ_b, n)
    discordant = a0b1 + a1b0
    p_val = 1.0 if discordant == 0 else _exact_binomial_two_sided_p(a0b1, discordant)
    note = "No discordant pairs; exact p=1.0." if discordant == 0 else ""

    return McNemarResult(
        metric=metric,
        agent_a=agent_a,
        agent_b=agent_b,
        n_pairs=n,
        count_a1_b1=a1b1,
        count_a1_b0=a1b0,
        count_a0_b1=a0b1,
        count_a0_b0=a0b0,
        prop_a=succ_a / n,
        prop_b=succ_b / n,
        ci95_a_low=ci_a_lo,
        ci95_a_high=ci_a_hi,
        ci95_b_low=ci_b_lo,
        ci95_b_high=ci_b_hi,
        p_value_exact_two_sided=p_val,
        significant_alpha_0_05=bool(p_val < 0.05),
        note=note,
    )


def holm_bonferroni_adjust(p_values: list[float | None]) -> list[float | None]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment preserving None positions."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    m = len(indexed)
    result: list[float | None] = [None] * len(p_values)
    if m == 0:
        return result

    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adjusted = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adjusted)
        result[orig_idx] = running_max
    return result

