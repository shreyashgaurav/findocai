# Allowed error per unit
# Ech unit gets its own tolerence
# REL means Relative
# ABS means Absolute
# tol means Tolerence
# dollars and share count: within 0.5% of the gold
REL_TOL_AMOUNTS = 0.005
# Percent - withing +- 0.05 points
ABS_TOL_PERCENT = 0.05
# multi step percent error, higher because error aggregates
ABS_TOL_PERCENT_MULTI_STEP = 0.2
# per-share
ABS_TOL_PER_SHARE = 0.005
# Floats are inexact
EPSILON = 1e-9
KNOWN_UNITS = ("usd_millions", "shares_millions", "percent", "per_share")


def value_matches(gold_value, gold_unit, value, unit, category):
    # a typo in the gold file is an eval bug, fail before any answer is compared.
    if gold_unit not in KNOWN_UNITS:
        raise ValueError(f"Unknown gold unit: {gold_unit!r}")

    if value is None or unit != gold_unit:
        return False
    error = abs(value - gold_value)

    if gold_unit in ("usd_millions", "shares_millions"):
        # relative: 0.5% of 1000 Million is 5 Million. So, 1005 M or 995 M passes
        return error <= REL_TOL_AMOUNTS * abs(gold_value) + EPSILON
    if gold_unit == "percent":
        tol = (
            ABS_TOL_PERCENT_MULTI_STEP if category == "multi_step" else ABS_TOL_PERCENT
        )
        return error <= tol + EPSILON
    if gold_unit == "per_share":
        return error <= ABS_TOL_PER_SHARE + EPSILON

    # raise ValueError(f"Unknown gold unit: {gold_unit!r}")
