"""Sample size for a non-inferiority comparison of paired item F1 (one-sided 0.05, power 0.8)."""
from __future__ import annotations

import argparse
import csv
import math
import statistics

Z_ONE_SIDED = statistics.NormalDist().inv_cdf(1 - 0.05)
Z_POWER = statistics.NormalDist().inv_cdf(0.80)
Z_SUM = Z_ONE_SIDED + Z_POWER


def n_required(sigma, margin_points):
    delta = margin_points / 100.0
    return int(math.ceil((Z_SUM * sigma / delta) ** 2))


def mde_points(n, sigma):
    return 100.0 * Z_SUM * sigma / math.sqrt(n)


def sample_sd(xs):
    if len(xs) < 2:
        raise ValueError("need at least 2 values")
    return statistics.stdev(xs)


def sd_upper_bound(s, n, q=0.975):
    df = n - 1
    z_lower = statistics.NormalDist().inv_cdf(1 - q)
    c = 1 - 2 / (9 * df) + z_lower * math.sqrt(2 / (9 * df))
    chi2_low = df * c ** 3
    return s * math.sqrt(df / chi2_low)


def read_column(path, column, scale):
    vals = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = row.get(column, "")
            if v in ("", "NA", None):
                continue
            vals.append(float(v) * scale)
    return vals


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", help="quality CSV with paired differences")
    p.add_argument("--column", default="paired_score_delta")
    p.add_argument("--scale", type=float, default=1.0, help="multiply column values (use 0.01 if the column is in points)")
    p.add_argument("--sigma", type=float, help="sigma directly (score scale), e.g. 0.168")
    p.add_argument("--margin", type=float, required=True, help="non-inferiority margin in points")
    p.add_argument("--sigma-policy", choices=["upper", "sample"], default="upper")
    a = p.parse_args(argv)

    if a.csv:
        xs = read_column(a.csv, a.column, a.scale)
        s = sample_sd(xs)
        up = sd_upper_bound(s, len(xs))
        print(f"paired differences: n={len(xs)} mean={statistics.mean(xs):.4f} sample_sd={s:.4f} sd_upper95={up:.4f}")
        sigma = up if a.sigma_policy == "upper" else s
    elif a.sigma is not None:
        sigma = a.sigma
    else:
        p.error("give --csv or --sigma")

    n = n_required(sigma, a.margin)
    print(f"sigma used ({a.sigma_policy}): {sigma:.4f}; margin {a.margin} points")
    print(f"new cases required (one-sided 0.05, power 0.80): {n}")
    for m in (2, 3, 4):
        print(f"  reference: sigma {sigma:.4f}, margin {m} points -> {n_required(sigma, m)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
