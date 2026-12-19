"""Synthetic MSME dataset generator.

Real firm-level MSME data is private, so this script builds a realistic
*synthetic* dataset. A hidden "business health" factor makes the indicators
correlate with each other (like real balance sheets do), a weighted risk score is
computed from the indicators plus random noise, and the score is cut into
Low / Medium / High risk classes. The data is then deliberately made messy
(missing values, duplicates, impossible values, outliers) so the cleaning step
has real work to do.

Replace data/msme_data.csv with real data (same columns) to train on it.

Usage:  python -m src.generate_data --n 6000
"""
import argparse

import numpy as np
import pandas as pd

from .config import (CATEGORICAL_SPECS, DATA_DIR, DATA_PATH, ID_COLUMN, RANDOM_STATE,
                     TARGET)

SECTORS = CATEGORICAL_SPECS["sector"]["options"]
REGIONS = CATEGORICAL_SPECS["region_type"]["options"]

SECTOR_EFFECT = {
    "Manufacturing": 0.10, "Retail & Trading": 0.15, "Services": 0.0, "Food Processing": 0.05,
    "Textiles & Apparel": 0.25, "Agri-based": 0.20, "IT & Digital": -0.15,
}
REGION_EFFECT = {"Urban": -0.10, "Semi-urban": 0.0, "Rural": 0.15}


def _z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def generate(n: int = 6000, seed: int = RANDOM_STATE, messy: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    h = rng.normal(size=n)  # hidden "business health" factor

    sector = rng.choice(SECTORS, n, p=[.22, .20, .18, .12, .10, .10, .08])
    region = rng.choice(REGIONS, n, p=[.45, .35, .20])

    years = np.clip(rng.gamma(2.2, 3.5, n), 0.3, 45).round(1)
    employees = np.clip(rng.lognormal(2.5, 0.9, n), 1, 400).round().astype(int)
    revenue = np.clip(rng.lognormal(4.7 + 0.15 * h, 0.9, n), 3, 5000).round(1)
    growth = np.clip(6 + 8 * h + rng.normal(0, 9, n), -50, 90).round(1)
    margin = np.clip(8 + 5 * h + rng.normal(0, 4.5, n), -35, 45).round(1)
    de = np.clip(np.exp(0.2 - 0.25 * h + rng.normal(0, 0.55, n)), 0.05, 9).round(2)
    cr = np.clip(1.5 + 0.35 * h + rng.normal(0, 0.45, n), 0.2, 4.8).round(2)
    icr = np.clip(3.0 + 1.3 * h + rng.normal(0, 1.6, n), -1.5, 14).round(2)
    cash = np.clip(3.0 + 1.5 * h + rng.normal(0, 1.5, n), 0, 16).round(1)
    p_overdue = 1 / (1 + np.exp(1.3 + 1.0 * h))
    overdue = np.where(
        rng.random(n) < p_overdue,
        rng.choice([15, 30, 45, 60, 90, 120, 180], n, p=[.25, .25, .15, .15, .10, .06, .04]),
        0,
    )
    recv = np.clip(55 - 8 * h + rng.normal(0, 22, n), 5, 220).round()
    inv_days = np.clip(55 + rng.normal(0, 28, n) - 5 * h, 0, 300).round()
    turnover = np.clip(16 - 3 * h + rng.normal(0, 9, n), 0, 80).round(1)
    capacity = np.clip(68 + 8 * h + rng.normal(0, 14, n), 10, 100).round(1)
    supplier = np.clip(rng.beta(2.2, 3.0, n) * 100, 5, 98).round(1)
    customer = np.clip(rng.beta(2.0, 3.2, n) * 100, 3, 98).round(1)
    digital = np.clip(np.round(5 + 1.2 * h + rng.normal(0, 1.8, n)), 1, 10)
    competition = np.clip(np.round(5.5 + rng.normal(0, 2, n), 1), 1, 10)
    demand = np.clip(np.round(5 + 0.8 * h + rng.normal(0, 1.9, n), 1), 1, 10)
    inflation = np.clip(6 + rng.normal(0, 4, n), -3, 28).round(1)

    score = (
        0.9 * _z(np.log(de))
        - 0.7 * _z(cr)
        - 0.8 * _z(margin)
        - 0.5 * _z(growth)
        - 0.6 * _z(icr)
        - 0.6 * _z(cash)
        + 0.7 * _z(np.log1p(overdue))
        + 0.4 * _z(recv)
        + 0.3 * _z(inv_days)
        + 0.35 * _z(turnover)
        - 0.3 * _z(capacity)
        + 0.35 * _z(supplier)
        + 0.35 * _z(customer)
        + 0.45 * _z(competition)
        - 0.5 * _z(demand)
        + 0.35 * _z(inflation)
        - 0.35 * _z(digital)
        - 0.25 * _z(np.log(years))
        + np.array([SECTOR_EFFECT[s] for s in sector])
        + np.array([REGION_EFFECT[r] for r in region])
    )
    score = score + rng.normal(0, 0.35 * score.std(), n)  # real life is never fully predictable
    q_low, q_high = np.quantile(score, [0.45, 0.78])
    risk = np.where(score < q_low, "Low", np.where(score < q_high, "Medium", "High"))

    df = pd.DataFrame({
        ID_COLUMN: [f"MSME-{i + 1:05d}" for i in range(n)],
        "sector": sector, "region_type": region,
        "annual_revenue_lakh": revenue, "revenue_growth_pct": growth,
        "net_profit_margin_pct": margin, "debt_to_equity": de, "current_ratio": cr,
        "interest_coverage_ratio": icr, "cash_reserve_months": cash, "loan_overdue_days": overdue,
        "receivable_days": recv, "years_in_business": years, "num_employees": employees,
        "employee_turnover_pct": turnover, "capacity_utilization_pct": capacity,
        "inventory_days": inv_days, "supplier_concentration_pct": supplier,
        "digital_adoption_score": digital, "customer_concentration_pct": customer,
        "competition_index": competition, "demand_trend_index": demand,
        "input_cost_inflation_pct": inflation, TARGET: risk,
    })
    return _make_messy(df, rng, seed) if messy else df


def _make_messy(df: pd.DataFrame, rng, seed: int) -> pd.DataFrame:
    """Inject the kinds of problems found in real survey / bank data."""
    df = df.copy()
    n = len(df)
    for col in ["receivable_days", "inventory_days", "interest_coverage_ratio",
                "employee_turnover_pct", "digital_adoption_score", "supplier_concentration_pct",
                "customer_concentration_pct", "input_cost_inflation_pct", "cash_reserve_months"]:
        df.loc[rng.random(n) < 0.035, col] = np.nan
    df.loc[rng.random(n) < 0.015, "region_type"] = np.nan

    out_idx = rng.choice(n, size=int(0.004 * n), replace=False)  # data-entry errors in revenue
    df.loc[out_idx, "annual_revenue_lakh"] = df.loc[out_idx, "annual_revenue_lakh"] * 15
    bad_idx = rng.choice(n, size=int(0.003 * n), replace=False)  # impossible turnover (>100 %)
    df.loc[bad_idx, "employee_turnover_pct"] = rng.uniform(120, 400, len(bad_idx))

    dups = df.sample(n=int(0.005 * n), random_state=seed)  # accidental duplicate rows
    return pd.concat([df, dups]).sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Generate the synthetic MSME dataset")
    parser.add_argument("--n", type=int, default=6000, help="number of MSMEs")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate(args.n, args.seed)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns -> {DATA_PATH}")
    print(df[TARGET].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
