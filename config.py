"""Central configuration: paths, feature definitions and demo presets.

Everything else (data generator, cleaning, training, recommendations, web app)
reads feature names, valid ranges and defaults from here, so there is a single
source of truth. To add a new feature, add it here and in the data generator.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

DATA_PATH = DATA_DIR / "msme_data.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
META_PATH = MODEL_DIR / "metadata.json"
COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"

RANDOM_STATE = 42
ID_COLUMN = "msme_id"
TARGET = "risk_level"
LABELS = ["Low", "Medium", "High"]  # order matters: ids 0, 1, 2
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
RISK_WEIGHTS = [0.0, 0.5, 1.0]  # turns class probabilities into a 0-100 risk index


def _f(name, label, group, lo, hi, default, step, dtype="float", widget="number", help=""):
    cast = int if dtype == "int" else float
    return {
        "name": name,
        "label": label,
        "group": group,
        "min": cast(lo),
        "max": cast(hi),
        "default": cast(default),
        "step": cast(step),
        "dtype": dtype,
        "widget": widget,  # "number" or "slider" (used by the web app)
        "help": help,
    }


# min / max double as the *valid range* used when cleaning data.
NUMERIC_SPECS = [
    # ---------------- Financial ----------------
    _f("annual_revenue_lakh", "Annual revenue (₹ lakh)", "Financial", 1, 10000, 120, 5,
       help="Yearly turnover in ₹ lakh (100 lakh = ₹1 crore)."),
    _f("revenue_growth_pct", "Revenue growth, year on year (%)", "Financial", -60, 100, 6, 1,
       help="Change in revenue compared with last year."),
    _f("net_profit_margin_pct", "Net profit margin (%)", "Financial", -40, 50, 8, 0.5,
       help="Net profit as a percentage of revenue."),
    _f("debt_to_equity", "Debt-to-equity ratio", "Financial", 0, 10, 1.2, 0.1,
       help="Total borrowings divided by owner's equity."),
    _f("current_ratio", "Current ratio", "Financial", 0.1, 5, 1.5, 0.05,
       help="Current assets divided by current liabilities."),
    _f("interest_coverage_ratio", "Interest coverage ratio", "Financial", -2, 15, 3.0, 0.1,
       help="Operating profit (EBIT) divided by interest expense."),
    _f("cash_reserve_months", "Cash reserve (months of expenses)", "Financial", 0, 18, 3, 0.5,
       help="How many months of operating expenses your cash balance can cover."),
    _f("loan_overdue_days", "Loan overdue (days)", "Financial", 0, 365, 0, 5,
       help="Longest current delay in loan repayments. 0 = fully up to date."),
    _f("receivable_days", "Receivable days", "Financial", 0, 250, 50, 5,
       help="Average days customers take to pay you."),
    # ---------------- Operational ----------------
    _f("years_in_business", "Years in business", "Operational", 0, 60, 6, 0.5),
    _f("num_employees", "Number of employees", "Operational", 1, 500, 15, 1, dtype="int"),
    _f("employee_turnover_pct", "Employee turnover (% per year)", "Operational", 0, 100, 15, 1,
       help="Share of staff who left during the year."),
    _f("capacity_utilization_pct", "Capacity utilisation (%)", "Operational", 0, 100, 70, 1,
       help="How much of your production / service capacity is actually used."),
    _f("inventory_days", "Inventory holding (days)", "Operational", 0, 365, 55, 5,
       help="Average number of days stock sits before being sold."),
    _f("supplier_concentration_pct", "Purchases from top supplier (%)", "Operational", 0, 100, 40, 1,
       help="Share of purchases coming from your single largest supplier."),
    _f("digital_adoption_score", "Digital adoption (1-10)", "Operational", 1, 10, 5, 1, widget="slider",
       help="1 = fully manual, 10 = accounting, billing, sales and payments all digital."),
    # ---------------- Market ----------------
    _f("customer_concentration_pct", "Sales to top customer (%)", "Market", 0, 100, 35, 1,
       help="Share of revenue coming from your single largest customer."),
    _f("competition_index", "Competition intensity (1-10)", "Market", 1, 10, 5, 0.5, widget="slider",
       help="1 = few competitors, 10 = very intense competition."),
    _f("demand_trend_index", "Market demand trend (1-10)", "Market", 1, 10, 5, 0.5, widget="slider",
       help="1 = demand shrinking fast, 10 = demand booming."),
    _f("input_cost_inflation_pct", "Input cost inflation (%)", "Market", -5, 30, 6, 0.5,
       help="Yearly rise in the price of your raw materials / key inputs."),
]

CATEGORICAL_SPECS = {
    "sector": {
        "label": "Business sector",
        "options": ["Manufacturing", "Retail & Trading", "Services", "Food Processing",
                    "Textiles & Apparel", "Agri-based", "IT & Digital"],
        "default": "Manufacturing",
        "group": "Operational",
    },
    "region_type": {
        "label": "Location type",
        "options": ["Urban", "Semi-urban", "Rural"],
        "default": "Urban",
        "group": "Market",
    },
}

SPEC = {s["name"]: s for s in NUMERIC_SPECS}
NUMERIC_COLS = [s["name"] for s in NUMERIC_SPECS]
CATEGORICAL_COLS = list(CATEGORICAL_SPECS)
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
GROUPS = ["Financial", "Operational", "Market"]
DISPLAY_NAMES = {
    **{s["name"]: s["label"] for s in NUMERIC_SPECS},
    **{k: v["label"] for k, v in CATEGORICAL_SPECS.items()},
}


def defaults() -> dict:
    """Default value for every feature (used to pre-fill the web form)."""
    d = {s["name"]: s["default"] for s in NUMERIC_SPECS}
    d.update({k: v["default"] for k, v in CATEGORICAL_SPECS.items()})
    return d


def cast_value(name, value):
    """Cast a value to the type the feature expects (int / float / str)."""
    if name in CATEGORICAL_SPECS:
        return str(value)
    if SPEC[name]["dtype"] == "int":
        return int(round(float(value)))
    return float(value)


# Demo scenarios for the web app (anything not listed uses the defaults).
PRESETS = {
    "Healthy business": {
        "annual_revenue_lakh": 400, "revenue_growth_pct": 18, "net_profit_margin_pct": 16,
        "debt_to_equity": 0.7, "current_ratio": 2.2, "interest_coverage_ratio": 6.0,
        "cash_reserve_months": 7, "loan_overdue_days": 0, "receivable_days": 32,
        "years_in_business": 12, "num_employees": 40, "employee_turnover_pct": 7,
        "capacity_utilization_pct": 88, "inventory_days": 30, "supplier_concentration_pct": 25,
        "digital_adoption_score": 8, "customer_concentration_pct": 18, "competition_index": 3,
        "demand_trend_index": 8, "input_cost_inflation_pct": 3,
        "sector": "Services", "region_type": "Urban",
    },
    "Average business": {},
    "Struggling business": {
        "annual_revenue_lakh": 90, "revenue_growth_pct": -2, "net_profit_margin_pct": 3.0,
        "debt_to_equity": 2.4, "current_ratio": 1.05, "interest_coverage_ratio": 1.8,
        "cash_reserve_months": 1.8, "loan_overdue_days": 30, "receivable_days": 80,
        "years_in_business": 5, "num_employees": 11, "employee_turnover_pct": 26,
        "capacity_utilization_pct": 52, "inventory_days": 95, "supplier_concentration_pct": 58,
        "digital_adoption_score": 3, "customer_concentration_pct": 50, "competition_index": 7,
        "demand_trend_index": 4, "input_cost_inflation_pct": 9.5,
        "sector": "Textiles & Apparel", "region_type": "Semi-urban",
    },
}


def preset_values(name: str) -> dict:
    values = defaults()
    values.update(PRESETS[name])
    return {k: cast_value(k, v) for k, v in values.items()}
