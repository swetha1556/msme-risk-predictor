"""Explainable recommendation engine.

Two layers work together:

1. Rule layer  - domain thresholds decide which indicators are a "warning" or
                 "critical" problem and supply practical advice.
2. Model layer - for every problem the owner can act on, the trained ML model is
                 re-run with that indicator moved to a healthy target value
                 ("what-if"). The drop in the 0-100 risk index is the estimated
                 benefit, and recommendations are ranked by it.

Market conditions (competition, demand, input inflation) are outside the owner's
control, so they get advice but no what-if number.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .predict import predict_one


@dataclass(frozen=True)
class Rule:
    feature: str
    label: str
    category: str
    bad: str  # "high" -> big values are bad, "low" -> small values are bad
    warn: float
    critical: float
    target: float  # healthy value used in the what-if simulation
    strength: float  # value at (or better than) which we call it a strength
    title: str
    advice: str
    unit: str = ""
    actionable: bool = True

    def severity(self, v: float) -> Optional[str]:
        if self.bad == "high":
            return "critical" if v >= self.critical else "warning" if v >= self.warn else None
        return "critical" if v <= self.critical else "warning" if v <= self.warn else None

    def is_strength(self, v: float) -> bool:
        return v <= self.strength if self.bad == "high" else v >= self.strength


RULES = [
    Rule("debt_to_equity", "Debt-to-equity", "Financial", "high", 2.0, 3.0, 1.2, 1.0,
         "Reduce your debt burden",
         "Borrowing is high compared with your own capital, so fixed repayments become hard to meet "
         "if sales dip. Repay costly or short-term debt first, avoid borrowing for non-productive "
         "uses, retain more profit in the business, and ask your bank about consolidating or "
         "restructuring loans (collateral-free options under CGTMSE-backed schemes may help).",
         unit="x"),
    Rule("current_ratio", "Current ratio", "Financial", "low", 1.2, 1.0, 1.6, 2.0,
         "Strengthen short-term liquidity",
         "Your short-term assets barely cover (or do not cover) short-term bills. Collect "
         "receivables faster, negotiate longer payment terms with suppliers, reduce slow-moving "
         "stock, and do not fund long-term assets with short-term credit.",
         unit="x"),
    Rule("interest_coverage_ratio", "Interest coverage", "Financial", "low", 2.0, 1.2, 3.5, 5.0,
         "Improve your ability to pay interest",
         "Operating profit only just covers interest costs. Cut avoidable expenses, negotiate a "
         "lower rate or longer tenure with your lender, and hold off on new borrowing until "
         "profitability improves.",
         unit="x"),
    Rule("net_profit_margin_pct", "Net profit margin", "Financial", "low", 4.0, 0.0, 10.0, 15.0,
         "Improve profit margins",
         "Thin or negative margins leave no cushion. Review pricing, drop unprofitable products or "
         "customers, negotiate bulk discounts with suppliers, and track your top three cost heads "
         "every month.",
         unit="%"),
    Rule("revenue_growth_pct", "Revenue growth", "Financial", "low", 0.0, -10.0, 8.0, 15.0,
         "Restart revenue growth",
         "Sales are flat or falling. Re-engage past customers, add one or two sales channels "
         "(online marketplaces, B2B platforms, distributors) and revisit your pricing and product "
         "mix.",
         unit="%"),
    Rule("cash_reserve_months", "Cash reserve", "Financial", "low", 2.0, 1.0, 4.0, 6.0,
         "Build a cash buffer",
         "A small cash cushion makes you vulnerable to delayed payments or a slow month. Aim for "
         "3-4 months of operating expenses: set aside a fixed share of profit every month and "
         "arrange a working-capital / overdraft limit before you need it.",
         unit=" months"),
    Rule("loan_overdue_days", "Loan overdue", "Financial", "high", 15.0, 60.0, 0.0, 0.0,
         "Clear overdue loan payments",
         "Overdue instalments damage your credit record and loans overdue 90+ days are generally "
         "classified as non-performing by banks. Speak to your lender now about rescheduling, "
         "clear the oldest dues first, and set auto-debit or reminders.",
         unit=" days"),
    Rule("receivable_days", "Receivable days", "Financial", "high", 75.0, 105.0, 45.0, 35.0,
         "Collect payments faster",
         "Customers are taking long to pay, which locks up your cash. Tighten credit terms, invoice "
         "immediately, offer a small early-payment discount, follow up on a fixed schedule and "
         "consider invoice discounting (e.g. TReDS platforms). Micro and small units can also use "
         "the MSME Samadhaan portal for delayed payments from buyers.",
         unit=" days"),
    Rule("inventory_days", "Inventory holding", "Operational", "high", 90.0, 130.0, 50.0, 35.0,
         "Cut excess inventory",
         "Too much stock ties up cash and risks obsolescence. Order smaller lots more often, clear "
         "slow-moving items with discounts, and review stock monthly (ABC analysis).",
         unit=" days"),
    Rule("employee_turnover_pct", "Employee turnover", "Operational", "high", 25.0, 40.0, 12.0, 8.0,
         "Reduce staff turnover",
         "Frequent exits raise hiring and training costs and disrupt operations. Compare pay with "
         "local market rates, document key processes, cross-train staff and set up simple "
         "recognition and growth paths.",
         unit="%"),
    Rule("capacity_utilization_pct", "Capacity utilisation", "Operational", "low", 55.0, 40.0, 75.0, 85.0,
         "Use idle capacity",
         "Fixed costs are spread over low output. Look for extra orders (job work, contract "
         "manufacturing, off-season products) or trim idle capacity and shifts.",
         unit="%"),
    Rule("supplier_concentration_pct", "Top-supplier share", "Operational", "high", 60.0, 80.0, 40.0, 25.0,
         "Diversify suppliers",
         "Depending heavily on one supplier is risky. Qualify at least one or two alternates and "
         "keep safety stock for critical inputs.",
         unit="%"),
    Rule("digital_adoption_score", "Digital adoption", "Operational", "low", 4.0, 2.0, 6.0, 8.0,
         "Go digital step by step",
         "Low digital adoption limits efficiency, reach and access to credit. Start with GST-ready "
         "accounting / billing software, UPI and online payments, and a basic online presence "
         "(Google Business Profile, marketplace listing). Digital records also make loan "
         "applications easier.",
         unit="/10"),
    Rule("customer_concentration_pct", "Top-customer share", "Market", "high", 50.0, 70.0, 30.0, 20.0,
         "Reduce dependence on one customer",
         "Losing one big customer could cripple your revenue. Target new segments or regions and "
         "aim to keep any single customer below roughly a third of sales.",
         unit="%"),
    Rule("competition_index", "Competition", "Market", "high", 7.5, 9.0, 6.0, 3.0,
         "Stand out in a crowded market",
         "Intense competition squeezes margins. Differentiate on quality, service or a niche "
         "segment, build repeat-customer loyalty and avoid competing on price alone.",
         unit="/10", actionable=False),
    Rule("demand_trend_index", "Demand trend", "Market", "low", 4.0, 2.5, 6.0, 8.0,
         "Prepare for weak demand",
         "Demand for your offering looks soft. Explore adjacent products or customer segments, "
         "watch market signals monthly, and avoid large capacity or inventory commitments until "
         "demand recovers.",
         unit="/10", actionable=False),
    Rule("input_cost_inflation_pct", "Input cost inflation", "Market", "high", 10.0, 15.0, 6.0, 3.0,
         "Protect margins from rising costs",
         "Rising input prices eat into margins. Negotiate longer fixed-price contracts, revise "
         "selling prices periodically, look for substitute materials and reduce wastage.",
         unit="%", actionable=False),
]


def _fmt(value: float, unit: str) -> str:
    return f"{value:g}{unit}"


def generate_recommendations(model, values: dict) -> dict:
    """Return ranked recommendations, strengths and an 'if you fix everything' scenario."""
    base = predict_one(model, values)
    fixed = dict(values)
    recs, strengths = [], []

    for rule in RULES:
        v = values.get(rule.feature)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        severity = rule.severity(v)
        if severity is None:
            if rule.is_strength(v):
                strengths.append(f"{rule.label}: {_fmt(v, rule.unit)}")
            continue

        impact = delta = None
        if rule.actionable:
            what_if = dict(values)
            what_if[rule.feature] = rule.target
            after = predict_one(model, what_if)
            impact = base["risk_index"] - after["risk_index"]  # points on the 0-100 index
            delta = base["risk_logit"] - after["risk_logit"]  # non-saturating, used for ranking
            fixed[rule.feature] = rule.target

        recs.append({
            "feature": rule.feature,
            "title": rule.title,
            "category": rule.category,
            "severity": severity,
            "current": _fmt(v, rule.unit),
            "target": _fmt(rule.target, rule.unit),
            "advice": rule.advice,
            "impact": None if impact is None else round(impact, 1),
            "delta": delta,
            "share": None,
            "actionable": rule.actionable,
        })

    # relative share of the achievable improvement (only counts changes that help)
    gains = [max(r["delta"], 0.0) for r in recs if r["delta"] is not None]
    total = sum(gains)
    for r in recs:
        if r["delta"] is not None and total > 0:
            r["share"] = round(100 * max(r["delta"], 0.0) / total)

    # most effective first; things the owner cannot control go last
    recs.sort(key=lambda r: (r["delta"] is None, -(r["delta"] or 0.0), r["severity"] != "critical"))

    combined = None
    if any(r["delta"] is not None for r in recs):
        after = predict_one(model, fixed)
        combined = {
            "index_before": base["risk_index"],
            "index_after": after["risk_index"],
            "level_after": after["label"],
        }
    return {"recommendations": recs, "strengths": strengths, "combined": combined, "base": base}
