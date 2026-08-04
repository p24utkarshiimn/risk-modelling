"""
Synthetic Loan / Account-Level Data Generator
==============================================

Produces realistic, banking-style loan-level records (balances, repayment
history, delinquency flags, GL categorization) with:

  * Deliberately embedded default/roll-rate dynamics driven by risk factors
    (FICO, DTI, LTV, product type, vintage/seasoning curve, macro stress
    windows) — so defaults aren't random noise, they follow patterns a
    credit-risk model would expect to find.

  * Deliberately embedded data-quality anomalies (negative balances,
    orphaned customer IDs, post-charge-off payments, duplicate account
    IDs, sign errors, impossible FICO/rate values, backdated records,
    GL mis-mapping, balance spikes without a modification event) — useful
    for testing anomaly detection, reconciliation, or data-validation
    pipelines.

  * A ground-truth label column (optional, off by default) that records
    *which* anomaly was injected into a row, so detection logic can be
    scored against a known answer key. Real production data would not
    carry this column — toggle `include_ground_truth_labels=False` to
    produce output indistinguishable in shape from a real core-banking
    extract.

This is a synthetic data generator only. No real customer, account, or
institution data is used or referenced.

Usage
-----
    from loan_data_generator import generate_accounts, write_csv

    write_csv("loans.csv", n_accounts=10_000, seed=42)

or from the command line:

    python loan_data_generator.py --n 10000 --out loans.csv --seed 42
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import random
import uuid
from dataclasses import dataclass, field
from typing import Iterator, Optional


# --------------------------------------------------------------------------
# Reference data / GL mapping
# --------------------------------------------------------------------------

PRODUCTS = {
    "MORTGAGE":     {"gl": "1210 - Loans: Residential Mortgage",     "term_range": (180, 360), "rate_range": (0.045, 0.075), "secured": True},
    "HELOC":        {"gl": "1215 - Loans: Home Equity Line",         "term_range": (60, 240),  "rate_range": (0.065, 0.11),  "secured": True},
    "AUTO":         {"gl": "1230 - Loans: Consumer Auto",            "term_range": (36, 72),   "rate_range": (0.04, 0.14),   "secured": True},
    "PERSONAL":     {"gl": "1240 - Loans: Unsecured Consumer",       "term_range": (12, 60),   "rate_range": (0.09, 0.24),   "secured": False},
    "CREDIT_CARD":  {"gl": "1250 - Loans: Credit Card Receivables",  "term_range": (None, None), "rate_range": (0.16, 0.29), "secured": False},
    "SBA_COMMERCIAL": {"gl": "1310 - Loans: Commercial SBA",         "term_range": (60, 300),  "rate_range": (0.055, 0.10),  "secured": True},
}

STATES = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI",
          "NJ", "VA", "WA", "AZ", "MA", "TN", "IN", "MO", "WI", "CO"]

# DPD state machine, ordered by severity
DPD_STATES = ["CURRENT", "30DPD", "60DPD", "90DPD", "120PLUS_DPD", "DEFAULT", "CHARGED_OFF", "PAID_OFF"]

MBA_CODE = {  # single-letter roll-rate history codes (MBA-style convention)
    "CURRENT": "C", "30DPD": "1", "60DPD": "2", "90DPD": "3",
    "120PLUS_DPD": "4", "DEFAULT": "D", "CHARGED_OFF": "X", "PAID_OFF": "P",
}


# --------------------------------------------------------------------------
# Risk / macro configuration — this is where "deliberate patterns" live
# --------------------------------------------------------------------------

@dataclass
class StressWindow:
    """A simulated macro shock (e.g. a regional recession) that elevates
    hazard rates for accounts active during the window."""
    start: dt.date
    end: dt.date
    hazard_multiplier: float = 2.5


DEFAULT_STRESS_WINDOWS = [
    StressWindow(dt.date(2020, 3, 1), dt.date(2020, 9, 30), hazard_multiplier=2.2),   # COVID-shaped shock
    StressWindow(dt.date(2023, 1, 1), dt.date(2023, 8, 31), hazard_multiplier=1.6),   # rate-hike stress
]


def seasoning_multiplier(months_on_book: int) -> float:
    """Classic vintage curve: defaults are rare in the first few months,
    peak around 12-24 months on book, then taper off (survivorship)."""
    if months_on_book <= 2:
        return 0.15
    if months_on_book <= 6:
        return 0.5
    if months_on_book <= 24:
        # ramps up to a peak around month 15, tapers by month 24
        peak = 15
        return 1.0 + 1.4 * math.exp(-((months_on_book - peak) ** 2) / (2 * 8 ** 2))
    if months_on_book <= 48:
        return 0.7
    return 0.35


def base_monthly_hazard(fico: int, dti: float, ltv: Optional[float], product: str) -> float:
    """Baseline probability of a delinquency-triggering missed payment in a
    given month, before seasoning/macro adjustment. Lower FICO, higher DTI,
    higher LTV, and unsecured/high-rate products all push risk up — this
    mirrors real underwriting risk ordering."""
    fico_term = max(0.0, (700 - fico) / 400)          # 0 at 700+, ~0.375 at 550
    dti_term = max(0.0, (dti - 0.36) / 0.6)             # kicks in above 36% DTI
    ltv_term = max(0.0, ((ltv or 0.5) - 0.8) / 0.5)     # kicks in above 80% LTV
    product_term = {
        "MORTGAGE": 0.004, "HELOC": 0.006, "AUTO": 0.010,
        "PERSONAL": 0.018, "CREDIT_CARD": 0.022, "SBA_COMMERCIAL": 0.008,
    }[product]
    hazard = product_term + 0.02 * fico_term + 0.015 * dti_term + 0.01 * ltv_term
    return min(hazard, 0.35)


def macro_multiplier(as_of: dt.date, windows: list[StressWindow]) -> float:
    for w in windows:
        if w.start <= as_of <= w.end:
            return w.hazard_multiplier
    return 1.0


# --------------------------------------------------------------------------
# Core account simulation
# --------------------------------------------------------------------------

def _amortized_payment(principal: float, annual_rate: float, term_months: int) -> float:
    if term_months is None or term_months <= 0:
        return round(principal * 0.02, 2)  # revolving min-payment approximation
    r = annual_rate / 12
    if r == 0:
        return round(principal / term_months, 2)
    pay = principal * (r * (1 + r) ** term_months) / ((1 + r) ** term_months - 1)
    return round(pay, 2)


def _simulate_dpd_path(
    origination: dt.date,
    as_of: dt.date,
    fico: int,
    dti: float,
    ltv: Optional[float],
    product: str,
    stress_windows: list[StressWindow],
    rng: random.Random,
) -> list[str]:
    """Month-by-month roll-rate simulation producing a list of DPD states,
    one per month on book, up to `as_of` (or until charge-off/payoff)."""
    months_on_book = (as_of.year - origination.year) * 12 + (as_of.month - origination.month)
    months_on_book = max(months_on_book, 1)

    path = []
    state = "CURRENT"
    for m in range(1, months_on_book + 1):
        month_date = dt.date(
            origination.year + (origination.month - 1 + m) // 12,
            (origination.month - 1 + m) % 12 + 1,
            1,
        )
        hazard = (
            base_monthly_hazard(fico, dti, ltv, product)
            * seasoning_multiplier(m)
            * macro_multiplier(month_date, stress_windows)
        )

        if state == "CURRENT":
            # small chance of early full payoff (more likely once seasoned)
            if m > 6 and rng.random() < 0.004 * seasoning_multiplier(m):
                state = "PAID_OFF"
            elif rng.random() < hazard:
                state = "30DPD"
        elif state == "30DPD":
            roll = rng.random()
            if roll < 0.45:
                state = "CURRENT"        # cures
            elif roll < 0.85:
                state = "30DPD"          # stays
            else:
                state = "60DPD"          # rolls forward
        elif state == "60DPD":
            roll = rng.random()
            if roll < 0.25:
                state = "30DPD"
            elif roll < 0.55:
                state = "60DPD"
            else:
                state = "90DPD"
        elif state == "90DPD":
            roll = rng.random()
            if roll < 0.12:
                state = "60DPD"
            elif roll < 0.45:
                state = "90DPD"
            else:
                state = "120PLUS_DPD"
        elif state == "120PLUS_DPD":
            roll = rng.random()
            if roll < 0.08:
                state = "90DPD"
            elif roll < 0.55:
                state = "120PLUS_DPD"
            else:
                state = "DEFAULT"
        elif state == "DEFAULT":
            state = "CHARGED_OFF"
        elif state in ("CHARGED_OFF", "PAID_OFF"):
            path.append(state)
            break

        path.append(state)

    return path


@dataclass
class AccountRecord:
    account_id: str
    customer_id: str
    product_type: str
    gl_category: str
    origination_date: dt.date
    maturity_date: Optional[dt.date]
    term_months: Optional[int]
    original_balance: float
    interest_rate: float
    current_balance: float
    monthly_payment: float
    fico_score: int
    dti_ratio: float
    ltv_ratio: Optional[float]
    state: str
    delinquency_status: str
    days_past_due: int
    months_on_book: int
    payment_history_12m: str
    times_30dpd_l12m: int
    times_60plus_dpd_l12m: int
    last_payment_date: Optional[dt.date]
    last_payment_amount: Optional[float]
    next_payment_due_date: Optional[dt.date]
    charge_off_date: Optional[dt.date]
    charge_off_amount: Optional[float]
    modification_flag: bool
    anomaly_label: str = ""  # ground truth, optional


def _pick_product(rng: random.Random) -> str:
    weights = {"MORTGAGE": 0.28, "HELOC": 0.08, "AUTO": 0.24, "PERSONAL": 0.14,
               "CREDIT_CARD": 0.20, "SBA_COMMERCIAL": 0.06}
    return rng.choices(list(weights.keys()), weights=list(weights.values()))[0]


def _random_date(rng: random.Random, start: dt.date, end: dt.date) -> dt.date:
    delta = (end - start).days
    return start + dt.timedelta(days=rng.randint(0, max(delta, 0)))


def _generate_one_account(rng: random.Random, as_of: dt.date, stress_windows: list[StressWindow]) -> AccountRecord:
    product = _pick_product(rng)
    cfg = PRODUCTS[product]

    origination = _random_date(rng, as_of - dt.timedelta(days=6 * 365), as_of - dt.timedelta(days=30))
    fico = int(rng.gauss(690, 65))
    fico = max(300, min(850, fico))
    dti = max(0.05, min(0.65, rng.gauss(0.34, 0.12)))
    ltv = None
    if cfg["secured"]:
        ltv = max(0.35, min(1.15, rng.gauss(0.78, 0.13)))

    term_lo, term_hi = cfg["term_range"]
    term_months = rng.randint(term_lo, term_hi) if term_lo else None
    rate_lo, rate_hi = cfg["rate_range"]
    rate = round(rng.uniform(rate_lo, rate_hi), 4)

    if product == "CREDIT_CARD":
        original_balance = round(rng.uniform(500, 25000), 2)
    elif product == "MORTGAGE":
        original_balance = round(rng.uniform(120000, 850000), 2)
    elif product == "HELOC":
        original_balance = round(rng.uniform(15000, 200000), 2)
    elif product == "AUTO":
        original_balance = round(rng.uniform(8000, 65000), 2)
    elif product == "SBA_COMMERCIAL":
        original_balance = round(rng.uniform(50000, 2_000_000), 2)
    else:  # PERSONAL
        original_balance = round(rng.uniform(2000, 40000), 2)

    monthly_payment = _amortized_payment(original_balance, rate, term_months)

    dpd_path = _simulate_dpd_path(origination, as_of, fico, dti, ltv, product, stress_windows, rng)
    months_on_book = len(dpd_path)
    current_state = dpd_path[-1]

    # Roughly amortize/paydown balance based on months elapsed and payment status
    paid_months = sum(1 for s in dpd_path if s == "CURRENT")
    if term_months:
        paydown_fraction = min(0.97, paid_months / term_months)
    else:
        # revolving: balance drifts with utilization, not a clean amortization
        paydown_fraction = min(0.6, paid_months * 0.01)
    current_balance = round(original_balance * (1 - paydown_fraction), 2)

    charge_off_date = None
    charge_off_amount = None
    if current_state == "CHARGED_OFF":
        co_month_index = len(dpd_path)
        charge_off_date = dt.date(
            origination.year + (origination.month - 1 + co_month_index) // 12,
            (origination.month - 1 + co_month_index) % 12 + 1,
            1,
        )
        charge_off_amount = current_balance
    elif current_state == "PAID_OFF":
        current_balance = 0.0

    dpd_map = {"CURRENT": 0, "30DPD": 30, "60DPD": 60, "90DPD": 90, "120PLUS_DPD": 120,
               "DEFAULT": 150, "CHARGED_OFF": 999, "PAID_OFF": 0}
    days_past_due = dpd_map[current_state]

    last_12 = dpd_path[-12:] if len(dpd_path) >= 12 else dpd_path
    history_str = "".join(MBA_CODE[s] for s in last_12)
    times_30 = sum(1 for s in last_12 if s == "30DPD")
    times_60plus = sum(1 for s in last_12 if s in ("60DPD", "90DPD", "120PLUS_DPD", "DEFAULT", "CHARGED_OFF"))

    last_payment_date = as_of - dt.timedelta(days=rng.randint(1, 34)) if current_state not in ("CHARGED_OFF",) else \
        (charge_off_date - dt.timedelta(days=rng.randint(30, 90)) if charge_off_date else None)
    last_payment_amount = monthly_payment if current_state != "CHARGED_OFF" else 0.0
    next_due = as_of + dt.timedelta(days=rng.randint(1, 30)) if current_state not in ("CHARGED_OFF", "PAID_OFF") else None

    maturity_date = None
    if term_months:
        maturity_date = dt.date(
            origination.year + (origination.month - 1 + term_months) // 12,
            (origination.month - 1 + term_months) % 12 + 1,
            1,
        )

    modification_flag = rng.random() < (0.08 if times_60plus > 0 else 0.005)

    return AccountRecord(
        account_id=f"LN-{uuid.uuid4().hex[:10].upper()}",
        customer_id=f"CUST-{uuid.uuid4().hex[:8].upper()}",
        product_type=product,
        gl_category=cfg["gl"],
        origination_date=origination,
        maturity_date=maturity_date,
        term_months=term_months,
        original_balance=original_balance,
        interest_rate=rate,
        current_balance=max(current_balance, 0.0),
        monthly_payment=monthly_payment,
        fico_score=fico,
        dti_ratio=round(dti, 3),
        ltv_ratio=round(ltv, 3) if ltv is not None else None,
        state=rng.choice(STATES),
        delinquency_status=current_state,
        days_past_due=days_past_due,
        months_on_book=months_on_book,
        payment_history_12m=history_str,
        times_30dpd_l12m=times_30,
        times_60plus_dpd_l12m=times_60plus,
        last_payment_date=last_payment_date,
        last_payment_amount=last_payment_amount,
        next_payment_due_date=next_due,
        charge_off_date=charge_off_date,
        charge_off_amount=charge_off_amount,
        modification_flag=modification_flag,
    )


# --------------------------------------------------------------------------
# Anomaly injection — deliberate, labeled data-quality defects
# --------------------------------------------------------------------------

ANOMALY_TYPES = [
    "NEGATIVE_BALANCE",
    "BALANCE_SPIKE_NO_MOD",
    "ORPHAN_CUSTOMER_ID",
    "IMPOSSIBLE_FICO",
    "RATE_OUTLIER",
    "PAYMENT_AFTER_CHARGEOFF",
    "GL_MISMATCH",
    "FUTURE_DATED_ORIGINATION",
    "BACKDATED_LAST_PAYMENT",
    "DUPLICATE_ACCOUNT_ID",
]


def _inject_anomaly(rec: AccountRecord, anomaly_type: str, rng: random.Random, as_of: dt.date) -> AccountRecord:
    if anomaly_type == "NEGATIVE_BALANCE":
        rec.current_balance = -abs(rec.current_balance) if rec.current_balance else -round(rng.uniform(100, 5000), 2)
    elif anomaly_type == "BALANCE_SPIKE_NO_MOD":
        rec.current_balance = round(rec.original_balance * rng.uniform(1.3, 2.0), 2)
        rec.modification_flag = False
    elif anomaly_type == "ORPHAN_CUSTOMER_ID":
        rec.customer_id = ""
    elif anomaly_type == "IMPOSSIBLE_FICO":
        rec.fico_score = rng.choice([0, 12, 950, -300])
    elif anomaly_type == "RATE_OUTLIER":
        rec.interest_rate = rng.choice([round(rng.uniform(0.45, 0.95), 4), -round(rng.uniform(0.01, 0.05), 4)])
    elif anomaly_type == "PAYMENT_AFTER_CHARGEOFF":
        if rec.charge_off_date is None:
            rec.charge_off_date = as_of - dt.timedelta(days=rng.randint(30, 120))
            rec.charge_off_amount = rec.current_balance
        rec.last_payment_date = rec.charge_off_date + dt.timedelta(days=rng.randint(5, 60))
        rec.last_payment_amount = round(rng.uniform(50, 500), 2)
    elif anomaly_type == "GL_MISMATCH":
        other = [g["gl"] for k, g in PRODUCTS.items() if k != rec.product_type]
        rec.gl_category = rng.choice(other)
    elif anomaly_type == "FUTURE_DATED_ORIGINATION":
        rec.origination_date = as_of + dt.timedelta(days=rng.randint(10, 400))
    elif anomaly_type == "BACKDATED_LAST_PAYMENT":
        rec.last_payment_date = rec.origination_date - dt.timedelta(days=rng.randint(10, 200))
    elif anomaly_type == "DUPLICATE_ACCOUNT_ID":
        pass  # handled at the batch level in generate_accounts
    rec.anomaly_label = anomaly_type
    return rec


# --------------------------------------------------------------------------
# Public generator
# --------------------------------------------------------------------------

def generate_accounts(
    n_accounts: int,
    as_of: Optional[dt.date] = None,
    seed: Optional[int] = None,
    anomaly_rate: float = 0.03,
    duplicate_id_rate: float = 0.004,
    stress_windows: Optional[list[StressWindow]] = None,
    include_ground_truth_labels: bool = True,
) -> Iterator[dict]:
    """Yield dicts of synthetic loan/account-level records.

    Parameters
    ----------
    n_accounts : number of records to generate
    as_of : snapshot/reporting date (defaults to today)
    seed : RNG seed for reproducibility
    anomaly_rate : fraction of rows deliberately corrupted with a labeled
        data-quality anomaly (0.03 = ~3% of rows)
    duplicate_id_rate : fraction of rows that deliberately reuse a prior
        account_id (simulates a key-collision / ETL bug)
    stress_windows : list of StressWindow objects defining macro shock
        periods that elevate default hazard; defaults to a built-in
        COVID-shaped and rate-hike-shaped window
    include_ground_truth_labels : if True, include an `anomaly_label`
        column recording which anomaly (if any) was injected into each
        row. Set False to emit output shaped like a real core-banking
        extract with no QA metadata.
    """
    rng = random.Random(seed)
    as_of = as_of or dt.date.today()
    stress_windows = stress_windows if stress_windows is not None else DEFAULT_STRESS_WINDOWS

    seen_ids: list[str] = []

    for i in range(n_accounts):
        rec = _generate_one_account(rng, as_of, stress_windows)

        if rng.random() < duplicate_id_rate and seen_ids:
            rec.account_id = rng.choice(seen_ids)
            if include_ground_truth_labels:
                rec.anomaly_label = "DUPLICATE_ACCOUNT_ID"
        else:
            seen_ids.append(rec.account_id)

        if rng.random() < anomaly_rate and not rec.anomaly_label:
            atype = rng.choice(ANOMALY_TYPES)
            rec = _inject_anomaly(rec, atype, rng, as_of)

        row = {
            "account_id": rec.account_id,
            "customer_id": rec.customer_id,
            "product_type": rec.product_type,
            "gl_category": rec.gl_category,
            "origination_date": rec.origination_date.isoformat(),
            "maturity_date": rec.maturity_date.isoformat() if rec.maturity_date else "",
            "term_months": rec.term_months if rec.term_months is not None else "",
            "original_balance": rec.original_balance,
            "interest_rate": rec.interest_rate,
            "current_balance": rec.current_balance,
            "monthly_payment": rec.monthly_payment,
            "fico_score": rec.fico_score,
            "dti_ratio": rec.dti_ratio,
            "ltv_ratio": rec.ltv_ratio if rec.ltv_ratio is not None else "",
            "state": rec.state,
            "delinquency_status": rec.delinquency_status,
            "days_past_due": rec.days_past_due,
            "months_on_book": rec.months_on_book,
            "payment_history_12m": rec.payment_history_12m,
            "times_30dpd_l12m": rec.times_30dpd_l12m,
            "times_60plus_dpd_l12m": rec.times_60plus_dpd_l12m,
            "last_payment_date": rec.last_payment_date.isoformat() if rec.last_payment_date else "",
            "last_payment_amount": rec.last_payment_amount if rec.last_payment_amount is not None else "",
            "next_payment_due_date": rec.next_payment_due_date.isoformat() if rec.next_payment_due_date else "",
            "charge_off_date": rec.charge_off_date.isoformat() if rec.charge_off_date else "",
            "charge_off_amount": rec.charge_off_amount if rec.charge_off_amount is not None else "",
            "modification_flag": rec.modification_flag,
        }
        if include_ground_truth_labels:
            row["anomaly_label"] = rec.anomaly_label

        yield row


def write_csv(path: str, n_accounts: int, **kwargs) -> None:
    rows = generate_accounts(n_accounts, **kwargs)
    first = next(rows)
    fieldnames = list(first.keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(first)
        for row in rows:
            writer.writerow(row)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic loan/account-level banking data.")
    parser.add_argument("--n", type=int, default=5000, help="number of accounts to generate")
    parser.add_argument("--out", type=str, default="synthetic_loans.csv", help="output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--anomaly-rate", type=float, default=0.03, help="fraction of rows with injected anomalies")
    parser.add_argument("--no-labels", action="store_true", help="omit ground-truth anomaly_label column")
    args = parser.parse_args()

    write_csv(
        args.out,
        n_accounts=args.n,
        seed=args.seed,
        anomaly_rate=args.anomaly_rate,
        include_ground_truth_labels=not args.no_labels,
    )
    print(f"Wrote {args.n} synthetic loan records to {args.out}")
