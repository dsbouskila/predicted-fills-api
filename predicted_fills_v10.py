#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Predictive Fills v10 — Option C (API-friendly)
Business logic:
- Only raise actual depletion risk when the next-30/60 payouts are > 0
- Severity and recommendation are driven by expected_deficit and time-to-depletion (TTD)
- EV/hr surfaces positive-value tables even without depletion pressure


Outputs:
    predictive_fill_top_alerts_v10.csv
    predictive_fill_features_v10.csv               (copy-through of the input features + our computed fields)
    predictive_fill_denom_risk_v10.csv            (optional pass-through if exists as v8/v9)
"""

import os
import json
import math
import pandas as pd
import numpy as np

# -------------------------
# Paths
# -------------------------
ROOT_DIR = r"C:\Users\david\OneDrive\Dokumenty\predictedFills"
IN_VERS = ["predictive_fill_features_v9.csv", "predictive_fill_features_v8.csv"]
OUT_ALERTS = os.path.join(ROOT_DIR, "predictive_fill_top_alerts_v10.csv")
OUT_FEATURES = os.path.join(ROOT_DIR, "predictive_fill_features_v10.csv")
# if a denom file exists from v9/v8, copy to v10 name for convenience
DENOM_CANDIDATES = ["predictive_fill_denom_risk_v9.csv", "predictive_fill_denom_risk_v8.csv"]
OUT_DENOM = os.path.join(ROOT_DIR, "predictive_fill_denom_risk_v10.csv")

BUCKET_MIN = 5
ROLL_60_BUCKETS = 60 // BUCKET_MIN  # 12

# -------------------------
# Helpers
# -------------------------
def load_first_existing(path_list):
    for name in path_list:
        p = os.path.join(ROOT_DIR, name)
        if os.path.exists(p):
            return pd.read_csv(p)
    raise FileNotFoundError("Could not find a v9 or v8 features CSV in predictedFills folder.")

def robust_num(x, default=0.0):
    try:
        v = float(x)
        if math.isnan(v):
            return default
        return v
    except Exception:
        return default

def ensure_dt(df, col):
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def qsafe(df, col):
    return col in df.columns

def ffill_group(df, by_cols, cols):
    return df.sort_values(["bucket"]).groupby(by_cols, as_index=False, group_keys=False).apply(
        lambda t: t.assign(**{c: t[c].ffill() for c in cols if c in t.columns})
    )

# -------------------------
# Business scoring
# -------------------------
def compute_scores(feat: pd.DataFrame) -> pd.DataFrame:
    df = feat.copy()
    # Required minimal columns (we’ll fill missing if necessary)
    for c in ["table_id", "bucket", "rel_balance", "exp_payout_bucket"]:
        if c not in df.columns:
            df[c] = 0

    # types
    df["table_id"] = pd.to_numeric(df["table_id"], errors="coerce")
    df = ensure_dt(df, "bucket")
    df["exp_payout_bucket"] = pd.to_numeric(df.get("exp_payout_bucket", 0), errors="coerce").fillna(0.0)
    df["rel_balance"] = pd.to_numeric(df.get("rel_balance", 0), errors="coerce").fillna(0.0)

    # Rolling 60-min expected payouts (from exp_payout_bucket)
    df = df.sort_values(["table_id", "bucket"])
    df["exp_payout_hr"] = df.groupby("table_id")["exp_payout_bucket"].rolling(ROLL_60_BUCKETS, min_periods=1).sum().reset_index(level=0, drop=True)

    # If exp_payout_next30 not present, build it roughly from forward window;
    # We approximate by summing the NEXT 6 buckets' exp_payout_bucket (excluding current).
    if not qsafe(df, "exp_payout_next30"):
        def fwd_30(tbl):
            v = tbl["exp_payout_bucket"].to_numpy()
            out = np.zeros_like(v)
            for i in range(len(v)):
                j = min(len(v), i + 1 + (30 // BUCKET_MIN))
                out[i] = v[i+1:j].sum() if i+1 < j else 0.0
            tbl["exp_payout_next30"] = out
            return tbl
        df = df.groupby("table_id", group_keys=False).apply(fwd_30)
    else:
        df["exp_payout_next30"] = pd.to_numeric(df["exp_payout_next30"], errors="coerce").fillna(0.0)

    # Safety buffer — prefer provided net_std6 if available; otherwise dynamic from net_value rolling std over 6 buckets
    if qsafe(df, "net_std6"):
        df["net_std6"] = pd.to_numeric(df["net_std6"], errors="coerce").fillna(0.0)
        safety = df["net_std6"] * 0.5  # conservative half-σ
    else:
        # DIY std
        if not qsafe(df, "net_value"):
            df["net_value"] = 0.0
        tmp = df.sort_values(["table_id", "bucket"]).groupby("table_id")["net_value"].rolling(6, min_periods=1).std().reset_index(level=0, drop=True)
        safety = tmp.fillna(0.0) * 0.5
    df["safety_buffer"] = safety

    # Balance available for payouts — if rel_balance < 0 treat as zero available to avoid false positives from historical drains
    df["balance_available"] = df["rel_balance"].clip(lower=0.0)

    # Expected deficit only if there’s forward demand (next-30 > 0)
    df["expected_deficit"] = (df["exp_payout_next30"] - df["balance_available"] - df["safety_buffer"]).clip(lower=0.0)

    # Time to depletion (minutes). If deficit==0, set large number (no pressure)
    # Use exp_payout_hr as payout velocity; floor to 5 minutes minimum when active
    df["predicted_time_to_depletion_min"] = np.where(
        df["expected_deficit"] > 0,
        np.maximum((df["expected_deficit"] / (df["exp_payout_hr"].replace(0, np.nan))) * 60.0, 5.0),
        999.0
    )
    df["predicted_time_to_depletion_min"] = df["predicted_time_to_depletion_min"].replace([np.inf, -np.inf], 999.0).fillna(999.0).astype(int)

    # EV/hr — simple hybrid:
    #   1) If we have bet_sum, use rolling 60-min bet_sum * hold (0.012 baseline)
    #   2) Else fallback to exp_payout_hr * hold
    hold = 0.012  # baseline hold (can be tuned per game)
    if qsafe(df, "bet_sum"):
        df["bet_sum"] = pd.to_numeric(df["bet_sum"], errors="coerce").fillna(0.0)
        df["bet_sum_hr"] = df.groupby("table_id")["bet_sum"].rolling(ROLL_60_BUCKETS, min_periods=1).sum().reset_index(level=0, drop=True)
        df["expected_value_per_hour"] = df["bet_sum_hr"] * hold
    else:
        df["expected_value_per_hour"] = df["exp_payout_hr"] * hold

    # ROI of intervention — scaled EV/hr vs. expected_deficit. If no deficit, ROI=EV/hr (pure opportunity)
    df["roi_of_intervention"] = np.where(
        df["expected_deficit"] > 0,
        (df["expected_value_per_hour"] / (df["expected_deficit"] + 1.0)) * 100.0,
        df["expected_value_per_hour"]
    )

    # Risk score — use model probability if available; else probabilistic proxy from ratio of deficit vs. buffer
    if qsafe(df, "fill_probability"):
        df["risk_score"] = pd.to_numeric(df["fill_probability"], errors="coerce").fillna(0.0)
    else:
        # logistic-ish transform on deficit / (buffer + hr payout)
        numer = df["expected_deficit"]
        denom = (df["safety_buffer"] + df["exp_payout_hr"] + 1.0)
        x = numer / denom
        df["risk_score"] = 1.0 / (1.0 + np.exp(-3.0 * (x - 0.5)))
        df["risk_score"] = df["risk_score"].clip(0.0, 1.0)

    # Severity & Recommendation (Option C)
    def decide(row):
        deficit = robust_num(row["expected_deficit"])
        ttd = int(robust_num(row["predicted_time_to_depletion_min"], 999))
        evh = robust_num(row["expected_value_per_hour"])

        if deficit > 0 and ttd <= 45:
            return ("critical", "Immediate fill — within 45 minutes")
        if deficit > 0 and ttd <= 90:
            return ("high", "Fill within the next 60 minutes")
        if evh > 0:
            return ("medium", "Monitor — positive EV table")
        return ("low", "Monitor")

    sev, rec = [], []
    for _, r in df.iterrows():
        s, rc = decide(r)
        sev.append(s)
        rec.append(rc)
    df["severity"] = sev
    df["recommendation"] = rec

    # Alert envelope
    # Prefer ISO with no seconds in alert_id; keep updated with timezone if present
    upd = df["bucket"].dt.tz_localize(None).dt.strftime("%Y-%m-%dT%H:%M")
    df["alert_id"] = df["table_id"].astype("Int64").astype(str) + "_" + upd
    df["updated"] = df["bucket"].dt.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(r"([-+]\d{2})(\d{2})$", r"\1:\2", regex=True)

    # API-friendly fields
    keep_cols = [
        "alert_id", "table_id", "severity", "recommendation",
        "risk_score", "expected_deficit", "predicted_time_to_depletion_min",
        "expected_value_per_hour", "roi_of_intervention", "bucket",
        "rel_balance", "exp_payout_next30", "exp_payout_hr", "safety_buffer", "updated"
    ]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = np.nan

    # Alert type constant
    df["alert_type"] = "ChipDepletion"

    # Clean numeric types for export readability
    df["table_id"] = df["table_id"].astype("Int64").astype(str)
    for c in ["risk_score", "expected_deficit", "expected_value_per_hour", "roi_of_intervention", "exp_payout_next30", "exp_payout_hr", "safety_buffer"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Export features + computed fields for audit
    df.sort_values(["severity", "risk_score"], ascending=[True, False]).to_csv(OUT_FEATURES, index=False)

    # Top alerts — prioritize real deficits, then high EV, then probability
    sort_cols = [
        (df["expected_deficit"] > 0).astype(int),   # real risk first
        (df["severity"].map({"critical":3,"high":2,"medium":1,"low":0})).fillna(0).astype(int),
        df["risk_score"]
    ]
    order = np.lexsort(tuple(col.values for col in sort_cols[::-1]))
    out = df.iloc[order[::-1]].copy()

    # Compact alert payload
    out_alerts = out[[
        "alert_id","table_id","alert_type","severity","risk_score",
        "expected_deficit","predicted_time_to_depletion_min",
        "expected_value_per_hour","roi_of_intervention",
        "recommendation","updated",
        # rationale (flat, API will package if needed)
        "rel_balance","exp_payout_next30","exp_payout_hr","safety_buffer","bucket"
    ]].head(200)

    # Export
    out_alerts.to_csv(OUT_ALERTS, index=False)

    # Optional denom copy-through
    for cand in DENOM_CANDIDATES:
        p = os.path.join(ROOT_DIR, cand)
        if os.path.exists(p):
            try:
                pd.read_csv(p).to_csv(OUT_DENOM, index=False)
            except Exception:
                pass
            break

    print(f"[OK] Alerts:   {OUT_ALERTS}")
    print(f"[OK] Features: {OUT_FEATURES}")
    if os.path.exists(OUT_DENOM):
        print(f"[OK] Denoms:   {OUT_DENOM}")

    return out_alerts, df


def main():
    feat_in = load_first_existing(IN_VERS)
    _alerts, _full = compute_scores(feat_in)


if __name__ == "__main__":
    main()
