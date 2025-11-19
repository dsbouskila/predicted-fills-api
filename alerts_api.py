# api/alerts_api.py
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import os
from datetime import datetime, timezone

# --------------------
# CONFIG
# --------------------
# --------------------
# CONFIG
# --------------------
# Use the directory where alerts_api.py lives
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

ALERTS_CSV_V10 = os.path.join(DATA_DIR, "predictive_fill_top_alerts_v10.csv")
ACK_FILE = os.path.join(DATA_DIR, "acknowledged_alerts_v10.csv")

# --------------------
# APP
# --------------------
app = FastAPI(title="Casino Intervention API", version="v10",
              description="Predicted chip-fill decisions, ROI, and rationale (v10).")

# --------------------
# MODELS
# --------------------
class Rationale(BaseModel):
    rel_balance: Optional[float] = None
    exp_payout_next30: Optional[float] = None
    exp_payout_hr: Optional[float] = None
    safety_buffer: Optional[float] = None
    model: Optional[str] = None
    _raw: Optional[str] = None

class FillCard(BaseModel):
    alert_id: str
    table_id: str
    entity_label: str = Field(description="UI title — e.g., 'TABLE 1016'")
    alert_type: str = "ChipDepletion"
    severity: str
    payout_risk_label: str
    modeled_impact_per_hr: float
    roi: Optional[float] = None
    recommendation: str
    updated: str
    chart_series: List[float] = []
    chart_label: str = "EV/hr"
    rationale: Optional[Rationale] = None

# --------------------
# HELPERS
# --------------------
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _load_alerts_df(): return pd.read_csv(ALERTS_CSV_V10) if os.path.exists(ALERTS_CSV_V10) else pd.DataFrame()

# --------------------
# ACK FILE SCHEMA
# --------------------
ACK_COLUMNS = ["alert_id", "ack_time", "status", "reason", "user"]

def _load_ack_df():
    if os.path.exists(ACK_FILE):
        df = pd.read_csv(ACK_FILE)
        # Ensure all required columns exist
        for col in ACK_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[ACK_COLUMNS]
    # If file doesn't exist → return empty df with full schema
    return pd.DataFrame(columns=ACK_COLUMNS)

def _save_ack(alert_id: str):
    df = _load_ack_df()
    if alert_id in df["alert_id"].values:
        return
    df.loc[len(df)] = [alert_id, _now_iso()]
    df.to_csv(ACK_FILE, index=False)

# --------------------
# BUSINESS
# --------------------
def _severity_label(mins): return "critical" if mins <= 45 else "high" if mins <= 90 else "medium"

def _payout_risk_label(rel, buf):
    if rel is None or buf is None: return "Status unknown"
    if rel <= -3 * (buf or 1): return "Severely under buffer"
    if rel <= -1 * (buf or 1): return "Under buffer"
    if rel < 0: return "Near buffer"
    return "Above buffer"

def _parse_rationale(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, str):
        try: raw = pd.json.loads(raw.replace("'", '"'))
        except: raw = {"_raw": raw}
    if not isinstance(raw, dict): return {}
    out = {}
    for k, v in raw.items():
        lk = k.lower()
        try: v = float(v)
        except: pass
        if lk in ("balance_now", "rel_balance"): out["rel_balance"] = v
        elif lk in ("exp_payout_next30",): out["exp_payout_next30"] = v
        elif lk in ("exp_payout_hr",): out["exp_payout_hr"] = v
        elif lk in ("safety_buffer", "buffer"): out["safety_buffer"] = v
        elif lk == "model": out["model"] = str(v)
        else: out[lk] = v
    return out

def _make_ev_history(seed: int, base: Optional[float]):
    rng = np.random.default_rng(seed)
    base = base or rng.uniform(200, 1200)
    series = [base + rng.normal(0, base * 0.04) for _ in range(20)]
    return [round(max(0, x), 2) for x in series]

# ✅ FIXED — full function restored
def _row_to_card(row: pd.Series) -> FillCard:
    rat = _parse_rationale(row.get("rationale") or row.get("_raw", "{}"))
    ev_hr = float(row.get("expected_value_per_hour", 0.0) or 0.0)
    mins = int(row.get("predicted_time_to_depletion_min", 90))
    sev = _severity_label(mins)

    payout_label = _payout_risk_label(
        rat.get("rel_balance", row.get("rel_balance")),
        rat.get("safety_buffer", row.get("safety_buffer"))
    )

    roi_val = row.get("roi_of_intervention")
    roi_val = None if roi_val is None or pd.isna(roi_val) else float(roi_val)

    rec = "Immediate fill — within 45 minutes" if sev == "critical" else "Schedule fill — within 90 minutes" if sev == "high" else "Monitor"
    entity = f"TABLE {row.get('table_id')}"
    updated = str(row.get("updated") or _now_iso())
    chart = _make_ev_history(hash(row.get("alert_id")) % (2**32), ev_hr)

    # ✅ Correct “Impact value saved”
    impact_val = round(ev_hr * (mins / 60.0), 2)

    return FillCard(
        alert_id=str(row.get("alert_id")),
        table_id=str(row.get("table_id")),
        entity_label=entity,
        alert_type="ChipDepletion",
        severity=sev,
        payout_risk_label=payout_label,
        modeled_impact_per_hr=impact_val,
        roi=roi_val,
        recommendation=rec,
        updated=updated,
        chart_series=chart,
        chart_label="EV/hr",
        rationale=Rationale(
            rel_balance=rat.get("rel_balance"),
            exp_payout_next30=rat.get("exp_payout_next30"),
            exp_payout_hr=rat.get("exp_payout_hr"),
            safety_buffer=rat.get("safety_buffer"),
            model=rat.get("model"),
            _raw=str(rat)
        )
    )

# --------------------
# ENDPOINTS
# --------------------
@app.get("/alerts/fill", response_model=List[FillCard])
def list_fill(
    limit: int = 12,
    start_time: Optional[str] = Query(None, description="Filter alerts from this datetime (ISO format, e.g., 2025-08-02T15:00:00)"),
    end_time: Optional[str] = Query(None, description="Filter alerts until this datetime (ISO format, e.g., 2025-08-02T16:00:00)")
):
    df = _load_alerts_df()
    if df.empty: return []

    # Apply datetime filtering if parameters are provided
    if start_time or end_time:
        # Convert 'updated' column to datetime if it's not already
        df['updated'] = pd.to_datetime(df['updated'], errors='coerce')

        if start_time:
            start_dt = pd.to_datetime(start_time, utc=True)
            df = df[df['updated'] >= start_dt]

        if end_time:
            end_dt = pd.to_datetime(end_time, utc=True)
            df = df[df['updated'] <= end_dt]

    if df.empty: return []

    ack = _load_ack_df()
    df = df[~df["alert_id"].isin(ack["alert_id"])]
    if df.empty: return []

    df["_sev"] = df["predicted_time_to_depletion_min"].apply(lambda m: 0 if m <= 45 else 1 if m <= 90 else 2)
    df["__impact"] = df["expected_deficit"].fillna(0) * -1
    df = df.sort_values(["_sev", "__impact"]).head(limit)
    return [_row_to_card(r) for _, r in df.iterrows()]


@app.post("/alerts/acknowledge/{alert_id}")
def ack(alert_id: str):
    df = _load_ack_df()

    df.loc[len(df)] = [
        alert_id,
        _now_iso(),
        "acknowledged",
        "",
        ""
    ]

    df.to_csv(ACK_FILE, index=False)
    return {"ok": True, "alert_id": alert_id, "status": "acknowledged"}

# --------------------
# REJECT ENDPOINT (NEW)
# --------------------
class RejectPayload(BaseModel):
    reason: Optional[str] = None
    user: Optional[str] = None


@app.post("/alerts/reject/{alert_id}")
def reject(alert_id: str, payload: RejectPayload):
    df = _load_ack_df()

    df.loc[len(df)] = [
        alert_id,
        _now_iso(),
        "rejected",
        payload.reason or "",
        payload.user or ""
    ]

    df.to_csv(ACK_FILE, index=False)

    return {
        "ok": True,
        "alert_id": alert_id,
        "status": "rejected",
        "reason": payload.reason,
        "user": payload.user,
        "timestamp": _now_iso()
    }



app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
