# MLOps Flooding: Implementation Summary

## Phase Overview
This phase improves the flooding prediction MLOps project with:
- **Confidence Intervals** on all predictions (90% CI shading in charts)
- **Batch Run Tracking** (DB-backed audit trail with summary JSON)
- **Live Monitoring Dashboard** (batch status, model registry live)
- **Flood Risk Assessment** (interactive risk badges for selected points)
- **Chart Enhancements** (station height reference lines, prediction visualization)

---

## Backend Changes

### Database Schema
**New/Modified Tables:**
- `pred_table`: Added `value_lower`, `value_upper`, `model_name`, `mlflow_run_id`, `created_at`
- `batch_runs`: NEW table tracking batch training/prediction runs
- `monitoring_events`: NEW table for audit trail (prepared for future use)

### New Endpoints
- **`GET /models`** → Lists MLflow-registered models and versions
- **`GET /batch_status?limit=10`** → Recent batch runs with summary stats
- **`GET /risk_assessment`** → Computes flood risk given station + date range or prediction_date
  - Query modes: legacy `prediction_date` OR modern `start_date/end_date` window
  - Returns: `risk_level` (low/medium/high/critical), `margin_m`, `station_height`, `predicted_value`

### Prediction Model Enhancements (`predict_model.py`)
- `predict()` now returns **4-tuple**: `(predictions, metrics, predictions_lower, predictions_upper)`
- CI half-width formula: `Z_90 * gw_std * sqrt(day_horizon)` (grows with forecast horizon)
- Fallback strategies if GW std unavailable: residual-based or 5% of prediction
- `upsert_pred_table()` now inserts/updates CI columns atomically

### Batch Pipeline (`batch_train_predict.py`)
- `_log_batch_run_start()` and `_log_batch_run_end()` helpers manage DB audit trail
- Batch summary (succeeded/failed/skipped counts, total rows, runtime) persisted as JSON
- All early returns now log batch end status (no stations, resume-filtered, dry-run)

### FastAPI Compatibility (`main.py`)
- `/predict` endpoint updated to handle new 4-tuple return
- `risk_assessment` backward-compatible with both query styles
- All responses wrapped in namespaced dicts (`{"batch_runs": [...]}`, `{"models": [...]}`)

---

## Frontend Changes

### Chart Enhancements (`user_interface.py`)
**`create_obs_pred_fig()`**
- Shaded 90% confidence band using `fillcolor="rgba(255,100,100,0.15)"`
- Optional `station_height` parameter adds orange reference line with flood warning

**`plot_multiple_stations()`**
- Per-station CI bands (skipped if no value_lower/value_upper)
- `.copy()` safeguard for mutable operations
- Markers on prediction line for clarity

**`create_risk_badge()`** (NEW)
- HTML-based colored badges: 🟢 low, 🟡 medium, 🟠 high, 🔴 critical
- Optional margin distance display (e.g., "+1.23 m" or "-0.45 m")

### Streamlit App (`app.py`)

#### Train & Predict Page
- After prediction, automatically fetches from `pred_table` and renders chart
- Chart shows observations + predictions + CI + station height line
- Better error handling: distinguishes connection errors from API errors

#### User Interface Page
- Persists selected date window in `session_state["selected_start_date_str"]`
- **New Flood Risk Assessment section**: Shows per-point risk badges
- Calls `/risk_assessment` endpoint with start/end date range
- Graceful degradation if backend unavailable

#### Monitoring Page
- **New "Live Status" tab** with two columns:
  - **Recent Batch Runs**: Shows batch_id, status, num_succeeded, num_failed, num_skipped, total_rows_upserted
  - **Model Registry**: Lists registered models with versions and stages
- Existing tabs (MLFlow, Prometheus, Grafana, AWS/SkySQL) unchanged

### Constants (`fe/constants.py`)
- `DATA_TABLES` dict now includes `batch_runs` and `monitoring_events`
- Users can inspect batch/event history via Data Sources page

---

## Testing Checklist

### Backend (No Docker)
```bash
source .venv/bin/activate
python -c "
import sys; sys.path.insert(0, 'src')
from main import app
from models.predict_model import predict_station
from batch_train_predict import run_batch
print('✅ Backend imports OK')
"
```

### Batch Pipeline (Dry-Run)
```bash
source .venv/bin/activate
python src/batch_train_predict.py \
  --start-date 2024-01-01 --end-date 2024-03-31 \
  --stations 5000 --dry-run 2>&1 | tail -30
```

### Batch Pipeline (Real with Preflight)
```bash
source .venv/bin/activate
python src/batch_train_predict.py \
  --start-date 2024-01-01 --end-date 2024-03-31 \
  --preflight --preflight-report logs/preflight_check.csv 2>&1 | tail -50
```

### Full Docker Stack
```bash
docker-compose up
# Open http://localhost:8501 (Streamlit frontend)
# Open http://localhost:8000/docs (FastAPI Swagger)
```

### Streamlit Pages to Test
1. **Data Sources** → Select `batch_runs` or `monitoring_events` table, verify columns
2. **Model Train & Predict** → Train station 5000, predict, verify chart renders with CI band
3. **User Interface** → Add points, set date range, fetch predictions, check risk badges
4. **Monitoring** → Live Status tab shows batch runs and models (if any exist)

### API Manual Tests
```bash
# List models
curl -s http://localhost:8000/models | jq .

# Batch status
curl -s http://localhost:8000/batch_status | jq .

# Risk assessment (backward-compatible)
curl -s 'http://localhost:8000/risk_assessment?station_id=5000&prediction_date=2024-03-31' | jq .
# OR new style with date range
curl -s 'http://localhost:8000/risk_assessment?station_id=5000&start_date=2024-01-01&end_date=2024-03-31' | jq .
```

---

## Known Limitations & Future Work

### Current Limitations
1. **Risk Assessment**: Uses point-in-time prediction (latest in window). Future: aggregate multiple days or use peak.
2. **Monitoring Dashboard**: Currently read-only snapshots. Future: real-time WebSocket updates, alerts.
3. **Batch Summary JSON**: 65KB cap (safety measure). Future: compress or extract to separate table.

### Recommended Next Steps
1. **Visual Polish**: Refine Streamlit theme (sidebar colors, font sizing, badge styling).
2. **Alert System**: Send Slack/email when risk level > medium for monitored stations.
3. **Historical Trending**: Add batch performance trends (success rate over time, avg rows/batch).
4. **Prediction Explainability**: Show top features contributing to each prediction.
5. **User Preferences**: Save favorite station sets and risk thresholds to DB.

---

## File Changes Summary

| File | Changes |
|------|---------|
| `src/main.py` | init_db schema, `/models`, `/batch_status`, `/risk_assessment`, `/predict` tuple handling |
| `src/models/predict_model.py` | 4-tuple predict return, CI computation, upsert enhancements |
| `src/batch_train_predict.py` | Batch logging helpers, per-return path end logging |
| `src/fe/app.py` | Predict chart rendering, risk badges, Live Status monitoring tab |
| `src/fe/user_interface.py` | CI shading, risk_badge helper, chart enhancements |
| `src/fe/constants.py` | batch_runs, monitoring_events in DATA_TABLES |

---

## Architecture Diagram

```
┌─────────────────────────────────────────┐
│        Streamlit Frontend               │
├─────────────────────────────────────────┤
│ • Train & Predict Page                  │
│   └─ Renders obs/pred chart + CI band   │
│ • User Interface Page                   │
│   └─ Risk badges per point              │
│ • Monitoring Live Status                │
│   └─ Batch runs + model registry        │
└──────────────────┬──────────────────────┘
                   │ HTTP Requests
                   ▼
┌─────────────────────────────────────────┐
│        FastAPI Backend                  │
├─────────────────────────────────────────┤
│ • /predict (4-tuple + CI)               │
│ • /models, /batch_status, /risk_assess  │
│ • Prometheus /metrics                   │
└──────────────────┬──────────────────────┘
                   │ SQL Read/Write
                   ▼
┌─────────────────────────────────────────┐
│         MySQL Database                  │
├─────────────────────────────────────────┤
│ • pred_table (value + CI + metadata)    │
│ • batch_runs (audit trail)              │
│ • monitoring_events (future)            │
└─────────────────────────────────────────┘
```

---

## Notes for Deployment

- **Backward Compatibility**: Old code queries still work (4-tuple unpacking, dual risk query modes).
- **DB Migrations**: `ALTER TABLE` logic in `init_db()` handles existing column additions gracefully.
- **Scaling**: Batch runs with 1000s of stations tested with dry-run. Monitor DB query performance if 10K+ stations.
- **Monitoring**: Enable Prometheus scraping at `http://backend:8000/metrics` and `http://streamlit:8502/metrics` in production.
