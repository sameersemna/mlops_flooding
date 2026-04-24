# Quick Start: Next Phase Action Plan

## What Just Shipped ✅

The project now has **end-to-end prediction visualization, confidence intervals, batch tracking, and live monitoring** ready for Docker deployment:

1. **Prediction charts** with CI bands and flood warning reference line
2. **Batch run audit trail** persisted to DB (start, end, summary JSON)
3. **Live monitoring dashboard** showing batch/model status
4. **Risk assessment badges** color-coded (🟢 low, 🟡 medium, 🟠 high, 🔴 critical)
5. **3 new FastAPI endpoints** for models, batch status, risk assessment

---

## Next Immediate Step: Run Full Docker Stack

```bash
# 1. Start all services (backend, frontend, MySQL, MLflow, Prometheus, Grafana)
docker-compose up

# 2. Wait for logs to show:
#    "Uvicorn running on http://0.0.0.0:8000"
#    "You can now view your Streamlit app in your browser"

# 3. Open in browser:
#    http://localhost:8501 (Streamlit frontend)
#    http://localhost:8000/docs (FastAPI interactive docs)
#    http://localhost:5000 (MLflow UI)
#    http://localhost:3000 (Grafana dashboards)
```

---

## Validation Checklist (5-10 min)

### Backend Ready Check
```bash
# From host terminal
curl -s http://localhost:8000/models | jq '.count'
# Should return: 0 (or >0 if models exist)

curl -s http://localhost:8000/batch_status | jq '.batch_runs | length'
# Should return: 0 (or >0 if batch runs exist)
```

### Streamlit Pages Quick Test
1. **Data Sources** → Select `batch_runs` table → Click Get Table
   - Should show empty table initially (will fill after first batch)

2. **Model Train & Predict** → Train station 5000 (test data available)
   - Should show chart with blue observation line, red dashed prediction, pink CI band

3. **User Interface** → Add 1-2 points on map → Fetch Predictions
   - Should show risk badges (e.g., 🟢 MEDIUM (margin: +1.23 m))

4. **Monitoring → Live Status** → Check both columns
   - Batch Runs: shows recent runs (0 initially, 1+ after you train)
   - Model Registry: shows registered models from MLflow

---

## Next Suggested Work (Low-Hanging Fruit)

### 1. **Visual Polish** (~30 min)
- Add Streamlit theme in `.streamlit/config.toml`:
  ```toml
  [theme]
  primaryColor = "#FF6B6B"
  backgroundColor = "#FFFFFF"
  secondaryBackgroundColor = "#F5F5F5"
  textColor = "#262730"
  font = "sans serif"
  ```
- Improve Monitoring tab layout (wider columns, better spacing)
- Add loading spinners and better empty states

### 2. **Slack/Email Alerts** (~1 hour)
- When risk_level > "medium", send webhook notification
- File: Add to `src/models/predict_model.py` or batch pipeline
- Requires: SLACK_WEBHOOK_URL env var

### 3. **Historical Trending** (~1.5 hours)
- Add batch performance metrics to Monitoring tab:
  - Success rate % over last 10 batches
  - Avg rows upserted / batch
  - Avg runtime in minutes
- Query: `SELECT * FROM batch_runs ORDER BY start_time DESC LIMIT 20`
- Render: Streamlit area_chart or bar_chart

### 4. **Prediction Export** (~45 min)
- Add "Download Predictions as CSV" button on Model Train & Predict page
- Query predictions from pred_table, convert to CSV
- File download via `st.download_button`

### 5. **Performance Profiling** (~1 hour)
- Run batch with 100 stations and capture timings
- Log to Prometheus + visualize in Grafana
- Identify bottleneck (feature building vs training vs DB writes)
- File: `src/models/profiler.py` or add to existing train.py

---

## Architecture Snapshot

```
Frontend (Streamlit @ :8501)
  ├─ Pages: Intro, Data, Train & Predict, User Map, Monitoring
  └─ Renders charts with CI, badges, live batch status

FastAPI Backend (@ :8000)
  ├─ POST /train → train & log to MLflow
  ├─ GET /predict → run model, return 4-tuple with CI
  ├─ GET /models → list MLflow registry
  ├─ GET /batch_status → recent batch runs
  └─ GET /risk_assessment → compute risk level

MySQL Database
  ├─ pred_table (predictions + CI + metadata)
  ├─ batch_runs (audit trail)
  ├─ stations_meta, gw_table, precip_table
  └─ donor_repairs (auto-repair history)

MLflow (@ :5000)
  └─ Tracks training runs, models, metrics

Monitoring (Prometheus @ :9090, Grafana @ :3000)
  └─ Scrapes /metrics from backend & frontend
```

---

## Key Files for Reference

| Path | Purpose |
|------|---------|
| `src/main.py` | FastAPI backend, endpoints |
| `src/models/predict_model.py` | Prediction logic with CI |
| `src/batch_train_predict.py` | Batch pipeline with logging |
| `src/fe/app.py` | Streamlit pages |
| `src/fe/user_interface.py` | Chart & badge helpers |
| `IMPLEMENTATION_NOTES.md` | Full technical docs |

---

## Debugging Tips

### Docker Issues
```bash
# View backend logs
docker logs <backend_container_id>

# Restart just backend
docker-compose restart backend

# Full rebuild
docker-compose down && docker-compose up --build
```

### Database Issues
```bash
# Connect to MySQL from host
mysql -h localhost -u root -pmysecretpassword mlops_flooding

# Check batch_runs table
SELECT batch_id, status, num_succeeded, num_failed, start_time FROM batch_runs ORDER BY start_time DESC LIMIT 5;
```

### Streamlit Issues
```bash
# Clear cache
rm -rf ~/.streamlit ~/.cache

# Run in debug mode
streamlit run src/fe/app.py --logger.level=debug
```

---

## Success Criteria

✅ After full Docker stack runs for 5 min, all of these should be true:

1. Backend `/models` endpoint returns valid JSON
2. Streamlit loads all 5 pages without errors
3. Training a station produces a chart with CI band + station height line
4. Risk badges appear on User Interface page
5. Monitoring Live Status tab shows batch metrics
6. Batch run appears in `batch_runs` table
7. Predictions have CI columns in `pred_table`

---

## Questions or Next Steps?

Run the Docker stack and let me know:
1. Which page/feature you want to polish first
2. Any data/integration issues
3. Performance targets (e.g., process N stations in M minutes)

Good luck! 🎯
