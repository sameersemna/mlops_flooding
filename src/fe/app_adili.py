# Two layer interactive map with fixed view, manual point addition, date filtering, and bulk upload to FastAPI
import streamlit as st
from streamlit_folium import st_folium
import folium
from folium.plugins import MarkerCluster
import pandas as pd
import requests
from datetime import datetime, date
import time

# hallo
# ---------- CONFIG ----------
FASTAPI_load_station_meta = "http://backend:8000/load_station_meta"
FASTAPI_URL = "http://backend:8000/"

st.set_page_config(layout="wide")
st.title("Berlin Interactive Map in GER - Fixed View Berlin - FINAL")


# ---------- LOAD STATIONS ---------- via FastAPI, from DB
if "stations_df" not in st.session_state:
    try:
        resp = requests.get(FASTAPI_load_station_meta, timeout=5)
        if resp.status_code in (200, 201):
            data = resp.json()
            st.session_state.stations_df = pd.DataFrame(data)
            st.success(f"✅ Loaded {len(st.session_state.stations_df)} stations from FastAPI")
        else:
            st.warning(f"⚠️ FastAPI responded with {resp.status_code}: {resp.text}")
            st.session_state.stations_df = pd.DataFrame()
    except Exception as e:
        st.error(f"❌ Error loading stations_meta: {e}")
        st.session_state.stations_df = pd.DataFrame()

stations_df = st.session_state.stations_df
# convert station ID to String
if pd.api.types.is_numeric_dtype(stations_df["ID"]):
    stations_df["ID"] = "Station " + stations_df["ID"].astype(str)

with st.expander("📊 Show station table"):
    st.dataframe(stations_df)
# ---------- LOAD STATIONS ---------- via Local computer
# stations_df = pd.read_csv("./data/wasserportal/stations_groundwater.csv")
# stations_df["ID"] = "Station " + stations_df["ID"].astype(str)


# ---------- SESSION STATE ----------
if "new_points" not in st.session_state:
    st.session_state.new_points = []
if "rerun_flag" not in st.session_state:
    st.session_state.rerun_flag = 0
if "slider_range" not in st.session_state:
    # st.session_state.slider_range = (stations_df["date"].min().date(), stations_df["date"].max().date())
    st.session_state.slider_range = (date(2025, 1, 1), date(2027, 1, 1))
if "api_logs" not in st.session_state:
    st.session_state.api_logs = []
if "current_run_logs" not in st.session_state:
    st.session_state.current_run_logs = []


# ---------- CREATE MAP FUNCTION ----------
def create_map(stations, user_points):
    m = folium.Map(location=[52.52, 13.405], zoom_start=12, tiles="OpenStreetMap")

    # --- Stations layer with MarkerCluster ---
    stations_layer = folium.FeatureGroup(name="Stations", show=True)
    marker_cluster = MarkerCluster().add_to(stations_layer)
    for s in stations:
        popup_text = f"<b>{s['name']}</b><br>Lat: {s['lat']:.5f}<br>Lon: {s['lon']:.5f}"
        popup = folium.Popup(popup_text, max_width=300)
        folium.Marker([s["lat"], s["lon"]], popup=popup, tooltip=s["name"],
                      icon=folium.Icon(color="blue", icon="info-sign")).add_to(marker_cluster)
    stations_layer.add_to(m)

    # --- User-added points layer ---
    user_layer = folium.FeatureGroup(name="User Points", show=True)
    for p in user_points:
        popup_text = f"<b>{p['name']}</b><br>Lat: {p['lat']:.5f}<br>Lon: {p['lon']:.5f}"
        popup = folium.Popup(popup_text, max_width=300)
        folium.Marker([p["lat"], p["lon"]], popup=popup,
                      icon=folium.Icon(color="purple", icon="star")).add_to(user_layer)
    user_layer.add_to(m)

    folium.LayerControl().add_to(m)
    return m

# ---------- FILTER STATIONS ----------
# stations = stations_filtered.iloc[:100].rename(columns={"ID": "name"}).to_dict(orient="records")
stations = stations_df.iloc[:100].rename(columns={"ID": "name"}).to_dict(orient="records")



# ---------- MAP DISPLAY ----------
m = create_map(stations, st.session_state.new_points)
map_data = st_folium(m, width=900, height=600, key=f"map_{st.session_state.rerun_flag}")

# ---------- PANELS BELOW MAP ----------
col_add, col_date, col_empty1, col_empty2 = st.columns(4)

# --- Add Manual Point ---
with col_add:
    st.subheader("➕ Add a new point manually")
    with st.form("manual_point_form", clear_on_submit=True):
        name = st.text_input("Point name", f"New Point {len(st.session_state.new_points)+1}")
        lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=52.52, format="%.5f")
        lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=13.405, format="%.5f")
        submitted = st.form_submit_button("Add Point")

        if submitted:
            new_point = {"id": len(st.session_state.new_points)+1, "lat": lat, "lon": lon, "name": name}
            st.session_state.new_points.append(new_point)
            st.session_state.rerun_flag += 1
            st.success(f"Manually added {name} at {lat:.5f}, {lon:.5f}")

# --- Date Range Filter ---
with col_date:
    st.subheader("📅 Date Range Filter")
    slider_range = st.slider(
        "Select date range",
        min_value=date(2025, 1, 1),
        max_value=date(2027, 1, 1),
        value=st.session_state.slider_range,
        key="date_slider_widget"
    )
    start_input = st.text_input("Start date (YYYY-MM-DD)", value=str("2025-05-01"), key="start_input")
    end_input = st.text_input("End date (YYYY-MM-DD)", value=str("2025-05-31"), key="end_input")

    # Sync slider and text input
    try:
        start_dt = pd.to_datetime(start_input)
        end_dt = pd.to_datetime(end_input)
        if (start_dt.date(), end_dt.date()) != st.session_state.slider_range:
            st.session_state.slider_range = (start_dt.date(), end_dt.date())
            slider_range = st.session_state.slider_range
    except Exception:
        st.error("Invalid date format. Use YYYY-MM-DD.")

# ---------- HANDLE MAP CLICKS ----------
if map_data and map_data.get("last_clicked"):
    lat, lon = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
    matched_station = next((s for s in stations if abs(lat - s["lat"]) < 1e-2 and abs(lon - s["lon"]) < 1e-2), None)
    if matched_station:
        new_point = {"id": len(st.session_state.new_points)+1,
                     "lat": matched_station["lat"],
                     "lon": matched_station["lon"],
                     "name": f"New Point {len(st.session_state.new_points)+1} ({matched_station['name']})"}
    else:
        new_point = {"id": len(st.session_state.new_points)+1,
                     "lat": lat, "lon": lon,
                     "name": f"New Point {len(st.session_state.new_points)+1}"}
    st.session_state.new_points.append(new_point)
    st.session_state.rerun_flag += 1
    st.success(f"Added {new_point['name']} at {lat:.5f}, {lon:.5f}")

# ---------- DATAFRAME ----------
df = pd.DataFrame(st.session_state.new_points)
st.subheader("Added Points")
st.dataframe(df)

# ---------- CSV DOWNLOAD ----------
if not df.empty:
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download added points as CSV", data=csv, file_name="new_points.csv", mime="text/csv")

# ---------- BULK POST TO FASTAPI ----------
st.subheader("Download Data and insert to MySQL databse using FastAPI")
st.write("This section allows you to download data from the FastAPI endpoint and insert it into a MySQL database.")
st.write("Please select start_date and end_date before clicking the button.")

if st.button("⬆️ Upload NEW points to FastAPI"):
    FASTAPI_URL = "http://backend:8000"

    # Reset logs for this run
    st.session_state.current_run_logs = []

    payload = {
        "points": st.session_state.get("new_points", []),
        "date_range": {
            "start_date": str(st.session_state.slider_range[0]),
            "end_date": str(st.session_state.slider_range[1])
        }
    }

    log_placeholder = st.empty()  # placeholder for current run

    try:
        # Step 1: Start background job
        resp = requests.post(f"{FASTAPI_URL}/start_job", json=payload, timeout=10)
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        st.info(f"📌 Job started with ID: {job_id}")

        # Step 2: Poll job status until it finishes
        while True:
            status_resp = requests.get(f"{FASTAPI_URL}/job_status/{job_id}", timeout=10)
            status_resp.raise_for_status()
            job_info = status_resp.json()

            # Update logs for this run
            st.session_state.current_run_logs = job_info.get("messages", [])
            log_placeholder.text("\n".join(st.session_state.current_run_logs))

            # Stop polling if finished or failed
            if job_info["status"] in ["completed", "failed"]:
                st.session_state.api_logs.extend(st.session_state.current_run_logs)
                if job_info["status"] == "completed":
                    st.success("✅ Job completed successfully!")
                else:
                    st.error("❌ Job failed.")
                break

            time.sleep(2)  # wait before polling again

    except Exception as e:
        error_msg = f"❌ Could not reach FastAPI: {e}"
        st.session_state.current_run_logs.append(error_msg)
        st.session_state.api_logs.append(error_msg)
        log_placeholder.text("\n".join(st.session_state.current_run_logs))

# Display persistent logs (all runs)
st.subheader("Progress log (all runs)")
st.text("\n".join(st.session_state.api_logs))


# ---------- CLEAR NEW POINTS ----------
if st.button("🧹 Clear added points"):
    st.session_state.new_points = []
    st.session_state.rerun_flag += 1
    st.success("Cleared all added points.")

st.title("MLflow Model Trainer")

st.write("Click the button to train a RandomForest model and log it to MLflow.")

if st.button("Train Model"):
    with st.spinner("Training..."):
        try:
            # Call FastAPI backend
            response = requests.get("http://backend:8000/train9")  # Use Docker service name
            data = response.json()
            st.success(f"Training completed! Run ID: {data['run_id']}")
            st.metric("Accuracy", f"{data['accuracy']:.4f}")
        except Exception as e:
            st.error(f"Error: {e}")

st.write("You can check the MLflow UI for details: http://localhost:5000")
