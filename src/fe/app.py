import streamlit as st
import requests
import pandas as pd

from constants import BACKEND_URL, DATA_TABLES, SQL_TABLE_LIMIT_DEFAULT, TITLE, get_engine
from pathlib import Path
# import io
# import sys
# sys.path.append("..")
# sys.path.append('../src')
from streamlit_folium import st_folium
import folium
from folium.plugins import MarkerCluster, Draw
from datetime import datetime, date
import time

engine, _ = get_engine()

st.set_page_config(
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Streamlit specific code ----
# st.title(TITLE)
st.sidebar.title("Table of contents")
pages = [
    "Intro", "Data", "Vizualization", "Modelling", "Test", "Train & Predict",
    "User Interface"
]
page = st.sidebar.radio("Go to", pages)

# --- Page 1 ---
if page == pages[0]:

    st.subheader("Project Objective")
    st.markdown(
        """
The goal of this project is to develop a system capable of analyzing weather and groundwater time series data in Berlin in order to detect potential basement flooding risks. Based on this analysis, users will receive early alerts, allowing them to take preventive actions (e.g., removing valuables or equipment from basements).

**To achieve this, two main datasets have been used:**

- **Daily precipitation levels on a 1 km grid** from the DWD Precipitation Data portal. This dataset provides daily rainfall measurements at a high spatial resolution (1 km²) across the Berlin area. These data help identify spatial and temporal rainfall patterns that may be linked to extreme weather events.

- **Groundwater measurements at 892 stations** from the Berlin Groundwater Measurements portal. This dataset contains daily groundwater level recordings from 892 stations throughout Berlin. These values are essential for assessing how groundwater levels respond to rainfall events, which can help model potential soil saturation and flooding conditions.
        """
    )

    
    st.divider()
    st.subheader("Project Architecture")  

    img_path = Path(__file__).parent / "assets" / "architecture.jpg"
    st.image(str(img_path), caption="High-level system architecture", use_column_width=True)


# --- Page 2 ---
if page == pages[1]:
    st.header("Data")
    st.title("Current Tables from Database")

    selected_table = st.selectbox(
        "Choose a Table:",
        DATA_TABLES,
        format_func=lambda x: f"{DATA_TABLES.get(x)} ({x})")
    selected_table_limit = st.number_input("Enter number of rows",
                                           value=SQL_TABLE_LIMIT_DEFAULT)

    if selected_table and st.button("Get Table"):
        try:
            with st.spinner('Fetching table...'):
                response = requests.get(f"{BACKEND_URL}/show_table", {
                    "table": selected_table,
                    "limit": selected_table_limit
                })

            if response.status_code == 200:
                table_data = response.json()
                if table_data:
                    df = pd.DataFrame(table_data)
                    st.dataframe(df)
                else:
                    st.info(
                        "No data found in the database. Upload a CSV file above."
                    )
            else:
                st.error(
                    f"Error fetching data. Status code: {response.status_code}"
                )
                st.json(response.json())

        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to the backend: {e}")
    st.divider()

    st.title("Update Database from APIs")
    if st.button("Update Data"):
        try:
            with st.spinner('Fetching API data...'):
                response = requests.get(f"{BACKEND_URL}/update_db")

            json_response = response.json()
            st.json(json_response)

            if json_response['fetched_wasserportal'] is not None:
                fetched_wasserportal = pd.read_parquet(f"{json_response['fetched_wasserportal']['file']}")
                st.markdown(f"\n**{json_response['fetched_wasserportal']['file']}**\n")
                st.dataframe(fetched_wasserportal.head())

        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to the backend: {e}")

# --- Page 5 ---
if page == pages[4]:
    st.header("Test")
    st.title("Upload CSV to Database")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        # To convert to a bytes-like object for the request
        file_bytes = uploaded_file.read()
        files = {'file': (uploaded_file.name, file_bytes, uploaded_file.type)}

        try:
            with st.spinner('Uploading and processing...'):
                response = requests.post(f"{BACKEND_URL}/upload-csv",
                                         files=files)

            if response.status_code == 200:
                st.success("CSV file successfully uploaded and data saved!")
            else:
                st.error(
                    f"Error uploading file. Status code: {response.status_code}"
                )
            st.json(response.json())

        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to the backend: {e}")

    st.divider()


# --- New Page: Train & Predict ---
if page == "Train & Predict":
    st.header("Train & Predict Groundwater Levels")
    df_stations = pd.read_sql("SELECT id AS STRING FROM stations_meta", engine)

    st.subheader("Train Model")
    with st.form("train_form"):
        # station_ids = st.text_input("Station IDs (comma separated)",
        #                             value="100")
        station_id_select = st.multiselect(
            "Choose a Station:",
            df_stations,
            max_selections=3,
            format_func=lambda x: f"Station No. {x}")
        start_date = st.text_input("Start Date (YYYY-MM-DD)",
                                   value="2022-01-01")
        end_date = st.text_input("End Date (YYYY-MM-DD)", value="2025-04-30")
        test_size = st.number_input("Test Size (0 for no test split)",
                                    min_value=0.0,
                                    max_value=1.0,
                                    value=0.2)
        submitted_train = st.form_submit_button("Train Model")

        if station_id_select and submitted_train:
            try:
                # station_ids = [str(item) for item in station_id_select]
                # station_ids = ",".join(station_ids)
                # ids = [int(s.strip()) for s in station_ids.split(",") if s.strip()]
                ids = station_ids = [str(item) for item in station_id_select]
                payload = {
                    "station_ids": ids,
                    "start_date": start_date,
                    "end_date": end_date,
                    "test_size": test_size
                }
                with st.spinner("Training model..."):
                    response = requests.post(f"{BACKEND_URL}/train", json=payload)
                st.write("Response:")
                st.json(response.json())
            except Exception as e:
                st.error(f"Training request failed: {e}")

    st.divider()

    st.subheader("Predict Groundwater Levels")
    with st.form("predict_form"):
        # station_id_pred = st.number_input("Station ID", min_value=0, value=100)
        station_id_pred = st.selectbox(
            "Choose a Station:",
            df_stations,
            format_func=lambda x: f"Station No. {x}")
        start_date_pred = st.text_input("Start Date (YYYY-MM-DD)",
                                        value="2025-01-01",
                                        key="pred_start")
        end_date_pred = st.text_input("End Date (YYYY-MM-DD)",
                                      value="2025-04-30",
                                      key="pred_end")
        submitted_predict = st.form_submit_button("Predict")

    if submitted_predict:
        try:
            params = {
                "station_id": station_id_pred,
                "start_date": start_date_pred,
                "end_date": end_date_pred
            }
            with st.spinner("Predicting..."):
                response = requests.get(f"{BACKEND_URL}/predict",
                                        params=params)
            st.write("Prediction run complete.")
            # st.json(response.json())
        except Exception as e:
            st.error(f"Prediction request failed: {e}")


# ----- new page -----
if page == pages[6]: # User Interface
    st.title("🌍 Berlin Interactive Map and Groundwater predictions")

    # ======= INSTRUCTION BOX =======

    st.markdown(
        """
        <div style="border:1px solid #ddd; padding:10px; border-radius:10px;background-color:#f9f9f9;box-shadow: 2px 2px 5px rgba(0,0,0,0.1);">

        ### 👋 Welcome!

        Use this page to **explore groundwater stations in Berlin** and interact with them:

        - 🌍 **Map:** View official groundwater stations on the map (blue markers)
        - 🖱️ **Click:** Click on the map or drop markers to add your own custom points (purple stars)
        - ✍️ **Manual Entry:** Add a point by typing coordinates
        - 📅 **Date Filter:** Adjust the analysis period
        - 📥 **Export:** Download your added points as a CSV file
        </div>
        """,
        unsafe_allow_html=True
    )
    # User input section


    # ---------- LOAD STATIONS ---------- via FastAPI, from DB
    if "stations_df" not in st.session_state:
        try:
            resp = requests.get(f"{BACKEND_URL}/load_station_meta", timeout=5)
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
    if "last_added_point" not in st.session_state:
            st.session_state.last_added_point = None

    # ---------- CREATE MAP FUNCTION ----------
    def create_map(stations, user_points):
        m = folium.Map(location=[52.52, 13.405], zoom_start=12, tiles="OpenStreetMap")

        # --- Stations layer with MarkerCluster ---
        stations_layer = folium.FeatureGroup(name="Stations", show=True)
        marker_cluster = MarkerCluster().add_to(stations_layer)
        for s in stations:
            popup_text = f"<b>{s['name']}</b><br>Lat: {s['lat']:.5f}<br>Lon: {s['lon']:.5f}"
            popup = folium.Popup(popup_text, max_width=300)
            marker=folium.Marker([s["lat"], s["lon"]], popup=popup, tooltip=s["name"],
                        icon=folium.Icon(color="blue", icon="info-sign"))
            # Add custom click handler
            marker.add_to(marker_cluster)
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
    # stations = stations_df.iloc[::3].rename(columns={"ID": "name"}).to_dict(orient="records")
    stations = stations_df.iloc[:100].rename(columns={"ID": "name"}).to_dict(orient="records")

    # Map + Added points side by side
    st.markdown("### 🔎 Explore the map and track your custom points")
    # After loading stations
    with st.expander("📊 Station Table (from Database)"):
        st.markdown(
            "This table shows the **groundwater stations** retrieved from the FastAPI backend. "
            "Each station has an ID, name, and location (lat/lon)."
        )
        st.dataframe(stations_df)

    st.divider()

    # Create two columns with custom width ratios
    col_map, col_table = st.columns([2, 1])   # 2/3 width for map, 1/3 for table

    with col_map:
        st.subheader("🌍 Map of Stations")
        st.markdown("Blue markers = official stations, Purple = your custom points.")
        m = create_map(stations, st.session_state.new_points)
        draw = Draw(
        draw_options={"polyline": False, "polygon": False, "circle": False, "rectangle": False, "circlemarker": False, "marker": True},
        edit_options={"edit": True}
        )
        m.add_child(draw)
        map_data = st_folium(m, width=900, height=600, key=f"map_{st.session_state.rerun_flag}")

    with col_table:
        st.subheader("📋 Added Points")
        st.markdown("Points you clicked on or added manually will appear below.")
        df = pd.DataFrame(st.session_state.new_points)

            # Show success message here instead of directly after adding
        # if st.session_state.last_added_point:
        #     lat = st.session_state.last_added_point["lat"]
        #     lon = st.session_state.last_added_point["lon"]
        #     name = st.session_state.last_added_point["name"]
        #     st.success(f"Added {name} at {lat:.5f}, {lon:.5f}")
        if "last_added_message" in st.session_state:
            st.success(st.session_state.last_added_message)

        if not df.empty:
            st.dataframe(df, use_container_width=True, height=450)
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download added points as CSV", data=csv, file_name="new_points.csv", mime="text/csv")
        else:
            st.info("No points added yet. Try clicking on the map or using the form below!")

    # Controls
    st.divider()
    st.markdown("### ⚙️ Controls")

    # ---------- MAP DISPLAY ----------
    # m = create_map(stations, st.session_state.new_points)
    # map_data = st_folium(m, width=900, height=600, key=f"map_{st.session_state.rerun_flag}")

    # ---------- PANELS BELOW MAP ----------
    col_add, col_date, col_empty1, col_empty2 = st.columns(4)

    # --- Add Manual Point ---
    with col_add:
        st.markdown(
            '<h4 style="font-weight:600;">➕ Add a new point manually</h4>',
            unsafe_allow_html=True
            )
        with st.form("manual_point_form", clear_on_submit=True):
            name = st.text_input("Point name", f"New Point {len(st.session_state.new_points)+1}")
            lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=52.52, format="%.5f")
            lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=13.405, format="%.5f")
            submitted = st.form_submit_button("Add Point")

            if submitted:
                new_point = {"id": len(st.session_state.new_points)+1, "lat": lat, "lon": lon, "name": name}
                st.session_state.new_points.append(new_point)
                st.session_state.last_added_point = new_point
                st.session_state.last_added_message = f"Manually added  {new_point['name']} at {lat:.5f}, {lon:.5f}"
                st.session_state.rerun_flag += 1
                st.success(f"Manually added {name} at {lat:.5f}, {lon:.5f}")

    # --- Date Range Filter ---
    with col_date:

        st.markdown(
            '<h4 style="font-weight:600;">📅 Date Range Filter</h4>',
            unsafe_allow_html=True
            )
        slider_range = st.slider(
            "Select date range",
            min_value=date(2025, 1, 1),
            max_value=date(2027, 1, 1),
            value=st.session_state.slider_range,
            key="date_slider_widget"
        )
        start_input = st.text_input("Start date (YYYY-MM-DD)", value=str("2025-04-01"), key="start_input")
        end_input = st.text_input("End date (YYYY-MM-DD)", value=str("2025-04-30"), key="end_input")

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
    # if map_data and map_data.get("last_clicked"):
    #     lat, lon = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
    #     matched_station = next((s for s in stations if abs(lat - s["lat"]) < 1e-2 and abs(lon - s["lon"]) < 1e-2), None)
    #     if matched_station:
    #         new_point = {"id": len(st.session_state.new_points)+1,
    #                     "lat": matched_station["lat"],
    #                     "lon": matched_station["lon"],
    #                     "name": f"New Point {len(st.session_state.new_points)+1} ({matched_station['name']})"}
    #     else:
    #         new_point = {"id": len(st.session_state.new_points)+1,
    #                     "lat": lat, "lon": lon,
    #                     "name": f"New Point {len(st.session_state.new_points)+1}"}
    #     st.session_state.new_points.append(new_point)
    #     st.session_state.rerun_flag += 1
    #     st.session_state.last_added_point = new_point
    #     st.success(f"Added {new_point['name']} at {lat:.5f}, {lon:.5f}")

    # ---------- HANDLE MAP CLICKS ----------
    if map_data:
        # Case 1 — Clicked on a map object (marker)
        if map_data.get("last_object_clicked"):
            obj = map_data["last_object_clicked"]

            if "tooltip" in obj:
                station_name = obj["tooltip"]
                matched_station = next((s for s in stations if s["name"] == station_name), None)

                if matched_station:
                    new_point = {
                        "id": len(st.session_state.new_points) + 1,
                        "lat": matched_station["lat"],
                        "lon": matched_station["lon"],
                        "name": matched_station["name"]
                    }
                    st.session_state.new_points.append(new_point)
                    st.session_state.rerun_flag += 1
                    st.session_state.last_added_message = f"Added {matched_station['name']} at {matched_station['lat']:.5f}, {matched_station['lon']:.5f}"

        # Case 2 — Clicked anywhere on the map
        elif map_data.get("last_clicked"):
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
            st.session_state.last_added_point = new_point
            st.session_state.last_added_message = f"Added {new_point['name']} at {lat:.5f}, {lon:.5f}"
            st.success(f"Added {new_point['name']} at {lat:.5f}, {lon:.5f}")

        # Case 3 — Clicked on a drawing, drop a point via DARW tool
        elif "last_active_drawing" in map_data:
            drawing = map_data["last_active_drawing"]
            if drawing and drawing["geometry"]["type"] == "Point":
                lat = drawing["geometry"]["coordinates"][1]
                lon = drawing["geometry"]["coordinates"][0]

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
                st.session_state.last_added_point = new_point
                st.session_state.last_added_message = f"Drawed  {new_point['name']} at {lat:.5f}, {lon:.5f}"
                st.success(f"Added {new_point['name']} at {lat:.5f}, {lon:.5f}")

    # -------------------
    # SECTION: Send Data to API for Predictions
    # -------------------

    if st.session_state.new_points and st.session_state.slider_range:

        st.markdown(
            """
            <div style="
                border:1px solid #ddd;
                padding:15px;
                border-radius:10px;
                background-color:#f9f9f9;
                box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
            ">
            <h4 style="font-weight:600;">📈 Get Predictions & History</h4>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button("Fetch Predictions & History"):
            with st.spinner("Sending request to API..."):

                payload = {
                    "points": st.session_state.get("new_points", []),
                    "date_range": {
                        "start_date": str(st.session_state.slider_range[0]),
                        "end_date": str(st.session_state.slider_range[1])
                    }
                }

                try:
                    # Replace this URL with your actual API endpoint
                    API_URL = f"{BACKEND_URL}/fetch_predictions"
                    response = requests.post(API_URL, json=payload, timeout=30)

                    if response.status_code == 200:
                        data = response.json()

                        # Example expected data: {"predictions": [...], "history": [...]}
                        predictions = pd.DataFrame(data.get("predictions", []))
                        history = pd.DataFrame(data.get("history", []))

                        st.success("✅ Predictions and history received!")

                        if not predictions.empty:
                            st.subheader("Predictions")
                            st.dataframe(predictions)

                        if not history.empty:
                            st.subheader("Groundwater Level History")
                            st.dataframe(history.set_index("ID"))

                    else:
                        st.error(f"API Error: {response.status_code} — {response.text}")

                except Exception as e:
                    st.error(f"Error contacting API: {e}")

    else:
        st.info("Select at least one point and a date range to fetch predictions.")

