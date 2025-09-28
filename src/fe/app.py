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
from user_interface import run_user_interface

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



if page==pages[6]: # User Interface
    run_user_interface()
