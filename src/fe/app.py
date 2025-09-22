import streamlit as st
import requests
import pandas as pd
# import io
# import sys
# sys.path.append("..")
# sys.path.append('../src')

from constants import BACKEND_URL, DATA_TABLES, SQL_TABLE_LIMIT_DEFAULT, TITLE

st.set_page_config(
    page_title=TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Streamlit specific code ----
st.title(TITLE)
st.sidebar.title("Table of contents")
pages = ["Intro", "Data", "Vizualization", "Modelling", "Test"]
page = st.sidebar.radio("Go to", pages)

# --- Page 1 ---
if page == pages[0]:
    st.title(TITLE)
    st.markdown("""
        This application demonstrates a three-tier architecture using Docker Compose:
        - **MySQL** database for data storage.
        - **FastAPI** backend for data retrieval and processing.
        - **Streamlit** frontend for a user interface.
        """)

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
                        "No posts found in the database. Upload a CSV file above."
                    )
            else:
                st.error(
                    f"Error fetching posts. Status code: {response.status_code}"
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

            fetched_wasserportal = pd.read_parquet(
                f"{json_response['fetched_wasserportal']['file']}")
            st.markdown(
                f"\n**{json_response['fetched_wasserportal']['file']}**\n")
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

