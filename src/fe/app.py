import streamlit as st
import requests
import pandas as pd
import io

BACKEND_URL = "http://backend:8000" # FastAPI backend URL (service name in Docker Compose)
TITLE = "Jul25 B MLOPS Flooding"

st.set_page_config(
    page_title=TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title(TITLE)
st.markdown(
    """
    This application demonstrates a three-tier architecture using Docker Compose:
    - **MySQL** database for data storage.
    - **FastAPI** backend for data retrieval and processing.
    - **Streamlit** frontend for a user interface.
    """
)

st.header("Upload CSV to Database")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    # To convert to a bytes-like object for the request
    file_bytes = uploaded_file.read()
    files = {'file': (uploaded_file.name, file_bytes, uploaded_file.type)}
    
    try:
        with st.spinner('Uploading and processing...'):
            response = requests.post(f"{BACKEND_URL}/upload-csv", files=files)
            
        if response.status_code == 200:
            st.success("CSV file successfully uploaded and data saved!")
        else:
            st.error(f"Error uploading file. Status code: {response.status_code}")
        st.json(response.json())
            
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to the backend: {e}")

st.divider()

st.header("Current Posts from Database")

if st.button("Refresh Posts"):
    try:
        with st.spinner('Fetching posts...'):
            response = requests.get(f"{BACKEND_URL}/posts")
            
        if response.status_code == 200:
            posts = response.json()
            if posts:
                df = pd.DataFrame(posts)
                st.dataframe(df)
            else:
                st.info("No posts found in the database. Upload a CSV file above.")
        else:
            st.error(f"Error fetching posts. Status code: {response.status_code}")
            st.json(response.json())
            
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to the backend: {e}")
