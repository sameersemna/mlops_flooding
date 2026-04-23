import os
import configparser
import mlflow

current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = f"{current_dir}/.."
root_dir = f"{src_dir}/.."
config = configparser.ConfigParser()
config.read(f'{src_dir}/mlflow.ini')

# Define tracking_uri
host = config['server']['host']
if host in {"0.0.0.0", "::"}:
	# 0.0.0.0 is a bind address, not a client destination.
	host = "127.0.0.1"

tracking_uri = f"http://{host}:{config['server']['port']}"
mlflow.set_tracking_uri(tracking_uri)

