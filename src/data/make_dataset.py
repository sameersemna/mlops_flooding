from utils import data_loading_wasserportal, helpers
from fe.constants import DATE_END, DATE_START

config_groundwater = {
    'thema': 'gws',
    'exportthema': 'gw',
    'sreihe': 'ew',
    "anzeige": "d",
    "smode": "c"
}

def fetch_wasserportal(num_stations=20):
    try:
        return data_loading_wasserportal.get_gw_master(helpers.convert_date_format(DATE_START),
                                                    helpers.convert_date_format(DATE_END),
                                                    config_groundwater,
                                                    num_stations=num_stations)
    except Exception as e:
        return {"error": f"An error occurred: {e}"}

