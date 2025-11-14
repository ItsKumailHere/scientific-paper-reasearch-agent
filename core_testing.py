import os
from dotenv import load_dotenv
import requests

load_dotenv()
# You can set your own keys here
API_KEY = os.getenv("GEMIN_API_KEY")
CORE_API_KEY = os.getenv("CORE_API_KEY")


def search_outputs_by_keywords(keywords: str):
    url = "https://api.core.ac.uk/v3/search/outputs"
    headers = {"Authorization": f"Bearer {CORE_API_KEY}"}
    params = {"q": f"fullText:{keywords}", "limit": 5}

    try:
        response = requests.get(url, headers=headers, params=params)
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Error {response.status_code}: {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return None
    

search_outputs_by_keywords("machine learning in healthcare")
