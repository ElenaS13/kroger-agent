import os
import httpx
from dotenv import load_dotenv

load_dotenv()
BASE = "https://api.kroger.com/v1"

def get_token() -> str:
    r = httpx.post(
        f"{BASE}/connect/oauth2/token",
        auth=(os.environ["KROGER_CLIENT_ID"], os.environ["KROGER_CLIENT_SECRET"]),
        data={"grant_type": "client_credentials", "scope": "product.compact"},
    )
    r.raise_for_status()
    return r.json()["access_token"]

def find_store(token: str, zip_code: str) -> dict:
    r = httpx.get(f"{BASE}/locations",
                  headers={"Authorization": f"Bearer {token}"},
                  params={"filter.zipCode.near": zip_code, "filter.limit": 1})
    r.raise_for_status()
    return r.json()["data"][0]

def search(token: str, term: str, location_id: str) -> list[dict]:
    r = httpx.get(f"{BASE}/products",
                  headers={"Authorization": f"Bearer {token}"},
                  params={"filter.term": term, "filter.locationId": location_id, "filter.limit": 5})
    r.raise_for_status()
    return r.json()["data"]

if __name__ == "__main__":
    t = get_token()
    store = find_store(t, "90024")  # put your zip here
    print("Store:", store["name"])
    for p in search(t, "milk", store["locationId"]):
        print("-", p["description"]) 