"""Record Kroger's raw replies for one search as an eval fixture.

Usage: uv run scripts/record_fixture.py TERM ZIP [--force]

Writes evals/fixtures/<term>.json holding the date, zip, location_id and the
/locations and /products replies exactly as Kroger sent them. Never the token.
"""

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
from check_kroger import BASE, get_token
from dotenv import load_dotenv

from kroger_agent.client import PAGE_SIZE
from kroger_agent.models import LocationsResponse, ProductsResponse

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "evals" / "fixtures"


def fixture_name(term: str) -> str:
    """A safe file name for a term: "Whole Milk" -> "whole-milk.json"."""
    slug = re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")
    if not slug:
        raise ValueError(f"Search term {term!r} has no letters or digits for a name")
    return f"{slug}.json"


def build_fixture(
    *,
    term: str,
    zip_code: str,
    location_id: str,
    recorded_on: str,
    locations_raw: bytes,
    products_raw: bytes,
) -> str:
    """Fixture JSON with both replies spliced in byte for byte.

    Re-serializing would rewrite numbers (2.50 -> 2.5) and spacing, so the
    replies are inserted as text. Each must be one JSON value for that to work.
    """
    header: dict[str, str | int] = {
        "recorded_on": recorded_on,  # UTC date, YYYY-MM-DD
        "term": term,
        "zip": zip_code,
        "location_id": location_id,
        "products_limit": PAGE_SIZE,  # filter.limit sent to /products
    }
    fields = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in header.items()]
    for key, raw in (("locations", locations_raw), ("products", products_raw)):
        text = raw.decode("utf-8").strip()
        try:
            json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Kroger's {key} reply is not valid JSON") from e
        fields.append(f"  {json.dumps(key)}: {text}")
    return "{\n" + ",\n".join(fields) + "\n}\n"


def record(term: str, zip_code: str, out_dir: Path, *, force: bool = False) -> Path:
    """Call Kroger for `term` near `zip_code` and write the fixture; return its path."""
    path = out_dir / fixture_name(term)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it")

    with httpx.Client(base_url=BASE, timeout=10) as http:
        token = get_token(http)
        secret = token.access_token.get_secret_value()
        headers = {"Authorization": f"Bearer {secret}"}

        loc = http.get(
            "/locations",
            headers=headers,
            params={"filter.zipCode.near": zip_code, "filter.limit": 1},
        )
        loc.raise_for_status()
        stores = LocationsResponse.model_validate_json(loc.content).data
        if not stores:
            raise LookupError(f"No Kroger store found near {zip_code}")
        location_id = stores[0].location_id

        prod = http.get(
            "/products",
            headers=headers,
            params={
                "filter.term": term,
                "filter.locationId": location_id,
                "filter.limit": PAGE_SIZE,
            },
        )
        prod.raise_for_status()
        ProductsResponse.model_validate_json(prod.content)  # don't save a bad reply

    text = build_fixture(
        term=term,
        zip_code=zip_code,
        location_id=location_id,
        recorded_on=datetime.now(UTC).date().isoformat(),
        locations_raw=loc.content,
        products_raw=prod.content,
    )
    if secret in text:
        raise RuntimeError("The access token appeared in a reply; fixture not saved")
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("term")
    parser.add_argument("zip_code", metavar="ZIP")
    parser.add_argument("--force", action="store_true", help="replace a fixture")
    args = parser.parse_args()

    load_dotenv()  # fills KROGER_CLIENT_ID / KROGER_CLIENT_SECRET from .env
    try:
        path = record(args.term, args.zip_code, FIXTURE_DIR, force=args.force)
    except KeyError:
        raise  # a missing env var: show the traceback naming it
    except (LookupError, ValueError, FileExistsError, httpx.HTTPError) as e:
        sys.exit(str(e))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
