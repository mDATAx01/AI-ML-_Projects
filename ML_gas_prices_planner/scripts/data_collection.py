"""Collect France's latest year of weekly Eurosuper 95 prices including taxes.

Run from the project directory: python scripts/data_collection.py
Offline: python scripts/data_collection.py --workbook data/raw/oil_bulletin_history.xlsx
"""

import argparse
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from urllib.parse import urljoin


try:
    import pandas as pd
    import requests
    from openpyxl import load_workbook
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Run: python -m pip install -r requirements.txt"
    ) from exc


SOURCE_PAGE = "https://energy.ec.europa.eu/data-and-analysis/weekly-oil-bulletin_en"
SHEET = "Prices with taxes"
SERIES = "FR_price_with_tax_euro95"
BASE_DIR = Path(__file__).resolve().parents[1]


class WorkbookLinks(HTMLParser):
    """Find the historical workbook link on the official bulletin page."""

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if "weekly_oil_bulletin_prices_history" in href.lower():
                self.links.append(urljoin(SOURCE_PAGE, href))


def download_workbook(destination):
    with requests.Session() as session:
        session.headers["User-Agent"] = "FranceFuelResearch/1.0"
        page = session.get(SOURCE_PAGE, timeout=(15, 90))
        page.raise_for_status()
        parser = WorkbookLinks()
        parser.feed(page.text)
        urls = list(dict.fromkeys(parser.links))
        if len(urls) != 1:
            raise ValueError(
                "Could not identify one historical workbook link. Download "
                "'Price developments 2005 onwards' from the bulletin page "
                "and rerun with --workbook PATH."
            )
        url = urls[0]
        response = session.get(url, timeout=(15, 120))
        response.raise_for_status()
        if not response.content.startswith(b"PK"):
            raise ValueError("The download is not an XLSX workbook.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(response.content)
    return url


def extract_prices(workbook_path, years):
    """Select the exact series and verify its source units before conversion."""
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        if SHEET not in workbook.sheetnames:
            raise ValueError(f"Expected worksheet {SHEET!r} is missing.")
        rows = workbook[SHEET].iter_rows(values_only=True)
        header = next(rows)
        matches = [i for i, value in enumerate(header) if value == SERIES]
        if len(matches) != 1:
            raise ValueError(f"Expected one column labeled {SERIES!r}.")
        column = matches[0]
        next(rows)  # Human-readable product names
        units = next(rows)
        if str(units[0]).strip().lower() != "date":
            raise ValueError("Unexpected date column layout.")
        unit = str(units[column]).lower().replace(" ", "")
        if unit not in {"1000l", "1000litres", "1000liters"}:
            raise ValueError(f"Unexpected source units: {units[column]!r}")

        observations = []
        for row in rows:
            # Ignore blank/footer rows; typed Excel dates are expected.
            if isinstance(row[0], datetime):
                observations.append((row[0], row[column]))
    finally:
        workbook.close()

    if not observations:
        raise ValueError("No dated observations found.")
    data = pd.DataFrame(observations, columns=["date", "price"])
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()
    end = data["date"].max()
    start = end - pd.DateOffset(years=years)
    data = data.loc[(data["date"] > start) & (data["date"] <= end)].copy()
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    if data["date"].duplicated().any():
        raise ValueError("Duplicate observation dates require investigation.")
    if data["price"].isna().any() or (data["price"] <= 0).any():
        raise ValueError("Missing or invalid French prices require investigation.")
    data["price"] = data["price"] / 1000  # EUR/1,000 litres -> EUR/litre
    data = data.sort_values("date").reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("Not enough observations in the requested period.")

    gaps = []
    for previous, current in zip(data["date"], data["date"].iloc[1:]):
        days = (current - previous).days
        if days != 7:
            gaps.append({
                "from": previous.date().isoformat(),
                "to": current.date().isoformat(),
                "days": days,
            })
    return data, gaps, start, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, default=1,
                        help="Years ending at the latest source observation (default: 1)")
    parser.add_argument("--workbook", type=Path,
                        help="Use an existing workbook instead of downloading")
    parser.add_argument("--output", type=Path,
                        default=BASE_DIR / "data" / "processed" / "france_gasoline.csv")
    args = parser.parse_args()
    if args.years < 1:
        parser.error("--years must be a positive integer")

    raw_path = args.workbook or BASE_DIR / "data" / "raw" / "oil_bulletin_history.xlsx"
    download_url = None
    downloaded_at = None
    if args.workbook is None:
        print("Downloading the official historical workbook...")
        download_url = download_workbook(raw_path)
        downloaded_at = datetime.now(timezone.utc).isoformat()

    data, gaps, start, end = extract_prices(raw_path, args.years)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, date_format="%Y-%m-%d",
                float_format="%.6f")

    metadata = {
        "source_page": SOURCE_PAGE,
        "download_url": download_url,
        "downloaded_at_utc": downloaded_at,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_workbook": str(raw_path.resolve()),
        "worksheet": SHEET,
        "series": SERIES,
        "country": "France",
        "product": "Eurosuper 95",
        "taxes_included": True,
        "source_unit": "EUR/1000 litres",
        "output_unit": "EUR/litre",
        "window_start_exclusive": start.date().isoformat(),
        "window_end_inclusive": end.date().isoformat(),
        "observations": len(data),
        "non_weekly_intervals": gaps,
        "imputed_observations": 0,
        "date_note": "Observation dates; publication dates are not supplied here.",
    }
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved: {args.output.resolve()}")
    print(f"Rows: {len(data)} | {data['date'].min().date()} to {end.date()}")
    print("Prices: EUR/litre, including taxes")
    if gaps:
        print(f"WARNING: {len(gaps)} irregular intervals; see metadata. "
              "No prices were filled in.")
    if len(data) < 45 * args.years:
        print("WARNING: Coverage is shorter or sparser than expected; inspect it.")
    print(data.tail().to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, requests.RequestException) as exc:
        print(f"Collection failed: {exc}", file=sys.stderr)
        sys.exit(1)
