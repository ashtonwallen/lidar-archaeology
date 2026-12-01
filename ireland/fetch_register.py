# /// script
# dependencies = ["pypdf"]
# ///
"""Snapshot public National Monuments Service records for the lidar pilot."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from pypdf import PdfReader


INPUTS = Path(__file__).resolve().parent / "inputs"
SERVICE = "https://services-eu1.arcgis.com/HyjXgkV6KGMSF3jt/arcgis/rest/services"
POINTS = f"{SERVICE}/SMR/FeatureServer/0"
ZONES = f"{SERVICE}/SMRZoneOpenData/FeatureServer/0"
RMP = "https://www.archaeology.ie/app/uploads/2025/03/Archaeology-RMP-Roscommon-Manual-1998-0042.pdf"
RMP_FILE = INPUTS / "roscommon_rmp_manual.pdf"
PILOT_TILES = ((582000, 758000), (582000, 760000), (584000, 758000), (584000, 760000), (586000, 760000))
PILOT_POSITIVES = {"RO041-013----", "RO041-017----", "RO041-022----"}
PRECISION = "ITM EPSG:2157 coordinates are reported to the metre. NMS states the point locations inherit the accuracy of OS six-inch mapping."
ZONE_MEANING = "SMRZone is a monument location area. Use the survey description for monument dimensions."
RMP_ENTRY = re.compile(r"^\s*R[O0]\s*([0-9O]{3})\s*[-–]\s*([0-9O]{3})([0-9O]{2})?[-–—�]+", re.I)

# Material, dimensions and relief interpreted from the corresponding SMR field notes.
# Size pairs are given as reported. Outer axes are retained only where stated.
STATE = {
    "RO039-050----": {
        "role": "primary",
        "interior_diameter_m": [57.2, 55],
        "earthen_bank_width_m": [4.6, 5.1],
        "fosse_top_width_m": [6, 8],
        "note": "Earth bank and ditch documented. A field bank and ditch cross the south side.",
    },
    "RO039-065001-": {
        "role": "secondary",
        "interior_diameter_m": [30, 26],
        "stone_spread_width_m": [1.7, 3.1],
        "note": "Low stone spread of a cashel with a later wall across its interior.",
    },
    "RO039-066----": {
        "role": "primary",
        "interior_diameter_m": [47.7, 43.4],
        "earthen_bank_width_m": [7.2, 7.2],
        "fosse_top_width_m": [6.7, 7.8],
        "note": "Complete overgrown fosse. The bank survives on one side.",
    },
    "RO041-012----": {
        "role": "primary",
        "interior_diameter_m": [31.1, 30.9],
        "earthen_bank_width_m": [4.4, 5.4],
        "fosse_top_width_m": [5.9, 7.2],
        "note": "Ditch and earthen bank documented. A later field boundary crosses the site.",
    },
    "RO041-013----": {
        "role": "primary",
        "interior_diameter_m": [50.3, 50.2],
        "reported_max_external_diameter_m": [60.3, 59.5],
        "earthen_bank_width_m": [4.3, 6.7],
        "fosse_top_width_m": [6, 7],
        "note": "Earthen bank and partial fosse documented. External axes are the survey's reported values.",
    },
    "RO041-014----": {
        "role": "historic_or_cropmark",
        "note": "Possible rath reported as a cropmark in aerial photos, with no visible ground relief.",
    },
    "RO041-015----": {
        "role": "historic_or_cropmark",
        "interior_diameter_m": [35, 35],
        "reported_max_external_diameter_m": [100, 100],
        "note": "Two banks/fosses recorded from aerial evidence. Survey reports no ground visibility.",
    },
    "RO041-016----": {
        "role": "historic_or_cropmark",
        "interior_diameter_m": [60, 60],
        "note": "Mapped in 1837 and 1928. Reported removed before the 1970s, with later cropmark.",
    },
    "RO041-017----": {
        "role": "primary",
        "interior_diameter_m": [58.6, 54.4],
        "reported_max_external_diameter_m": [83.6, 81.1],
        "earthen_bank_width_m": [6.2, 6.9],
        "fosse_top_width_m": [6.4, 9.4],
        "note": "Bivallate rath. Width ranges refer to the inner bank and inner fosse.",
    },
    "RO041-022----": {
        "role": "primary",
        "interior_diameter_m": [76, 59],
        "earthen_bank_width_m": [3.6, 5.2],
        "note": "Partially extant earthen bank with a scarp around remaining arcs. No visible fosse.",
    },
    "RO041-025----": {
        "role": "secondary",
        "interior_diameter_m": [80, 80],
        "earthen_bank_width_m": [5, 5],
        "fosse_top_width_m": [4.5, 4.5],
        "note": "Large enclosure with a prominent bank and ditch. West side partly reclaimed and east side planted.",
    },
    "RO041-036----": {
        "role": "historic_or_cropmark",
        "interior_diameter_m": [53.6, 41.7],
        "note": "Former rath with measured relief. SMR reports removal between 2001 and 2005.",
    },
    "RO041-044----": {
        "role": "secondary",
        "interior_diameter_m": [36, 35.7],
        "earthen_bank_width_m": [6.9, 8.8],
        "note": "Substantial circular bank on a bluff. No visible fosse.",
    },
    "RO041-128001-": {
        "role": "secondary",
        "interior_diameter_m": [32.4, 31.1],
        "fosse_top_width_m": [3.7, 3.9],
        "note": "Shallow ditch and slight surviving stretches of inner bank.",
    },
    "RO041-129----": {
        "role": "secondary",
        "interior_diameter_m": [36.8, 36.5],
        "fosse_top_width_m": [6.7, 9.2],
        "note": "Complete shallow fosse and slight southern bank. Later bank and drain cross the interior.",
    },
}


def fetch_layer(url, bounds):
    query = urlencode({
        "f": "json",
        "where": "1=1",
        "geometry": ",".join(map(str, bounds)),
        "geometryType": "esriGeometryEnvelope",
        "spatialRel": "esriSpatialRelIntersects",
        "inSR": 2157,
        "outSR": 2157,
        "outFields": "*",
    })
    with urlopen(f"{url}/query?{query}", timeout=20) as response:
        data = json.load(response)
    if "error" in data or data.get("exceededTransferLimit"):
        raise RuntimeError(f"Register response incomplete at {url}: {data.get('error', 'transfer limit')}")
    if data["spatialReference"]["wkid"] != 2157:
        raise RuntimeError(f"Unexpected register coordinate system at {url}")
    return data


def rmp_pages():
    if not RMP_FILE.is_file():
        with urlopen(RMP, timeout=30) as response:
            document = response.read()
        if not document.startswith(b"%PDF"):
            raise RuntimeError("Expected a PDF from the Roscommon RMP manual URL")
        RMP_FILE.write_bytes(document)
    pages = {}
    for number, page in enumerate(PdfReader(RMP_FILE).pages, start=1):
        for line in page.extract_text().splitlines():
            match = RMP_ENTRY.match(line)
            if match:
                sheet, site, sequence = [value.upper().replace("O", "0") if value else "" for value in match.groups()]
                record_id = f"RO{sheet}-{site}" + (sequence.zfill(3) if sequence else "")
                pages.setdefault(record_id, number)
    return pages


def write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds", nargs=4, type=int, metavar=("W", "S", "E", "N"), help="Optional rectangle in place of the five-tile pilot")
    parser.add_argument("--halo-m", type=int, default=100)
    args = parser.parse_args()
    rectangles = (
        [tuple(args.bounds)] if args.bounds
        else [(x, y, x + 2000, y + 2000) for x, y in PILOT_TILES]
    )
    west = min(tile[0] for tile in rectangles)
    south = min(tile[1] for tile in rectangles)
    east = max(tile[2] for tile in rectangles)
    north = max(tile[3] for tile in rectangles)
    margin = args.halo_m
    if west >= east or south >= north or margin < 0:
        parser.error("Use an ordered EPSG:2157 bounding box and a nonnegative halo")
    INPUTS.mkdir(exist_ok=True)
    query_bounds = (west - margin, south - margin, east + margin, north + margin)
    with ThreadPoolExecutor(max_workers=2) as pool:
        point_data, zone_data = pool.map(lambda url: fetch_layer(url, query_bounds), (POINTS, ZONES))
    pages = rmp_pages()
    zones = {item["attributes"]["ZONE_ID"]: item["geometry"] for item in zone_data["features"]}
    updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = []
    for item in point_data["features"]:
        raw = item["attributes"]
        record_id = raw["SMRS"]
        x, y = raw["ITM_E"], raw["ITM_N"]
        if not any(w - margin <= x <= e + margin and s - margin <= y <= n + margin for w, s, e, n in rectangles):
            continue
        source = raw["WEBSITE_LINK"] or f"{POINTS}/{raw['OBJECTID']}"
        rmp_page = pages.get(record_id.rstrip("-"))
        state = STATE.get(record_id)
        if state and state["role"] == "primary" and not rmp_page:
            raise ValueError(f"Expected a Roscommon RMP match for {record_id}")
        zone = zones.get(raw["ZONE_ID_1"])
        records.append({
            "id": record_id,
            "easting": x,
            "northing": y,
            "class": raw["MONUMENT_CLASS"],
            "description": raw["WEB_NOTES"],
            "townland": raw["TOWNLAND"],
            "source": source,
            "location_status": raw["LOCATION_STATUS"],
            "coordinate_precision_note": PRECISION,
            "rmp_page": rmp_page,
            "rmp_source": f"{RMP}#page={rmp_page}" if rmp_page else None,
            "control": state,
            "pilot_positive": args.bounds is None and record_id in PILOT_POSITIVES,
            "locator_zone": zone,
            "locator_zone_note": ZONE_MEANING if zone else None,
            "in_pilot_bounds": any(w <= x < e and s <= y < n for w, s, e, n in rectangles),
            "original_smr_properties": raw,
        })
    records.sort(key=lambda row: row["id"])
    write_json(INPUTS / "register_smr_raw.json", point_data)
    write_json(INPUTS / "register_smr_zones_raw.json", zone_data)
    write_json(INPUTS / "register.json", records)
    write_json(INPUTS / "register_query.json", {
        "retrieved_utc": updated,
        "crs": "EPSG:2157",
        "pilot_bounds": (west, south, east, north),
        "pilot_rectangles": rectangles,
        "query_bounds": query_bounds,
        "sources": [POINTS, ZONES, RMP],
        "point_count": len(records),
        "zone_count": len(zones),
    })
    controls = sum(row["pilot_positive"] for row in records)
    print(f"Saved {len(records)} SMR records with {controls} primary ringfort controls.")


if __name__ == "__main__":
    main()
