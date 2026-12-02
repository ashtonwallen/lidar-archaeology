# /// script
# dependencies = ["pypdf"]
# ///
"""Collect the public SMR and locator zones for a selected discovery block."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import urlopen

from fetch_register import INPUTS, POINTS, PRECISION, ZONES, ZONE_MEANING, fetch_layer, write_json


DISCOVERY = INPUTS / "discovery"


def fetch_zones(bounds):
    params = {
        "f": "geojson",
        "where": "1=1",
        "geometry": ",".join(map(str, bounds)),
        "geometryType": "esriGeometryEnvelope",
        "spatialRel": "esriSpatialRelIntersects",
        "inSR": 2157,
        "outSR": 2157,
        "returnGeometry": "true",
        "outFields": "*",
    }
    with urlopen(f"{ZONES}/query?{urlencode(params)}", timeout=20) as response:
        layer = json.load(response)
    if "error" in layer or layer.get("exceededTransferLimit") or len(layer.get("features", [])) >= 2000:
        raise RuntimeError(f"NMS locator-zone query incomplete: {layer.get('error', 'transfer limit')}")
    if layer.get("type") != "FeatureCollection" or layer.get("crs", {}).get("properties", {}).get("name") != "EPSG:2157":
        raise RuntimeError("Expected the official locator-zone collection in EPSG:2157")
    return layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds", nargs=4, metavar=("W", "S", "E", "N"), type=int, required=True)
    parser.add_argument("--halo-m", type=int, default=200)
    args = parser.parse_args()
    west, south, east, north = args.bounds
    halo = args.halo_m
    if west >= east or south >= north or halo < 150:
        parser.error("Provide ordered EPSG:2157 bounds and a halo of at least 150 m")
    envelope = (west - halo, south - halo, east + halo, north + halo)
    with ThreadPoolExecutor(max_workers=2) as pool:
        points_future = pool.submit(fetch_layer, POINTS, envelope)
        zones_future = pool.submit(fetch_zones, envelope)
        points_data = points_future.result()
        zones_data = zones_future.result()

    records = []
    record_ids = defaultdict(list)
    for feature in points_data["features"]:
        row = feature["attributes"]
        record_id = row["SMRS"]
        zone_id = row["ZONE_ID_1"]
        x, y = row["ITM_E"], row["ITM_N"]
        if zone_id:
            record_ids[zone_id].append(record_id)
        records.append({
            "id": record_id,
            "easting": x,
            "northing": y,
            "class": row["MONUMENT_CLASS"],
            "description": row["WEB_NOTES"],
            "townland": row["TOWNLAND"],
            "source": row["WEBSITE_LINK"] or f"{POINTS}/{row['OBJECTID']}",
            "location_status": row["LOCATION_STATUS"],
            "coordinate_precision_note": PRECISION,
            "zone_id": zone_id,
            "in_search_bounds": west <= x < east and south <= y < north,
            "original_smr_properties": row,
        })
    records.sort(key=lambda row: row["id"])
    zones = []
    for feature in zones_data["features"]:
        original = feature["properties"]
        zone_id = original["ZONE_ID"]
        if not zone_id or feature["geometry"]["type"] not in {"Polygon", "MultiPolygon"}:
            raise ValueError("An official zone did not have the expected ID and polygon geometry")
        zones.append({
            "type": "Feature",
            "properties": {
                "id": zone_id,
                "monument_ids": sorted(record_ids[zone_id]),
                "meaning": ZONE_MEANING,
                "source": f"{ZONES}/{original['OBJECTID']}",
                "original_smr_zone_properties": original,
            },
            "geometry": feature["geometry"],
        })
    zones.sort(key=lambda feature: feature["properties"]["id"])

    DISCOVERY.mkdir(parents=True, exist_ok=True)
    points_path = DISCOVERY / "register_smr_raw.json"
    zones_path = DISCOVERY / "register_smr_zones_raw.json"
    write_json(points_path, points_data)
    write_json(zones_path, zones_data)
    write_json(DISCOVERY / "register.json", records)
    write_json(DISCOVERY / "zones.geojson", {
        "type": "FeatureCollection",
        "coordinate_reference_system": "EPSG:2157",
        "crs": zones_data["crs"],
        "features": zones,
    })
    write_json(DISCOVERY / "register_query.json", {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "crs": "EPSG:2157",
        "search_bounds_itm": args.bounds,
        "query_bounds_itm": envelope,
        "halo_m": halo,
        "source_urls": [POINTS, ZONES],
        "point_count": len(records),
        "zone_count": len(zones),
        "zone_without_center_in_snapshot_count": sum(not feature["properties"]["monument_ids"] for feature in zones),
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (points_path, zones_path)},
    })
    print(f"Saved {len(records)} SMR points and {len(zones)} complete locator zones.")


if __name__ == "__main__":
    main()
