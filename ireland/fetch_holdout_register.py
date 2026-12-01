# /// script
# dependencies = ["pypdf"]
# ///
"""Prepare and freeze the independent holdout register from public records."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from fetch_register import INPUTS, POINTS, PRECISION, RMP, ZONES, ZONE_MEANING, fetch_layer, rmp_pages, write_json


HOLDOUT = INPUTS / "holdout"
SELECTION_BOUNDS = (571900, 769900, 584100, 786100)
POINT_SNAPSHOT = HOLDOUT / "selection_smr_points_raw.json"
ZONE_SNAPSHOT = HOLDOUT / "selection_smr_zones_raw.json"
GRADE = HOLDOUT / "selection_grade.json"
LABELS = HOLDOUT / "cohort_annotations.json"
NO_RELIEF = re.compile(
    r"\b(?:not (?:now |currently )?visible at ground level|no visible traces? (?:now )?survive"
    r"|(?:it|the (?:rath|site|monument)) (?:has been|was) (?:removed|levelled|destroyed))\b",
    re.I,
)
EARTHEN_RELIEF = re.compile(r"\b(?:earthen bank|earth and stone bank|scarp|grass-covered platform|round(?:ed)? fosse)\b", re.I)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rath_evidence(attributes):
    note = attributes["WEB_NOTES"] or ""
    return (
        attributes["MONUMENT_CLASS"] == "Ringfort - rath"
        and attributes["LOCATION_STATUS"] == "Located"
        and not NO_RELIEF.search(note)
        and bool(EARTHEN_RELIEF.search(note))
    )


def prepare(refresh):
    if refresh or not (POINT_SNAPSHOT.is_file() and ZONE_SNAPSHOT.is_file()):
        with ThreadPoolExecutor(max_workers=2) as pool:
            point_data, zone_data = pool.map(lambda url: fetch_layer(url, SELECTION_BOUNDS), (POINTS, ZONES))
        write_json(POINT_SNAPSHOT, point_data)
        write_json(ZONE_SNAPSHOT, zone_data)
        write_json(HOLDOUT / "selection_register_query.json", {
            "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_urls": [POINTS, ZONES],
            "crs": "EPSG:2157",
            "bounds_itm": SELECTION_BOUNDS,
        })
    else:
        point_data = read_json(POINT_SNAPSHOT)
    archive = rmp_pages()
    candidates = []
    for item in point_data["features"]:
        a = item["attributes"]
        candidates.append({
            "id": a["SMRS"], "class": a["MONUMENT_CLASS"],
            "easting": a["ITM_E"], "northing": a["ITM_N"],
            "extant_description": read_rath_evidence(a),
            "rmp_page": archive.get(a["SMRS"].rstrip("-")),
        })
    candidates.sort(key=lambda row: row["id"])
    write_json(GRADE, candidates)
    count = sum(row["extant_description"] for row in candidates)
    print(f"Provisionally screened {len(candidates)} SMR records. {count} are extant-rath leads for block selection.")


def inside(x, y, rectangles, pad=0):
    return any(w - pad <= x < e + pad and s - pad <= y < n + pad for w, s, e, n in rectangles)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    manifest_path = HOLDOUT / "terrain_manifest.json"
    coverage_path = HOLDOUT / "selection_coverage.json"
    manifest = read_json(manifest_path)
    coverage = read_json(coverage_path)
    if manifest["bounds_itm"] != coverage["bounds_itm"]:
        raise ValueError("The terrain manifest and coverage checks describe different blocks")
    rectangles = [tile["bounds_itm"] for tile in manifest["source_tiles"]]
    checks = {row["id"]: row for row in coverage["covered_control_checks"]}
    annotations = read_json(LABELS)
    archive = rmp_pages()
    point_data = read_json(POINT_SNAPSHOT)
    zone_data = read_json(ZONE_SNAPSHOT)
    zones = {item["attributes"]["ZONE_ID"]: item["geometry"] for item in zone_data["features"]}
    records = []
    for item in point_data["features"]:
        raw = item["attributes"]
        record_id = raw["SMRS"]
        x, y = raw["ITM_E"], raw["ITM_N"]
        if not inside(x, y, rectangles, 100):
            continue
        check = checks.get(record_id)
        eligible = bool(check and check["eligible"] and check["terrain_fraction"] >= 0.95)
        annotation = annotations.get(record_id)
        if eligible and raw["MONUMENT_CLASS"].startswith("Ringfort") and not annotation:
            raise ValueError(f"Record {record_id} has eligible coverage and needs annotation")
        zone = zones.get(raw["ZONE_ID_1"])
        rmp_page = archive.get(record_id.rstrip("-"))
        records.append({
            "id": record_id, "easting": x, "northing": y,
            "class": raw["MONUMENT_CLASS"], "description": raw["WEB_NOTES"],
            "townland": raw["TOWNLAND"], "source": raw["WEBSITE_LINK"] or f"{POINTS}/{raw['OBJECTID']}",
            "location_status": raw["LOCATION_STATUS"], "coordinate_precision_note": PRECISION,
            "rmp_page": rmp_page, "rmp_source": f"{RMP}#page={rmp_page}" if rmp_page else None,
            "control": annotation,
            "pilot_positive": bool(
                eligible and annotation and annotation["role"] == "primary"
                and raw["MONUMENT_CLASS"] == "Ringfort - rath"
            ),
            "in_pilot_bounds": inside(x, y, rectangles),
            "coverage_window_fraction": check["terrain_fraction"] if check else None,
            "coverage_eligible": eligible,
            "locator_zone": zone, "locator_zone_note": ZONE_MEANING if zone else None,
            "original_smr_properties": raw,
        })
    records.sort(key=lambda row: row["id"])
    for record_id in annotations:
        if not any(row["id"] == record_id for row in records):
            raise ValueError(f"Annotated record {record_id} is outside the registry halo")
    target = HOLDOUT / "register.json"
    write_json(target, records)
    write_json(HOLDOUT / "register_freeze.json", {
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coordinate_reference_system": "EPSG:2157",
        "bounds_itm": manifest["bounds_itm"],
        "sources": [POINTS, ZONES, RMP, manifest["coverage_service"]],
        "sha256": {path.name: digest(path) for path in (POINT_SNAPSHOT, ZONE_SNAPSHOT, LABELS, coverage_path, manifest_path, target)},
        "n_records": len(records),
        "n_positives": sum(row["pilot_positive"] for row in records),
    })
    count = sum(row["pilot_positive"] for row in records)
    print(f"Froze the holdout register with {len(records)} records and {count} covered relief controls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze"))
    parser.add_argument("--refresh", action="store_true", help="Refresh ArcGIS source snapshots during prepare")
    options = parser.parse_args()
    HOLDOUT.mkdir(exist_ok=True)
    if options.stage == "prepare":
        prepare(options.refresh)
    else:
        freeze()
