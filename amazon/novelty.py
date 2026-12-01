# /// script
# dependencies = ["pypdf", "shapely"]
# ///
"""Compare a private shortlist with published points and mapped site geometry."""

import argparse
import csv
import json
import math
import re
import subprocess
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree

from pypdf import PdfReader
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.geometry.base import BaseGeometry

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs" / "novelty_private"
DEFAULT_OUTPUT = ROOT / "out" / "novelty_private" / "lookup.json"
ACTA = "https://doi.org/10.23729/da98421d-d65d-4045-bc93-344a0837cc93"
NATURE = "https://doi.org/10.1038/s41586-026-10835-7"
JACOBS = "https://www.jqjacobs.net/archaeology/geoglyph.html"
IPHAN = "https://geoserver.iphan.gov.br/geoserver/SICG/ows"
ACTA_ROW = re.compile(r"^\s*(\d+)\s+(.+?)\s+(-\d+(?:\.\d+)?)\s+(-\d+(?:\.\d+)?)\s*$")
KML_NS = {"k": "http://www.opengis.net/kml/2.2"}
WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
METRES_PER_DEGREE = 111_195


@dataclass(frozen=True)
class Reference:
    source: str
    label: str
    geometry: BaseGeometry
    note: str = ""


def acta_points(path):
    rows = {}
    for page in PdfReader(path).pages:
        for line in page.extract_text().splitlines():
            match = ACTA_ROW.fullmatch(line)
            if match:
                number, label, longitude, latitude = match.groups()
                # The printed heading reverses the ordinate labels.
                x, y = float(longitude), float(latitude)
                if number in rows or not (-76 <= x <= -60 and -15 <= y <= -5):
                    raise ValueError(f"Invalid Acta catalog row {number}")
                rows[number] = Reference("Acta Amazonica 2024", label, Point(x, y), f"Catalog row {number}")
    if set(map(int, rows)) != set(range(1, 1280)):
        raise ValueError("Expected Acta catalog rows 1 through 1279")
    return list(rows.values())


def nature_points(path):
    with zipfile.ZipFile(path) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    table = document.find(".//w:tbl", WORD_NS)
    rows = []
    for row in table.findall("w:tr", WORD_NS):
        cells = [
            "".join(text.text or "" for text in cell.findall(".//w:t", WORD_NS)).strip()
            for cell in row.findall("w:tc", WORD_NS)
        ]
        if cells[:3] == ["No", "oS", "oW"]:
            continue
        number, latitude, longitude, label, aquiry, _, accuracy = cells
        x, y = float(longitude), float(latitude)
        if not (-76 <= x <= -60 and -15 <= y <= -4) or aquiry not in {"y", "n"}:
            raise ValueError(f"Invalid Nature lidar catalog row {number}")
        note = f"Supplementary Table 2 row {number}. Aquiry {aquiry}. Mapping accuracy code {accuracy}. Coordinates rounded to 0.001 degree."
        rows.append(Reference("Nature 2026", label, Point(x, y), note))
    if len(rows) != 406:
        raise ValueError("Expected 406 rows in Nature Supplementary Table 2")
    return rows


def kml_placemarks(node, folders=()):
    for child in node:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "Placemark":
            yield folders, child
        elif tag in {"Document", "Folder"}:
            name = child.findtext("k:name", default="", namespaces=KML_NS)
            yield from kml_placemarks(child, (*folders, name))


def kml_coordinates(node):
    return [tuple(map(float, vertex.split(",")[:2])) for vertex in node.text.split()]


def jacobs_features(path):
    references = []
    for folders, placemark in kml_placemarks(ElementTree.parse(path).getroot()):
        label = placemark.findtext("k:name", default="", namespaces=KML_NS)
        category = " / ".join(folders[1:])
        if {"geoglyphs", "mound sites", "mound villages"}.intersection(folders):
            for node in placemark.findall(".//k:Point/k:coordinates", KML_NS):
                references.append(Reference("Jacobs points", label, Point(kml_coordinates(node)[0]), category))
        if "outlines" not in folders:
            continue
        for node in placemark.findall(".//k:LineString/k:coordinates", KML_NS):
            points = kml_coordinates(node)
            if len(set(points)) < 2:
                continue
            geometry = LineString(points)
            if len(points) >= 4 and math.dist(points[0], points[-1]) < 0.00002:
                polygon = Polygon(points)
                if polygon.is_valid and polygon.area > 0:
                    geometry = polygon
            references.append(Reference("Jacobs outlines", label, geometry, category))
        for node in placemark.findall(".//k:Polygon/k:outerBoundaryIs/k:LinearRing/k:coordinates", KML_NS):
            polygon = Polygon(kml_coordinates(node))
            if polygon.is_valid and polygon.area > 0:
                references.append(Reference("Jacobs outlines", label, polygon, category))
    return references


def registry_tile(layer, tile):
    # Quarter-degree tiles keep exact shortlist locations in local files.
    bounds = (
        tile[0] / 4 - 0.02,
        tile[1] / 4 - 0.02,
        (tile[0] + 1) / 4 + 0.02,
        (tile[1] + 1) / 4 + 0.02,
    )
    query = urlencode({
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetFeature",
        "typeName": f"SICG:{layer}",
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "bbox": ",".join(f"{number:.4f}" for number in bounds) + ",EPSG:4326",
        "maxFeatures": 1000,
    })
    source = {"sitios": "IPHAN points", "sitios_pol": "IPHAN polygons"}[layer]
    try:
        # Windows curl uses the system certificate store.
        response = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--proto", "=https", "--retry", "1",
             "--max-time", "25", f"{IPHAN}?{query}"],
            check=True, capture_output=True, timeout=58,
        )
        payload = json.loads(response.stdout)
        features = payload["features"]
        references = {}
        for item in features:
            if item["geometry"] is None:
                continue
            details = item["properties"]
            key = item["id"]
            label = details.get("identificacao_bem") or key
            code = details.get("codigo_iphan") or details.get("co_iphan") or key
            geometry = shape(item["geometry"])
            if not geometry.is_empty:
                references[key] = Reference(source, label, geometry, f"Registry code {code}")
        total = payload.get("totalFeatures", "unknown")
        limited = len(features) >= 1000 or isinstance(total, int) and total > len(features)
        status = {
            "source": source, "tile": tile, "fetched": len(features),
            "status": "truncated" if limited else "ok",
        }
        return status, references
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        detail = exc.stderr.decode("utf-8", "replace").strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else type(exc).__name__
        return {"source": source, "tile": tile, "status": "unavailable", "error": detail}, {}


def local_distance(longitude, latitude, geometry, limit):
    east_scale = METRES_PER_DEGREE * math.cos(math.radians(latitude))
    west, south, east, north = geometry.bounds
    if (
        longitude < west - limit / east_scale or longitude > east + limit / east_scale
        or latitude < south - limit / METRES_PER_DEGREE or latitude > north + limit / METRES_PER_DEGREE
    ):
        return math.inf
    shifted = scale(geometry, xfact=east_scale, yfact=METRES_PER_DEGREE, origin=(longitude, latitude))
    return shifted.distance(Point(longitude, latitude))


def compare(candidate, references, radius):
    groups = {}
    for reference in references:
        distance = local_distance(candidate["longitude"], candidate["latitude"], reference.geometry, radius)
        if distance <= radius:
            groups.setdefault(reference.source, []).append((distance, reference))
    return {
        source: [
            {"label": ref.label, "distance_m": round(distance, 1), "geometry": ref.geometry.geom_type,
             "note": ref.note}
            for distance, ref in sorted(matches, key=lambda match: match[0])[:3]
        ]
        for source, matches in sorted(groups.items())
    }


def read_candidates(path, selected):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        x_column = "longitude" if "longitude" in fields else "lon"
        y_column = "latitude" if "latitude" in fields else "lat"
        if not {x_column, y_column} <= fields:
            raise ValueError("Candidate CSV must have longitude/latitude or lon/lat columns")
        candidates = []
        for row_number, row in enumerate(reader, 1):
            label = row.get("rank") or row.get("id") or str(row_number)
            if selected and label not in selected:
                continue
            x, y = float(row[x_column]), float(row[y_column])
            if not (-78 <= x <= -48 and -23 <= y <= 2):
                raise ValueError(f"Candidate row {row_number} is outside the expected Amazon coordinate range")
            candidate = {"id": label, "longitude": x, "latitude": y}
            if row.get("radius_m"):
                candidate["radius_m"] = float(row["radius_m"])
            candidates.append(candidate)
    if not candidates or selected and {row["id"] for row in candidates} != selected:
        raise ValueError("No matching candidates or a requested rank/ID was missing")
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shortlist", type=Path, help="Local CSV containing shortlisted points")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--ranks", nargs="+", help="Select these exact survivor ranks or IDs")
    selection.add_argument("--all-survivors", action="store_true", help="Every row is already an image review survivor")
    parser.add_argument("--live-iphan", action="store_true", help="Check the official WFS for screened survivors")
    parser.add_argument("--radius-m", type=float, default=1000, help="Report nearby records within this distance")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not 0 < args.radius_m <= 2000:
        parser.error("--radius-m must be between 0 and 2000")
    candidates = read_candidates(args.shortlist, set(args.ranks or ()))
    references = [
        *acta_points(INPUTS / "amazon_earthworks_acta_2024.pdf"),
        *nature_points(INPUTS / "amazon_earthworks_nature_2026.docx"),
        *jacobs_features(INPUTS / "amazon_geoglyphs_jacobs.kml"),
    ]
    status = []
    if args.live_iphan:
        tiles = {(math.floor(c["longitude"] * 4), math.floor(c["latitude"] * 4)) for c in candidates}
        tasks = [(layer, tile) for tile in sorted(tiles) for layer in ("sitios", "sitios_pol")]
        registry = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for sample, rows in pool.map(lambda task: registry_tile(*task), tasks):
                status.append(sample)
                registry.update(rows)
        references.extend(registry.values())
    counts = Counter(ref.source for ref in references)
    result = {
        "radius_m": args.radius_m,
        "source_urls": {"Acta Amazonica 2024": ACTA, "Nature 2026": NATURE, "Jacobs": JACOBS, "IPHAN": IPHAN},
        "records_loaded": dict(counts),
        "registry_status": status,
        "candidates": [
            {**candidate, "matches": compare(candidate, references, args.radius_m)}
            for candidate in candidates
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Checked {len(candidates)} locations against {sum(counts.values())} records. Local results written.")
    if any(sample["status"] != "ok" for sample in status):
        print("Some official-registry tiles were incomplete. See registry_status in the local result.")


if __name__ == "__main__":
    main()
