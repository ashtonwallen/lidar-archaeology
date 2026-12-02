<!-- public -->
# lidar-archaeology

Searches of public lidar and satellite imagery for unrecorded archaeological sites. The detectors recovered some known sites. The reviewed shortlists yielded no new leads. Candidate coordinates are withheld.

| Region | Target | Status |
|---|---|---|
| Mexico | Mound groups in southern Tamaulipas and the Huasteca | The best candidates are in an area INAH already surveyed. |
| Ohio | Hopewell ring earthworks | All 36 top candidates were modern or natural features. |
| England | Roman roads along gaps in the Itiner-e map | Every candidate was a hedge, field boundary, drain, or stream bank. |
| Southern Amazon | Geometry in recent forest clearings | Sentinel‑2 resolved two published ditch traces. A 124-chip pilot reviewed 21 spots and yielded zero leads. [Methods and results](amazon/RESEARCH_STATUS.txt) |
| County Roscommon | Earthen ringforts | All seven strict detections on the 15.49 km² discovery block matched recorded raths. The search is parked. [Discovery pass](ireland/DISCOVERY_FINDINGS.txt) · [Detector comparison](ireland/HOLDOUT_FINDINGS.txt) |

## Mexico

Of INEGI's 26,333 elevation tiles at 5 m resolution, 9,140 come from lidar. The photogrammetry tiles can't resolve mounds. Trial searches in open farmland ranked the known Tres Zapotes mound group first out of 28. The best Huasteca candidates fall within INAH's 1978–82 survey area and are probably already recorded. The downloaded tiles were deleted.

## Ohio: Hopewell earthworks

The [ring detector](scripts/ohio_rings.py) reads USGS 1 m lidar from the public bucket. It found Hopeton, High Bank, and both great circles at Newark. A scan of 71 of 128 central Ohio tiles flagged about 1,900 rings. The top 36 were farm ponds, stream channels, wetlands, farmsteads, or construction sites. The first reviews led to a filter for ponds.

## England: Roman roads

The [straight-ridge detector](scripts/roman_detect.py) searches the Environment Agency's 1 m terrain model along hypothetical segments in Itiner-e. It ranked Ackling Dyke first in the test area. The eight hypothetical segments covered about 50 km. Every hit was a hedge bank, field boundary, drain, or stream bank.

The modern-feature filter misses most hedges because OpenStreetMap has little hedge coverage. The hypothetical stretches are often short gaps in towns or quarries.

A separate trial used IGN LiDAR HD on a few Itiner-e segments in France, with the Roman town of Bavay as the test site. The trial was never written up, and the candidate images are omitted.

## Next steps

- Filter hedges by comparing surface height with ground height.
- Try the full Itiner-e dataset in Spain.
- In Ireland, check candidates against the public national monument record before reviewing imagery.

## Code and data

[`scripts/`](scripts/) downloads tiles, runs the detectors, ranks candidates, and crops images for review. [`DATA.md`](DATA.md) and [`data-manifest.csv`](data-manifest.csv) list omitted tiles, caches, outputs, and candidate lists with their sizes and SHA-256 hashes.

The findings are based on imagery and still need field checks. AI tools helped with the work.

## License

Code is MIT. Text is CC BY 4.0. Lidar data stays under its provider's terms.
