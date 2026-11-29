<!-- public -->
# lidar-archaeology

Screening open lidar for undocumented ancient sites. Three regions tried. No new site found. Candidate coordinates are not published.

## Mexico

INEGI 5 m elevation tiles. Only 9,140 of 26,333 tiles are real lidar; the rest are photogrammetry and can't show mounds. Pilots in southern Tamaulipas and the Huasteca. The method works in open farmland: it ranks the Tres Zapotes mound group first of 28. The best Huasteca mound groups fall inside the area of INAH's 1978–82 Huaxteca survey, so they're probably already recorded. Dropped, and the downloaded tiles deleted.

## Ohio: Hopewell rings

Ring detector (`scripts/ohio_rings.py`) on USGS 1 m lidar, read straight from the public bucket. It finds Hopeton, High Bank and both Newark great circles. Central Ohio scan: 71 of 128 tiles, about 1,900 rings. A pond filter was added after the first reviews. 36 top hits reviewed: all farm ponds, stream channels, wetland basins, farmsteads or construction. Not continued.

## England: Roman roads

Straight-ridge detector (`scripts/roman_detect.py`) on Environment Agency 1 m DTM, run along hypothetical segments from the Itiner-e road dataset. Finds Ackling Dyke as the strongest line in its test box. 8 segments searched, about 50 km. Every hit was a hedge bank, field boundary, drain or stream bank.

Known weaknesses: OpenStreetMap misses most hedges, so the modern-feature mask lets them through. "Hypothetical" segments are short gap-fillers, often through towns or quarries.

A short follow-up ran the same detector on a few Itiner-e segments in France (IGN LiDAR HD), with Bavay as the control. It wasn't written up, and its candidate chips are left out.

## Ideas not tried

- Mask hedges with the surface model (DSM minus DTM)
- Spain with the full Itiner-e file
- Ireland, where the monument register is public, so novelty can be checked up front

## Layout

`scripts/` holds download, detection, ranking and image-chip code. Elevation tiles, caches, scan outputs and ranked candidate lists are left out. `DATA.md` and `data-manifest.csv` list them with size and SHA-256.

Status: parked.

Worked on with AI tools. Nothing has been checked on the ground.

## License

Code: MIT. Text: CC BY 4.0. Lidar data stays under its provider's terms.
