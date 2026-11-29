<!-- public -->
# lidar-archaeology

Screening open lidar data for ancient sites that haven't been recorded, in three regions. No new site has been found, and candidate coordinates aren't published. The project is on hold.

| Region | Target | Status |
|---|---|---|
| Mexico | Mound groups in southern Tamaulipas and the Huasteca | Dropped. The best groups fall inside an area INAH already surveyed |
| Ohio | Hopewell ring earthworks | Not continued. All 36 top hits were modern or natural features |
| England | Roman roads along gaps in the Itiner-e map | Not continued. Every hit was a hedge, field boundary, drain or stream bank |

## Mexico

Used INEGI's 5 m elevation tiles, but only 9,140 of the 26,333 tiles come from real lidar. The rest are photogrammetry, which can't show mounds. Ran pilots in southern Tamaulipas and the Huasteca. In open farmland the method works and ranks the Tres Zapotes mound group first out of 28. The best mound groups in the Huasteca fall inside the area INAH surveyed in 1978–82, so they've probably been recorded already. The downloaded tiles were deleted.

## Ohio: Hopewell earthworks

The ring detector (`scripts/ohio_rings.py`) runs on USGS 1 m lidar, read straight from the public bucket. It finds the Hopeton and High Bank earthworks and both great circles at Newark. A scan of 71 of 128 tiles in central Ohio turned up about 1,900 rings, and a pond filter was added after the first reviews. The top 36 hits were all farm ponds, stream channels, wetlands, farmsteads or construction sites.

## England: Roman roads

The straight-ridge detector (`scripts/roman_detect.py`) runs on the Environment Agency's 1 m terrain model, along road segments that the Itiner-e dataset marks as hypothetical. In its test area, Ackling Dyke comes out as the strongest line. Across 8 segments, about 50 km in all, every hit was a hedge bank, field boundary, drain or stream bank.

There are two known weaknesses. OpenStreetMap is missing most hedges, so the filter for modern features lets them through. And the hypothetical segments tend to be short gaps between known stretches, often running through towns or quarries.

The same detector was also tried on a few Itiner-e segments in France using IGN LiDAR HD, with the Roman town of Bavay as the known test site. That run wasn't written up, and its candidate images aren't included.

## Next steps

- Removing hedges using the surface model (surface height minus ground height)
- Spain, using the full Itiner-e dataset
- Ireland, where the national monument record is public, so a hit can be checked against known sites before spending time on it

## Layout

`scripts/` has the code for downloading, detecting, ranking and cutting image chips. The elevation tiles, caches, scan outputs and ranked candidate lists aren't in the repo, and `DATA.md` and `data-manifest.csv` list them with their sizes and SHA-256 hashes.

Nothing has been checked on the ground. Worked on with AI tools.

## License

Code is MIT. Text is CC BY 4.0. Lidar data stays under its provider's terms.
