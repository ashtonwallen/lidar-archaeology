# Sentinel‑2 visibility at published Acre geoglyphs

The feasibility test passed. The published Fazenda Atlântica square and one Fazenda Colorada U-shaped ditch are recognizable on the unmarked Sentinel‑2 views and show repeatable line contrast on their mapped traces. The results support a restricted search of recent clearings. They give no estimate of detection rates on the frontier.

## Controls

Seven known sites provided 14 mapped traces. Site coordinates were checked against the field literature, survey catalogue, and published maps. Some literature points label a site complex and are hundreds of metres from an individual ditch. The fixed traces come from James Q. Jacobs’s published KML and carry unknown alignment error. No trace was fitted to Sentinel‑2. The most important reference photographs are Figure 1D–E in Watling et al. and Figures S1, S2, and S4 in Kalliola et al. [Watling et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5338430/) · [Kalliola et al. 2024](https://doi.org/10.1590/1809-4392202203511) · [Coordinate catalogue, version 2](https://doi.org/10.23729/da98421d-d65d-4045-bc93-344a0837cc93) · [Jacobs’s published KML](https://www.jqjacobs.net/amazon/amazon_geoglyphs.kml)

| Site | Result |
| --- | --- |
| Fazenda Atlântica | The square appears in 2024 and 2026. It is narrow and dark in 20 m B8A and recognizable in the 10 m NDVI panels. The smaller circle had a repeatable fragmentary response with weak discovery-season evidence. |
| Fazenda Colorada | One U-shaped ditch appears in 10 m NDVI in 2024 and 2026. The adjacent U, square, and circle did not meet the combined repeatability and completeness criteria. The circle’s current setting includes woody cover. |
| JK | A 207 m partial nested-square segment passes the numerical test in B8A. The mapped segment provides limited evidence for the complete square. |
| Dois Círculos | One circle passes the B3 multiyear-difference numerical test. The trace was less secure than the two annual-composite examples. |
| Jacó Sá | Portions of the square and circle have contrast. Neither repeats with enough continuity across the held-out seasons. |
| Severino Calazans | The road-interrupted square has weak and inconsistent contrast. |
| Tequinho | Portions of the interrupted nested squares have contrast. The trace fails the held-out completeness criterion. |

## Image and trace tests

- Used Earth Engine harmonized Level-2A surface reflectance. In each of 2021 and 2023–2026, median-composited June 1 through September 30 after Cloud Score+ `cs_cdf ≥ 0.60` and Sentinel‑2 scene-class masking. Excluded pixels with fewer than three clear observations. The tested farm traces had adequate clear observations. [Sentinel‑2 SR](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) · [Cloud Score+](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED)
- Kept blue, green, red, broad NIR, and NDVI on a 10 m grid. Kept narrow NIR B8A, SWIR B11 and B12, and B8A/B11 NDMI on a 20 m grid. Compared both flanks with each fixed mapped trace. The flanks were 20 m from the trace for 10 m imagery and 30 m away for 20 m imagery. The results indicate detectable surface contrast. The ditch profiles themselves are below the effective resolution, especially in SWIR.
- Selected the strongest band and sign based on 2021, 2023, and 2025. Evaluated that choice against 2024 and 2026. Repeated selection independently for every shifted copy of the trace. The difference screen selected on 2025 minus 2021 and checked 2026 minus 2023. Shifted templates used local land with similar 2026 NDVI. Neighboring shifts overlap, so the resulting percentiles are empirical rankings.
- The Fazenda Atlântica square gave two-sided contrast across 11 of 12 sectors in 2024 and 10 of 12 in 2026 for B8A. It outranked 130 of 131 eligible shifted squares. The Fazenda Colorada U gave coherent NDVI contrast across 11 of 12 and 8 of 12 sectors and outranked all 93 eligible shifted U-shapes. Visual comparison used original pixel grids and matched mapped traces.

## Planet access and the 2026 estimate

The saved Earth Engine login could read public collections. Access to `projects/planet-nicfi/assets/basemaps/americas` and the tested legacy asset variants failed with asset unavailable or caller unauthorized. No historical tiles were recovered. Planet’s Tropical Forest Observatory documents current access to the historical archives. [Planet’s Earth Engine access documentation](https://docs.planet.com/platform/integrations/google-earth-engine/tfo-gee/)

Pärssinen et al. published the 20,000-plus estimate in *Nature* on July 29, 2026. It extrapolates from observations of a sampled southwestern Amazon region. The public supplement includes a coordinate table and states that discoveries on Indigenous territories are omitted from it. Parts of Lábrea and Boca do Acre were already included in the study’s survey areas. [Pärssinen et al. 2026](https://doi.org/10.1038/s41586-026-10835-7)
