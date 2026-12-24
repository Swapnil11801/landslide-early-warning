# Changelog

## 1.1.0 (24 December 2026)

- **Fixed:** more rain could lower the risk score. The five rainfall features now have a monotonic constraint, and a test checks it.
- **Fixed:** 12 landslides had corrupt elevation data (for example 14 km of relief within 2 km). They and their controls are left out, and the app now warns about such tiles.
- **Added:** the app shows a note when an input is higher than in 99% of the training data.
- **Added:** repeated spatial cross-validation (20 random splits) and results by region.
- **Added:** a test of active faults (GEM database) and slower-draining rain stores as predictors. Neither gave a useful gain. See section 4.6 of the Research page.
- **Added:** a test of modelled water-table depth (GLOBGM) and soil moisture (ERA5-Land), with the Earth Engine script and Colab notebook that extract them. Neither gave a useful gain.
- **Added:** a "Rebuild results" workflow, `research/data/README.md` with all sources and licences, and this changelog.
- **Changed:** Research page statements about results are now generated from the results files, or were checked against them.
- **Updated:** the three case studies. Wayanad ranks higher than in 1.0 (97th percentile, was 92nd), Petrópolis slightly lower (87th, was 89th), and Atami is unchanged at the top.

## 1.0.0 (29 September 2026)

- First release.
