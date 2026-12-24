# Changelog

## 1.1.0 (24 December 2026)

- **Fixed:** more rain could lower the risk score. The five rainfall features now have a monotonic constraint, and a test checks it.
- **Added:** a test of active faults (GEM database) and slower-draining rain stores as predictors. Neither gave a useful gain. See section 4.6 of the Research page.
- **Added:** a script to extract modelled groundwater depth and soil moisture from Google Earth Engine. Not run yet.
- **Added:** a "Rebuild results" workflow, `research/data/README.md` with all sources and licences, and this changelog.
- **Changed:** Research page statements about results are now generated from the results files, or were checked against them.
- **Not yet updated:** the three case studies were scored with version 1.0. Running the "Rebuild results" workflow updates them.

## 1.0.0 (29 September 2026)

- First release.
