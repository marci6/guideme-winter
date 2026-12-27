# guideme-winter

Cloud-free winter imagery for the Guideme app: XYZ tiles
`{z}/{x}/{y}.webp` (zoom 8-14) and `meta.json`, served by GitHub Pages
from the `gh-pages` branch.

Every 2 days `.github/workflows/winter.yml` runs `scripts/winter_tiles.py`
on the public Sentinel-2 L2A collection on AWS (Earth Search). For each
pixel it keeps the newest pass of the last 20 days that was clear (scene
classification, SWIR snow/cloud test, cloud shadow against other clear
days), with a colour stretch for snow. Where every pass of those 20 days
was cloudy, older passes back to 40 days fill in. The `gh-pages` branch is replaced
on each run, so old tiles don't pile up.

Contains modified Copernicus Sentinel data (ESA).
