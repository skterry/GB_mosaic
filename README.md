# Roman Galactic Bulge color mosaic

Six-filter color view of the Roman Galactic Bulge mosaic in Aladin Lite, with optional GBTDS
field footprints.

Runs on the **Roman Research Nexus** only: the HiPS tiles are in a non-public S3 bucket that the Nexus can read.

## Usage

Put `rgb_mosaic_nexus.py` next to `mosaic_rgb_nexus.ipynb` and run the notebook:

```python
from rgb_mosaic_nexus import show_mosaic

view = show_mosaic(balance="rainbow", target="268.150208 -29.1110", fov=1.0)
```

Color balances: `rainbow`, `pairs`, `wavelength`, `infrared`. Other options: `help(show_mosaic)`.

Requires `boto3`, `astropy`, `ipywidgets`, `anywidget`, and `pysiaf` (for the GBTDS footprint overlay).
