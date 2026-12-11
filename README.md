# Roman Galactic Bulge color mosaic

Six-filter color view of the Roman Galactic Bulge mosaic in Aladin Lite, with optional GBTDS
field footprints for the autumn and spring seasons (each with its own checkbox).

Runs on the **Roman Research Nexus** only: the HiPS tiles are in the non-public S3 bucket
`s3://roman-science/rges-pit/mosaic/bulge_tiles` (`HIPS_DIR` in `rgb_mosaic_nexus.py`), read with boto3.

## Usage

Run the notebook `mosaic_rgb_nexus.ipynb`:

Color balance options: `rainbow`, `pairs`, `wavelength`, `infrared`. Other options: `help(show_mosaic)`.

Requires `boto3`, `astropy`, `ipywidgets`, `anywidget`, and `pysiaf` (for the GBTDS footprint overlay).
