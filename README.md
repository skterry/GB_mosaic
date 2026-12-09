# Roman Galactic Bulge color mosaic

Six-filter color view of the Roman Galactic Bulge mosaic in Aladin Lite, with optional GBTDS
field footprints.

Runs on the **Roman Research Nexus** only: the HiPS tiles are in a non-public S3 bucket that the Nexus can read.

## Usage

Run the notebook `mosaic_rgb_nexus.ipynb`:

Color balance options: `rainbow`, `pairs`, `wavelength`, `infrared`. Other options: `help(show_mosaic)`.

Requires `boto3`, `astropy`, `ipywidgets`, `anywidget`, and `pysiaf` (for the GBTDS footprint overlay).
