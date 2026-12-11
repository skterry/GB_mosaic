# Roman Galactic Bulge color mosaic

Six-filter color view of the Roman Galactic Bulge mosaic in Aladin Lite, with optional GBTDS
field footprints for the autumn and spring seasons (each with its own checkbox).

Runs on the **Roman Research Nexus** only: the HiPS tiles are in `/mnt/roman-science/rges-pit/mosaic/bulge_tiles/`
(`HIPS_DIR` in `rgb_mosaic_nexus.py`).

## Usage

Run the notebook `mosaic_rgb_nexus.ipynb`:

Color balance options: `rainbow`, `pairs`, `wavelength`, `infrared`. Other options: `help(show_mosaic)`.

Requires `astropy`, `ipywidgets`, `anywidget`, and `pysiaf` (for the GBTDS footprint overlay).
