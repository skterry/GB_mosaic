"""Bulge color mosaic: six Roman filters in Aladin Lite on the Roman Research Nexus.

The processing behind mosaic_rgb_nexus.ipynb. Put this file in the same directory as the notebook, then:

    from rgb_mosaic_nexus import show_mosaic
    view = show_mosaic(balance="rainbow")

Nothing is regenerated. The six single-filter HiPS made by the mosaic_f*_all_detectors.ipynb notebooks are
loaded as separate Aladin Lite image layers. Each layer is drawn in one color, and the browser adds the layers
together. The HiPS are stored in S3 at HIPS_S3, which the Nexus does not mount. The kernel reads the tiles with
boto3 and passes them to the browser through a small web server behind the Nexus jupyter-server-proxy.

show_mosaic does four things:
  1. works out the starting cuts of each filter from its tiles (cached per kernel, so later calls are quick),
  2. starts the tile server (one per kernel, reused by later calls),
  3. uses pySIAF to work out the Roman GBTDS autumn-season footprints (optional),
  4. shows the viewer with show/hide, cut and stretch controls, and returns the view so it can be moved from Python.

After editing this file, restart the kernel (or importlib.reload the module) for the changes to take effect.
"""

import io
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import unquote, urlsplit

import boto3
import ipywidgets
import numpy as np
import requests
import traitlets
from astropy.io import fits
from botocore.config import Config
from botocore.exceptions import ClientError
from IPython.display import display

try:
    import anywidget
except ImportError:
    raise ImportError("anywidget is not installed in this kernel: run %pip install anywidget, "
                      "then restart the kernel") from None


# ---------------------------------------------------------------------------------------------------------------
# Defaults (each can be overridden with a show_mosaic keyword)
# ---------------------------------------------------------------------------------------------------------------

# Holds <filter>/hips for each filter (f062 ... f213)
HIPS_S3 = "s3://smdc-rom-com-ops/rrn-ops/skterry/bulge_tiles"

# Color balance: filter -> (red, green, blue) weight, bluest filter first. Each column is scaled
# so it sums to 1 over the filters, so a source with the mosaic's average color comes out white.
BALANCES = {
    # each filter its own hue, evenly spaced from blue to red (every channel blends 2-4 filters)
    "rainbow":    {"f062": (0, 0, 1), "f106": (0, 0.8, 1), "f129": (0, 1, 0.4),
                   "f158": (0.4, 1, 0), "f184": (1, 0.8, 0), "f213": (1, 0, 0)},
    # classic three-band view: neighboring filters summed in pairs
    "pairs":      {"f062": (0, 0, 1), "f106": (0, 0, 1), "f129": (0, 1, 0),
                   "f158": (0, 1, 0), "f184": (1, 0, 0), "f213": (1, 0, 0)},
    # hue set by log wavelength: F062 is far from the rest, so it carries most of blue
    "wavelength": {"f062": (0, 0, 1), "f106": (0, 1, 0.26), "f129": (0.38, 1, 0),
                   "f158": (1, 0.97, 0), "f184": (1, 0.47, 0), "f213": (1, 0, 0)},
    # F062 played down (faintest and most extincted); the five IR filters run blue to red
    "infrared":   {"f062": (0, 0, 0.3), "f106": (0, 0, 1), "f129": (0, 1, 1),
                   "f158": (0, 1, 0), "f184": (1, 1, 0), "f213": (1, 0, 0)},
}

TARGET = "268.150208 -29.1110"      # RA Dec in degrees

# Roman GBTDS footprints: the six autumn-season fields, 18 WFI detectors each, from pySIAF.
# Pointings and roll are the final_decision layout in 6Fields_display_footprints.ipynb.
GBTDS_FIELDS = {                    # name: (l, b) of the WFI_CEN reference point, Galactic degrees
    "GC": (-0.094883, -0.2213068),
    "F1": (-0.417948 - 0.15, -1.4),
    "F2": (-0.008974 - 0.15, -1.4),
    "F3": (0.400000 - 0.15, -1.4),
    "F4": (0.808974 - 0.15, -1.4),
    "": (1.217948 - 0.15, -1.4),
}
GBTDS_PA = 270.6                    # telescope position angle of the autumn season, degrees

CONTENT_TYPES = {".fits": "application/fits", ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}


# ---------------------------------------------------------------------------------------------------------------
# Reading the HiPS from S3
# ---------------------------------------------------------------------------------------------------------------

class S3HiPS:
    """The HiPS directories under one S3 prefix, e.g. s3://bucket/path/bulge_tiles."""

    def __init__(self, url):
        self.url = url
        self.bucket, _, self.prefix = url.removeprefix("s3://").strip("/").partition("/")
        # One client is enough (boto3 clients are thread-safe); the tile server reads many tiles at once
        self.client = boto3.client("s3", config=Config(max_pool_connections=64,
                                                       retries={"max_attempts": 5, "mode": "adaptive"}))

    def read(self, key):
        """Bytes of <url>/key, e.g. key = "f062/hips/properties", or None if there is no such object."""
        try:
            return self.client.get_object(Bucket=self.bucket, Key=f"{self.prefix}/{key}")["Body"].read()
        except ClientError as err:
            if err.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise

    def list_keys(self, sub):
        """Keys (relative to url) of every object under <url>/sub."""
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket,
                                                                      Prefix=f"{self.prefix}/{sub}")
        return [obj["Key"][len(self.prefix) + 1:] for page in pages for obj in page.get("Contents", [])]

    def properties(self, filt):
        """The HiPS properties file of one filter as a dict, or None if it is missing."""
        text = self.read(f"{filt}/hips/properties")
        if text is None:
            return None
        lines = text.decode().splitlines()
        return {k.strip(): v.strip()
                for k, v in (l.split("=", 1) for l in lines if "=" in l and not l.startswith("#"))}

    def tile_values(self, filt, order, n=None):
        """Pixel values of one filter's tiles at one HiPS order: all of them, or n tiles picked at random
        (the same ones each run)."""
        keys = sorted(k for k in self.list_keys(f"{filt}/hips/Norder{order}/") if k.endswith(".fits"))
        if n is not None:
            keys = [keys[i] for i in np.random.default_rng(0).choice(len(keys), min(n, len(keys)), replace=False)]
        with ThreadPoolExecutor(16) as pool:
            blobs = list(pool.map(self.read, keys))
        values = np.concatenate([fits.getdata(io.BytesIO(b)).ravel() for b in blobs])
        return values[np.isfinite(values)]   # pixels with no data are NaN


@lru_cache
def s3_hips(url=HIPS_S3):
    """One S3HiPS per prefix for the whole kernel."""
    return S3HiPS(url)


def read_all_properties(store, filters):
    """filter: properties dict, checking that every HiPS is complete."""
    properties = {}
    for filt in filters:
        # Hipsgen writes "properties" last, so its presence means a finished HiPS
        props = store.properties(filt)
        if props is None:
            raise FileNotFoundError(f"No {store.url}/{filt}/hips/properties: "
                                    "that HiPS is missing or incomplete in S3")
        properties[filt] = props
    return properties


# ---------------------------------------------------------------------------------------------------------------
# Colors and starting cuts
# ---------------------------------------------------------------------------------------------------------------

def balance_colors(weights):
    """filter: hex color of its layer, with each of red, green and blue summing to 1 over the filters."""
    m = np.array(list(weights.values()), float)
    m /= m.sum(axis=0)
    return {filt: "#" + "".join(f"{round(255 * v):02x}" for v in row) for filt, row in zip(weights, m)}


@lru_cache
def sky_and_mean(url, filt, max_order, n_sky_tiles, sky_percentile, mean_order):
    """(sky level, mosaic mean) of one filter. Cached: reading the tiles takes a while."""
    store = s3_hips(url)
    sky = np.percentile(store.tile_values(filt, max_order, n_sky_tiles), sky_percentile)
    mean = store.tile_values(filt, mean_order).mean()
    return float(sky), float(mean)


def starting_cuts(store, properties, sky_percentile=25, white=15, n_sky_tiles=20, mean_order=5):
    """filter: (min, max) cuts. The min cut of a filter is its sky level (sky_percentile of n_sky_tiles
    full-resolution tiles). The max cut is sky + white x (mosaic mean - sky), where the mean is taken over
    every tile at mean_order (low orders are averages of the deeper ones), so the mosaic as a whole comes
    out neutral in color. A smaller white gives a brighter image."""
    cuts = {}
    for filt, props in properties.items():
        sky, mean = sky_and_mean(store.url, filt, int(props["hips_order"]), n_sky_tiles, sky_percentile, mean_order)
        cuts[filt] = (sky, sky + white * (mean - sky))
        print(f"{filt}: sky {sky:.2f}, mosaic mean {mean:.2f}")
    return cuts


# ---------------------------------------------------------------------------------------------------------------
# Tile server
# ---------------------------------------------------------------------------------------------------------------
# The kernel runs on a Nexus server, not on the computer with the browser, so the browser cannot reach a server
# on the kernel's 127.0.0.1 directly, and it cannot read the S3 bucket either. This server fetches each tile from
# S3 when Aladin Lite asks for it, and the browser reaches it through the Nexus jupyter-server-proxy at
# <notebook base>/proxy/<port>/, as in nexus_hips.py. One server covers all six HiPS. It stops when the kernel does.

def make_handler(store):
    """A request handler that answers GET /<key> with the object <store.url>/<key>."""

    class S3TileHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"   # keeps connections open; every reply has a Content-Length

        def do_GET(self):
            key = unquote(urlsplit(self.path).path).lstrip("/")
            if not key or ".." in key.split("/"):
                self.send_error(404)
                return
            try:
                body = store.read(key)
            except Exception as err:        # S3 refused or failed: Aladin Lite treats it as a missing tile
                self.send_error(502, f"S3: {type(err).__name__}")
                return
            if body is None:                # outside the mosaic: Hipsgen made no tile there
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPES.get(os.path.splitext(key)[1], "text/plain"))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            # The tiles do not change, and the port is new each kernel, so the browser can keep them
            self.send_header("Cache-Control", "max-age=31536000, immutable")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return S3TileHandler


@lru_cache
def tile_server_port(url=HIPS_S3):
    """Port of the kernel's tile server for one S3 prefix, started on the first call."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s3_hips(url)))
    server.daemon_threads = True
    Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


def proxy_urls(port, filters, notebook_base=None):
    """filter: origin-relative HiPS URL through the jupyter-server-proxy (the widget makes them absolute)."""
    notebook_base = notebook_base or os.environ.get("JUPYTERHUB_SERVICE_PREFIX")
    if not notebook_base:
        raise RuntimeError("JUPYTERHUB_SERVICE_PREFIX is not set; pass notebook_base, e.g. /user/<name>/")
    base_url = f"{notebook_base.rstrip('/')}/proxy/{port}"
    return {filt: f"{base_url}/{filt}/hips" for filt in filters}


# ---------------------------------------------------------------------------------------------------------------
# GBTDS footprints
# ---------------------------------------------------------------------------------------------------------------

def gbtds_footprints(fields=None, pa=GBTDS_PA, color="white", line_width=0.5):
    """One dict per field (name, ra, dec, color, line_width, chips = 18 lists of [ra, dec] corners).

    As in 6Fields_display_footprints.ipynb: an attitude matrix puts the WFI_CEN reference point on the field
    center at roll pa, and the corners of each WFIxx_FULL aperture are taken from the ideal frame to the sky."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    try:
        import pysiaf
    except ImportError:
        raise ImportError("pysiaf is not installed in this kernel: run %pip install pysiaf, then restart the "
                          "kernel, or pass show_footprints=False") from None
    from pysiaf.utils.rotations import attitude_matrix

    roman_siaf = pysiaf.Siaf("roman")
    wfi_cen = roman_siaf["WFI_CEN"]
    detectors = [roman_siaf[f"WFI{sca:02d}_FULL"] for sca in range(1, 19)]

    footprints = []
    for name, (l, b) in (GBTDS_FIELDS if fields is None else fields).items():
        center = SkyCoord(l * u.deg, b * u.deg, frame="galactic").icrs
        attitude = attitude_matrix(wfi_cen.V2Ref, wfi_cen.V3Ref, center.ra.deg, center.dec.deg, pa)
        chips = []
        for aperture in detectors:
            aperture.set_attitude_matrix(attitude)
            x = [getattr(aperture, f"XIdlVert{k}") for k in range(1, 5)]
            y = [getattr(aperture, f"YIdlVert{k}") for k in range(1, 5)]
            ra, dec = aperture.idl_to_sky(np.array(x), np.array(y))
            chips.append([[float(r), float(d)] for r, d in zip(ra, dec)])
        footprints.append({"name": name, "ra": center.ra.deg, "dec": center.dec.deg, "color": color,
                           "line_width": line_width, "chips": chips})
        print(f"{name}: l {l:+.4f} b {b:+.4f} -> RA {center.ra.deg:.5f} Dec {center.dec.deg:+.5f}, "
              f"{len(chips)} detectors")
    return footprints


# ---------------------------------------------------------------------------------------------------------------
# Aladin Lite widget
# ---------------------------------------------------------------------------------------------------------------
# ipyaladin only has a base survey and one overlay, so this is a small widget of its own with one layer per
# channel. It loads the same Aladin Lite version as ipyaladin 0.6.0.

ESM = r"""
import A from "https://esm.sh/aladin-lite@3.6.5";

// One Aladin Lite image layer per channel: the first is the base layer, the others are
// drawn on top of it with additive blending, so the single-color images sum to one color image.
const layerName = (i) => (i === 0 ? "base" : `channel-${i}`);
const cmapName = (i) => `channel-${i}`;

function layerOptions(channel, i, stretch) {
  return {
    colormap: cmapName(i),
    stretch,
    minCut: channel.min_cut,
    maxCut: channel.max_cut,
    opacity: channel.visible ? 1 : 0,
    additive: i > 0,
  };
}

async function render({ model, el }) {
  await A.init;
  const div = document.createElement("div");
  div.style.width = "100%";
  div.style.height = `${model.get("height")}px`;
  el.appendChild(div);

  // The URLs from Python can be origin-relative (/user/<name>/proxy/<port>/...); Aladin Lite gets full URLs
  const makeHiPS = (channel, i) =>
    A.HiPS(new URL(channel.url, document.baseURI).href, { name: channel.name, imgFormat: "fits" });

  let channels = model.get("channels");
  const aladin = A.aladin(div, {
    survey: makeHiPS(channels[0], 0),
    target: model.get("target"),
    fov: model.get("fov"),
    cooFrame: "ICRS",
    backgroundColor: "rgb(0, 0, 0)",
    log: false,
    showCooGridControl: true,
  });
  // A colormap running from black to the channel color
  channels.forEach((c, i) => aladin.addColormap(cmapName(i), ["#000000", c.color]));

  // GBTDS footprints: one overlay of detector outlines (no labels or center marks). It is made once and
  // refilled, so the footprints can be changed from Python without adding layers.
  const footprintOverlay = A.graphicOverlay({ name: "GBTDS footprints" });
  aladin.addOverlay(footprintOverlay);
  const showFootprints = () => (model.get("show_footprints") ? footprintOverlay.show() : footprintOverlay.hide());
  const drawFootprints = () => {
    footprintOverlay.removeAll();
    model.get("footprints").forEach((field) =>
      field.chips.forEach((corners) =>
        footprintOverlay.add(A.polygon(corners, { color: field.color, lineWidth: field.line_width }))));
    showFootprints();
  };

  const loaded = {};
  aladin.on("layerChanged", (hips, layer, state) => {
    if (state === "ADDED") loaded[layer] = hips.url || hips.id;
    else delete loaded[layer];
    model.set("loaded", { ...loaded });
    model.save_changes();
  });

  let layers = [];
  const updateLayers = () => {
    channels = model.get("channels");
    layers.forEach((hips, i) => hips.setOptions(layerOptions(channels[i], i, model.get("stretch"))));
  };
  const addLayers = () => {
    channels = model.get("channels");
    layers = channels.map((c, i) => aladin.setOverlayImageLayer(makeHiPS(c, i), layerName(i)));
    // Options are set after the layer exists: an opacity of 0 passed to A.HiPS() is read as 1
    updateLayers();
  };
  const moveView = () => {
    aladin.gotoObject(model.get("target"));
    aladin.setFoV(model.get("fov"));
  };
  const onMessage = (msg) => {
    if (msg.event === "reload") addLayers();
  };

  addLayers();
  drawFootprints();
  model.on("change:channels", updateLayers);
  model.on("change:stretch", updateLayers);
  model.on("change:target", moveView);
  model.on("change:fov", moveView);
  model.on("msg:custom", onMessage);
  model.on("change:footprints", drawFootprints);
  model.on("change:show_footprints", showFootprints);
  return () => {
    model.off("change:channels", updateLayers);
    model.off("change:stretch", updateLayers);
    model.off("change:target", moveView);
    model.off("change:fov", moveView);
    model.off("msg:custom", onMessage);
    model.off("change:footprints", drawFootprints);
    model.off("change:show_footprints", showFootprints);
  };
}

export default { render };
"""


class RGBAladin(anywidget.AnyWidget):
    """Aladin Lite view with one single-color image layer per channel, added together."""

    _esm = ESM
    # One dict per channel: name, url, color, min_cut, max_cut, visible.
    # Assign a new list to change it; editing a dict in place is not sent to the browser.
    channels = traitlets.List().tag(sync=True)
    stretch = traitlets.Unicode("asinh").tag(sync=True)
    target = traitlets.Unicode().tag(sync=True)
    fov = traitlets.Float(1.0).tag(sync=True)
    height = traitlets.Int(700).tag(sync=True)
    loaded = traitlets.Dict().tag(sync=True)   # layer: HiPS URL, filled in by the browser
    # One dict per field: name, ra, dec, color, line_width, chips (lists of [ra, dec] corners).
    # Assign a new list to change it.
    footprints = traitlets.List().tag(sync=True)
    show_footprints = traitlets.Bool(True).tag(sync=True)

    def reload(self):
        """Add the layers again (if view.loaded is missing a layer or shows another survey)."""
        self.send({"event": "reload"})

    def current_cuts(self):
        """The cuts as they are now, in the form show_mosaic(cuts=...) takes."""
        return {c["name"].lower(): (round(c["min_cut"], 3), round(c["max_cut"], 3)) for c in self.channels}


def channel_controls(view):
    """Show/hide, min cut and max cut for each channel, plus the stretch and (if there are any) the footprints."""
    rows = []
    for i, channel in enumerate(view.channels):
        show = ipywidgets.Checkbox(value=channel["visible"], description=channel["name"], indent=False,
                                   layout={"width": "80px"})
        low = ipywidgets.FloatText(value=round(channel["min_cut"], 3), description="min", step=0.1,
                                   layout={"width": "180px"})
        high = ipywidgets.FloatLogSlider(value=channel["max_cut"], min=0, max=4.5, step=0.01, description="max",
                                         readout_format=".3g", layout={"width": "450px"})

        def update(_, i=i, show=show, low=low, high=high):
            channels = [dict(c) for c in view.channels]
            channels[i].update(visible=show.value, min_cut=low.value, max_cut=high.value)
            view.channels = channels

        for control in (show, low, high):
            control.observe(update, names="value")
        rows.append(ipywidgets.HBox([show, low, high]))
    stretch = ipywidgets.Dropdown(options=["asinh", "linear", "sqrt", "log", "pow2"], description="stretch",
                                  layout={"width": "180px"})
    ipywidgets.link((view, "stretch"), (stretch, "value"))
    bottom = [stretch]
    if view.footprints:
        show_fp = ipywidgets.Checkbox(description="GBTDS autumn footprints", indent=False)
        ipywidgets.link((view, "show_footprints"), (show_fp, "value"))
        bottom.append(show_fp)
    return ipywidgets.VBox([*rows, ipywidgets.HBox(bottom)])


# ---------------------------------------------------------------------------------------------------------------
# All of it at once
# ---------------------------------------------------------------------------------------------------------------

def show_mosaic(balance="rainbow", target=TARGET, fov=1.0, height=700, stretch="asinh", cuts=None,
                sky_percentile=25, white=15, n_sky_tiles=20, mean_order=5,
                show_footprints=True, fields=None, pa=GBTDS_PA, footprint_color="white", footprint_width=0.5,
                hips_s3=HIPS_S3, notebook_base=None):
    """Show the color mosaic in Aladin Lite with its controls, and return the view.

    balance          name in BALANCES, or a dict filter -> (red, green, blue) weight
    target, fov      starting center ("RA Dec" in degrees) and field of view (degrees)
    height           viewer height in pixels
    stretch          asinh, linear, sqrt, log or pow2
    cuts             filter: (min, max) to use instead of the starting cuts, e.g. {"f062": (1.15, 40)}
    sky_percentile, white, n_sky_tiles, mean_order   how the starting cuts are found (see starting_cuts)
    show_footprints  False skips pySIAF and the GBTDS overlay entirely
    fields, pa       GBTDS fields {name: (l, b)} and roll; default GBTDS_FIELDS and GBTDS_PA
    footprint_color, footprint_width   outline color and line width in screen pixels
    hips_s3          S3 prefix holding <filter>/hips
    notebook_base    None: taken from JUPYTERHUB_SERVICE_PREFIX, e.g. /user/<name>/

    Assign the result (view = show_mosaic(...)) so the viewer is not shown twice. Afterwards:
    view.target, view.fov, view.stretch, view.show_footprints move or change it; view.loaded lists the layers
    the browser has loaded; view.reload() adds them again; view.current_cuts() gives the cuts set with the sliders.
    """
    weights = BALANCES[balance] if isinstance(balance, str) else balance
    # filter: color of its layer. The first one is the base layer, the others are added on top.
    colors = balance_colors(weights)
    store = s3_hips(hips_s3)

    print("HiPS in", hips_s3)
    properties = read_all_properties(store, colors)
    for filt, props in properties.items():
        print(f"  {filt} {colors[filt]} {props['creator_did']} order {props['hips_order']} "
              f"{props['hips_tile_format']}")

    print("Starting cuts (the first call reads tiles from S3 and takes a minute or two)")
    all_cuts = starting_cuts(store, properties, sky_percentile, white, n_sky_tiles, mean_order)
    all_cuts.update(cuts or {})
    for filt, (low, high) in all_cuts.items():
        print(f"  {filt}: cuts {low:.3g} .. {high:.3g}")

    port = tile_server_port(hips_s3)
    # Checked from the kernel itself; the browser goes through the proxy instead
    status = {filt: requests.get(f"http://127.0.0.1:{port}/{filt}/hips/properties", timeout=10).status_code
              for filt in colors}
    print(f"Tile server on port {port}: " + ", ".join(f"{f} {s}" for f, s in status.items()))
    hips_urls = proxy_urls(port, colors, notebook_base)

    footprints = []
    if show_footprints:
        print("GBTDS autumn footprints")
        footprints = gbtds_footprints(fields, pa, footprint_color, footprint_width)

    view = RGBAladin(
        channels=[
            {"name": filt.upper(), "url": hips_urls[filt], "color": color,
             "min_cut": all_cuts[filt][0], "max_cut": all_cuts[filt][1], "visible": True}
            for filt, color in colors.items()
        ],
        stretch=stretch, target=target, fov=fov, height=height, footprints=footprints,
    )
    display(ipywidgets.VBox([channel_controls(view), view]))
    return view
