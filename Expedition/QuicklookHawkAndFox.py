# =============================================================================
# Fox + HAWK + Nikon + Flight Track Synchronized Animation
# =============================================================================
# Reads all sessions from Fox, AisaHAWK and Nikon cameras, finds temporal
# overlaps between Fox and HAWK, then renders a scrolling animation with:
#   - Left upper panel:   FOX strip (dark-subtracted) with sliding red line
#   - Left lower panel: HAWK strip (dark-subtracted + radiometric cal) with red line
#   - Right upper panel:  Temporally matching Nikon fisheye image
#   - Right lower panel: Map with flight track and current position
# =============================================================================

import os
import re
import argparse
import sys
import xml.etree.ElementTree as ET
import rawpy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from datetime import datetime, date, timedelta
import spectral.io.envi as envi
# Navigation
import netCDF4 as nc
import rasterio
import owslib.wms
from PIL import Image
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.crs import CRS
from rasterio.io import MemoryFile
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from scipy.ndimage import rotate as ndimage_rotate

# =============================================================================
# PARAMETERS  –  adjust here, do not touch the rest
# =============================================================================

_parser = argparse.ArgumentParser()
_parser.add_argument(
    "base_dir",
    nargs="?",
    default=r"D:/Expedition/Flight_data/01_Flights/COMPEX_20260319_RF04"
)
_args = _parser.parse_args()
BASE_DIR = Path(_args.base_dir)

if not BASE_DIR.exists():
    print(f"ERROR: BASE_DIR does not exist: {BASE_DIR}")
    sys.exit(1)
print(f"BASE_DIR: {BASE_DIR}")

# --- Paths ---
# BASE_DIR = Path(r"D:/Expedition/Flight_data/01_Flights/COMPEX_20260324_RF05")
FOX_DIR = BASE_DIR / "Fox"
HAWK_DIR = BASE_DIR / "AisaHAWK"
NIKON_DIR = BASE_DIR / "Nikon"
NAV_DIR = BASE_DIR / "gps_ins"

HAWK_CAL_DIR = Path(r"D:/Expedition/Flight_data/02_Calibrations/AisaHAWK/Radiometric_files_withfilter")

OUTPUT_DIR = Path(r"D:/Expedition/Flight_data/Quicklooks/animation")

# GPS offset correction: HAWK GPS is 18s ahead of FOX UTC
HAWK_GPS_OFFSET_SEC = 18.0

# --- Dark current lines (last N lines of each raw file) ---
FOX_DARK_LINES = 250   # reduce if sessions have fewer lines
HAWK_DARK_LINES = 250   # reduce if sessions have fewer lines

# --- Scrolling window width (number of lines shown at once per camera) ---
WINDOW_SIZE = 1000  # max lines visible in Fox / HAWK strip at one time

# --- Wavelength to display (nm) – closest available band is selected ---
FOX_TARGET_WL_NM = 650.0    # FOX NIR band
HAWK_TARGET_WL_NM = 1200.0   # HAWK SWIR-1 band

# --- Animation ---
ANIMATION_FPS = 5    # frames per second
ANIMATION_STEP_LINES = 50    # how many lines the red marker advances per frame
ANIMATION_DPI = 150
SHOW_ANIMATION = False    # set to True to display live in notebook (may be slow), False to just save
SAVE_GIF = False
SAVE_MP4 = True  # requires ffmpeg
USE_GEOTIFF = False  # if False, will fetch MODIS image from NASA GIBS (requires internet)

# --- Read chunk size for ENVI (lines per read call) ---
CHUNK_SIZE = 200

# --- Map / Navigation ---
# NAV_FILE = Path(r"D:/Expedition/Flight_data/01_Flights/COMPEX_20260319_RF04/Navigation/COMPEX_P5_GPS_INS_20260319_RF04.nc")
GEOTIFF_FILE = Path(r"D:/GIT/Data_Acquisition/doc/Expedition/images/snapshot-2026-03-16T00_00_00Z_north.tif")
AIRCRAFT_FILE = Path(r"D:/GIT/Data_Acquisition/doc/Expedition/images/P5_drawing.png")
AIRCRAFT_ZOOM = 0.02
# --- Map minimum extent (metres in NorthPolarStereo) ---
MAP_MIN_EXTENT_M = 300_000

# automatic map download from NASA GIBS (requires internet connection, may fail if server is busy)
# Extract flight date from BASE_DIR name: COMPEX_YYYYMMDD_... → YYYY-MM-DD
_date_match = re.search(r"(\d{4})(\d{2})(\d{2})", BASE_DIR.name)
if not _date_match:
    raise ValueError(f"Cannot extract date from BASE_DIR name: {BASE_DIR.name}")
MODIS_DATE = f"{_date_match.group(1)}-{_date_match.group(2)}-{_date_match.group(3)}"
print(f"Flight date extracted from path: {MODIS_DATE}")
# Padding in degrees around the flight track bounding box for the WMS request
MODIS_PADDING_DEG = 10.0

# auto-detect single NetCDF file (*.nc) in NAV_DIR
_nav_candidates = sorted(
    p for p in NAV_DIR.glob("*.nc")
    if not p.name.startswith("._")  # Mac/Hidden-Müll rausfiltern
)
if not _nav_candidates:
    raise FileNotFoundError(f"No .nc navigation file found in {NAV_DIR}")
if len(_nav_candidates) > 1:
    print("WARNING: multiple .nc files found, using first:")
    for c in _nav_candidates:
        print(f"  {c.name}")
NAV_FILE = _nav_candidates[0]
print(f"Using navigation file: {NAV_FILE}")

# =============================================================================
# HELPER: ENVI header parser
# =============================================================================

def parse_envi_hdr(hdr_path: Path) -> dict:
    """Parse an ENVI .hdr file into a Python dictionary."""
    hdr_dict = {}
    current_key = None
    current_value_lines = []
    with open(hdr_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.lower() == "envi" or line == "" or line.startswith(";"):
                continue
            if current_key and "}" not in line and "{" not in line and "=" not in line:
                current_value_lines.append(line.strip(",").strip())
                continue
            if current_key and current_value_lines:
                hdr_dict[current_key] = current_value_lines
                current_key = None
                current_value_lines = []
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip().lower()
                value = value.strip()
                if "{" in value and "}" not in value:
                    current_key = key
                    inner = value.replace("{", "").strip().strip(",")
                    if inner:
                        current_value_lines.append(inner)
                elif "{" in value and "}" in value:
                    inner = value.replace("{", "").replace("}", "").strip()
                    hdr_dict[key] = [v.strip() for v in inner.split(",") if v.strip()]
                else:
                    hdr_dict[key] = value
    if current_key and current_value_lines:
        hdr_dict[current_key] = current_value_lines
    return hdr_dict


def parse_utc_time(raw_str: str) -> datetime:
    """
    Parse UTC time strings in both formats found in headers:
      Fox  : "HH:MM:SS.fff"                (from correct_utc output)
      HAWK : "UTC TIME: HH:MM:SS.fff"      (raw HDR field)
    Returns datetime on dummy date 2000-01-01.
    """
    s = raw_str.strip().replace("UTC TIME:", "").strip()
    for fmt in ("%H:%M:%S.%f", "%H:%M:%S"):
        try:
            t = datetime.strptime(s, fmt)
            return datetime.combine(date(2000, 1, 1), t.time())
        except ValueError:
            continue
    raise ValueError(f"Cannot parse UTC time: '{raw_str}'")


def extract_wavelengths(hdr_meta: dict) -> np.ndarray:
    """Extract wavelength array (nm) from parsed ENVI header dict."""
    wl_raw = hdr_meta.get("wavelength", [])
    if not wl_raw:
        return np.array([], dtype=np.float64)
    return np.array([float(w) for w in wl_raw], dtype=np.float64)


def line_to_datetime(t_start: datetime, t_stop: datetime,
                     line_idx: int, n_lines: int,
                     fps: float = None) -> datetime:
    """UTC time for a given science line index.
    Uses fps if available, otherwise falls back to linear interpolation."""
    if fps and fps > 0:
        return t_start + timedelta(seconds=line_idx / fps)
    if n_lines <= 1:
        return t_start
    frac = line_idx / (n_lines - 1)
    return t_start + frac * (t_stop - t_start)


def datetime_to_line(t_start: datetime, t_stop: datetime,
                     dt: datetime, n_lines: int,
                     fps: float = None) -> float:
    """Inverse: map a datetime to a fractional line index.
    Uses fps if available, otherwise falls back to linear interpolation."""
    if fps and fps > 0:
        return float(np.clip((dt - t_start).total_seconds() * fps, 0, n_lines - 1))
    total = (t_stop - t_start).total_seconds()
    if total <= 0:
        return 0.0
    frac = (dt - t_start).total_seconds() / total
    return float(np.clip(frac * (n_lines - 1), 0, n_lines - 1))


# =============================================================================
# FOX: discover sessions and load metadata
# =============================================================================

def discover_session_folders(root_dir: Path) -> list:
    """Return sorted sub-directories that contain a 'capture' sub-folder."""
    return sorted(p for p in root_dir.iterdir()
                  if p.is_dir() and (p / "capture").is_dir())


def load_fox_sessions(fox_dir: Path, dark_lines: int) -> list:
    """Load all FOX sessions: open ENVI images, compute dark, extract UTC."""
    sessions = []
    for sf in discover_session_folders(fox_dir):
        cap = sf / "capture"
        hdr_files = sorted(cap.glob("*.hdr"))
        raw_files = sorted(cap.glob("*.raw"))
        if not hdr_files or not raw_files:
            print(f"[FOX] Skipping {sf.name}: missing HDR or RAW")
            continue

        hdr_path = hdr_files[0]
        raw_path = raw_files[0]
        hdr_meta = parse_envi_hdr(hdr_path)

        try:
            img = envi.open(str(hdr_path), str(raw_path))
        except Exception as e:
            print(f"[FOX] Cannot open {sf.name}: {e}")
            continue

        n_lines = img.nrows
        n_science = n_lines - dark_lines
        if n_science <= 0:
            print(f"[FOX] {sf.name}: not enough lines for dark ({n_lines} total, {dark_lines} dark)")
            continue

        # dark current: last dark_lines rows, mean over lines → shape (ncols, nbands)
        dark_data = img.read_subregion((n_science, n_lines),
                                       (0, img.ncols)).astype(np.float32)
        dark_per_sample = dark_data.mean(axis=0)  # (ncols, nbands)

        # UTC time from HDR  – Fox uses "start time" / "stop time"
        raw_start = hdr_meta.get("start time", "")
        raw_stop = hdr_meta.get("stop time", "")
        # correct_utc strips "UTC TIME: " prefix and subtracts offset (0 here)
        try:
            t_start = parse_utc_time(raw_start)
            t_stop = parse_utc_time(raw_stop)
        except ValueError as e:
            print(f"[FOX] {sf.name}: cannot parse times ({e}), skipping")
            continue

        wl = extract_wavelengths(hdr_meta)

        sessions.append({
            "camera": "FOX",
            "session": sf.name,
            "session_dir": sf,
            "img": img,
            "hdr_meta": hdr_meta,
            "n_lines": n_lines,
            "n_science": n_science,
            "n_samples": img.ncols,
            "n_bands": img.nbands,
            "dark_per_sample": dark_per_sample,
            "t_start": t_start,
            "t_stop": t_stop,
            "wavelengths": wl,
            "tint_ms": float(hdr_meta.get("tint", 1.0)),
            "fps": float(hdr_meta.get("fps", 0.0)),
        })
        print(f"[FOX] {sf.name} | science={n_science} | "
              f"{t_start.time()} → {t_stop.time()}")

    return sessions


# =============================================================================
# HAWK: discover sessions and load metadata
# =============================================================================

def parse_session_xml(session_folder: Path) -> dict:
    """Parse the metadata XML file inside /metadata/."""
    meta_dir = session_folder / "metadata"
    xml_files = list(meta_dir.glob("*.xml"))
    if not xml_files:
        return {}
    tree = ET.parse(xml_files[0])
    root = tree.getroot()
    meta = {}
    for key_elem in root.iter("key"):
        field = key_elem.get("field", "").strip()
        value = (key_elem.text or "").strip()
        if field:
            meta[field] = value
    return meta


def load_hawk_sessions(hawk_dir: Path, dark_lines: int) -> list:
    """Load all HAWK sessions: open ENVI images, compute dark, extract UTC."""
    sessions = []
    for sf in discover_session_folders(hawk_dir):
        cap = sf / "capture"
        hdr_files = sorted(cap.glob("*.hdr"))
        raw_files = sorted(cap.glob("*.raw"))
        if not hdr_files or not raw_files:
            print(f"[HAWK] Skipping {sf.name}: missing HDR or RAW")
            continue

        hdr_path = hdr_files[0]
        raw_path = raw_files[0]
        hdr_meta = parse_envi_hdr(hdr_path)
        xml_meta = parse_session_xml(sf)

        try:
            img = envi.open(str(hdr_path), str(raw_path))
        except Exception as e:
            print(f"[HAWK] Cannot open {sf.name}: {e}")
            continue

        n_lines = img.nrows
        n_science = n_lines - dark_lines
        if n_science <= 0:
            print(f"[HAWK] {sf.name}: not enough lines ({n_lines} total, {dark_lines} dark)")
            continue

        # dark current
        dark_data = img.read_subregion((n_science, n_lines),
                                       (0, img.ncols)).astype(np.float64)
        dark_per_sample = dark_data.mean(axis=0).astype(np.float32)  # (ncols, nbands)

        # UTC time from HAWK HDR: "GPS Start Time" / "GPS Stop Time"
        # stored as "UTC TIME: HH:MM:SS.fff"
        raw_start = hdr_meta.get("gps start time", "")
        raw_stop = hdr_meta.get("gps stop time", "")
        
        try:
            t_start = parse_utc_time(raw_start) - timedelta(seconds=HAWK_GPS_OFFSET_SEC)
            t_stop = parse_utc_time(raw_stop) - timedelta(seconds=HAWK_GPS_OFFSET_SEC)
        except ValueError as e:
            print(f"[HAWK] {sf.name}: cannot parse GPS times ({e}), skipping")
            continue

        tint_ms = float(xml_meta.get("integration time", 1.0))
        wl = extract_wavelengths(hdr_meta)

        sessions.append({
            "camera": "HAWK",
            "session": sf.name,
            "session_dir": sf,
            "img": img,
            "hdr_meta": hdr_meta,
            "xml_meta": xml_meta,
            "n_lines": n_lines,
            "n_science": n_science,
            "n_samples": img.ncols,
            "n_bands": img.nbands,
            "dark_per_sample": dark_per_sample,
            "t_start": t_start,
            "t_stop": t_stop,
            "wavelengths": wl,
            "tint_ms": tint_ms,
            "fps": float(hdr_meta.get("fps", 0.0)),
        })
        print(f"[HAWK] {sf.name} | science={n_science} | "
              f"{t_start.time()} → {t_stop.time()}")

    return sessions


# =============================================================================
# HAWK: load radiometric calibration (with filter)
# =============================================================================

def load_radiometric_cal(cal_dir: Path) -> tuple:
    """
    Load Radiometric_1x1.cal + .hdr.
    Returns cal_coeffs (samples, bands) float32 and parsed hdr dict.
    """
    hdr_path = cal_dir / "Radiometric_1x1.hdr"
    cal_path = cal_dir / "Radiometric_1x1.cal"
    cal_hdr = parse_envi_hdr(hdr_path)
    n_samples = int(cal_hdr.get("samples", 384))
    n_bands = int(cal_hdr.get("bands", 288))
    raw = np.fromfile(str(cal_path), dtype=np.float32)
    # BIL layout: (lines=1, bands, samples)
    cal_bil = raw.reshape(1, n_bands, n_samples)
    # transpose to (samples, bands)
    cal_coeffs = cal_bil[0, :, :].T.astype(np.float32)
    return cal_coeffs, cal_hdr


# =============================================================================
# NIKON: discover and parse filenames
# =============================================================================

def load_nikon_images(nikon_dir: Path) -> list:
    """
    Scan Nikon dir for .nef files matching pattern:
      YYYYMMDD_HHMMSS[.fff]_IMG_####.nef
    Returns list of dicts with 'path', 'dt', 'fname'.
    """
    pattern = re.compile(
        r"^(?P<date>\d{8})_(?P<hms>\d{6})(?P<frac>\.\d+)?_IMG_\d+\.nef$",
        re.IGNORECASE
    )
    images = []
    for fname in sorted(os.listdir(nikon_dir)):
        m = pattern.match(fname)
        if not m:
            continue
        dstr = m.group("date")
        tstr = m.group("hms")
        frac = m.group("frac") or ".000"
        dt = datetime.strptime(dstr + tstr + frac[1:4], "%Y%m%d%H%M%S%f")
        images.append({
            "path": nikon_dir / fname,
            "dt": dt,
            "fname": fname,
        })
    print(f"[Nikon] Found {len(images)} images")
    if images:
        print(f"  First: {images[0]['fname']}  {images[0]['dt']}")
        print(f"  Last : {images[-1]['fname']}  {images[-1]['dt']}")
    return images


# =============================================================================
# Strip extraction: read one band from a line range, dark-subtract,
# optionally apply radiometric calibration
# =============================================================================

def extract_strip(record: dict,
                  band_idx: int,
                  line_start: int,
                  line_end: int,
                  cal_coeffs: np.ndarray = None) -> np.ndarray:
    """
    Read lines [line_start, line_end) for a single band.
    Applies dark subtraction (and optional radiometric cal for HAWK).
    Returns array shape (n_samples, n_lines_requested) float32,
    suitable for imshow with extent=[line_start, line_end, n_samples, 0].
    """
    img = record["img"]
    dark_ps = record["dark_per_sample"]   # (ncols, nbands)
    tint_ms = record["tint_ms"]
    n_samples = record["n_samples"]
    line_start = max(0, line_start)
    line_end = min(line_end, record["n_science"])
    n_out = line_end - line_start

    strip = np.empty((n_samples, n_out), dtype=np.float32)

    for cs in range(line_start, line_end, CHUNK_SIZE):
        ce = min(cs + CHUNK_SIZE, line_end)
        local_s = cs - line_start
        local_e = ce - line_start
        chunk = img.read_subregion((cs, ce),
                                   (0, n_samples)).astype(np.float32)
        dc = chunk - dark_ps[np.newaxis, :, :]
        np.clip(dc, 0, None, out=dc)

        if cal_coeffs is not None:
            # radiance = (DN_dc * cal_coeffs) / tint_ms
            band_slice = dc[:, :, band_idx] * cal_coeffs[np.newaxis, :, band_idx] / tint_ms
        else:
            band_slice = dc[:, :, band_idx]

        strip[:, local_s:local_e] = band_slice.T

    return strip


# =============================================================================
# Find temporal overlaps between FOX and HAWK sessions
# =============================================================================

def find_overlapping_pairs(fox_sessions: list, hawk_sessions: list) -> list:
    """
    Return list of (fox_rec, hawk_rec, t_overlap_start, t_overlap_end)
    for all session pairs that share a common UTC window.
    """
    pairs = []
    for f in fox_sessions:
        for h in hawk_sessions:
            t_s = max(f["t_start"], h["t_start"])
            t_e = min(f["t_stop"], h["t_stop"])
            if t_s < t_e:
                pairs.append((f, h, t_s, t_e))
                print(f"[Overlap] FOX {f['session']} ↔ HAWK {h['session']} | "
                      f"{t_s.time()} → {t_e.time()} "
                      f"({(t_e - t_s).total_seconds():.1f} s)")
    return pairs


# =============================================================================
# Nikon helper: find closest image to a datetime
# =============================================================================

def find_closest_nikon(nikon_images: list, query_dt: datetime):
    """
    Return the Nikon image dict whose timestamp (time-only, dummy date) is
    closest to query_dt (also time-only, dummy date 2000-01-01).
    Returns None if list is empty.
    """
    if not nikon_images:
        return None
    q = datetime.combine(date(2000, 1, 1), query_dt.time())
    best = min(nikon_images,
               key=lambda ni: abs((datetime.combine(date(2000, 1, 1),
                                                    ni["dt"].time()) - q)
                                  .total_seconds()))
    return best

# =============================================================================
# NAVIGATION: load GPS/INS data from NetCDF
# =============================================================================

def load_navigation(nav_file: Path) -> dict:
    """
    Load lat, lon, alt, heading, pitch, gs and time from NetCDF file.
    Returns dict with numpy arrays and a pandas DatetimeIndex for time.
    """
    ds = nc.Dataset(str(nav_file))
    raw_time = ds.variables["time"][:]
    # NetCDF time units e.g. "seconds since 1970-01-01"
    time_units = ds.variables["time"].units
    dts = nc.num2date(raw_time, units=time_units)
    # Convert to pandas Timestamp (dummy date 2000-01-01, keep time only)
    time_dummy = np.array([
        datetime.combine(date(2000, 1, 1),
                         datetime(d.year, d.month, d.day,
                                  d.hour, d.minute, d.second,
                                  min(d.microsecond, 999999)).time())
        for d in dts
    ])
    nav_out = {
        "time": time_dummy,
        "lat": np.array(ds.variables["lat"][:]),
        "lon": np.array(ds.variables["lon"][:]),
        "alt": np.array(ds.variables["alt"][:]),
        "heading": np.array(ds.variables["heading"][:]),
        "pitch": np.array(ds.variables["pitch"][:]),
        "gs": np.array(ds.variables["gs"][:]),
    }
    # Remove NaN positions to avoid Shapely warnings
    valid = np.isfinite(nav_out["lat"]) & np.isfinite(nav_out["lon"])
    for k in nav_out:
        nav_out[k] = nav_out[k][valid]
    return nav_out

# =============================================================================
# Load GeoTIFF or fetch MODIS image from NASA GIBS, reproject to NorthPolarStereo,
# =============================================================================
def load_geotiff(geotiff_file: Path) -> tuple:
    """
    Load a GeoTIFF, reproject to NorthPolarStereo, replace black with white.
    Returns (img_data HxWx3 uint8, img_extent tuple, bounds).
    """
    target_crs = CRS.from_proj4(ccrs.NorthPolarStereo(central_longitude=10).proj4_init)
    with rasterio.open(str(geotiff_file)) as src:
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds)
        kwargs = src.meta.copy()
        kwargs.update({"crs": target_crs, "transform": transform,
                       "width": width, "height": height})
        with MemoryFile() as memfile:
            with memfile.open(**kwargs) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        resampling=Resampling.bilinear,
                    )
            with memfile.open() as dst:
                data = dst.read()
                bounds = dst.bounds
    ix = data.sum(axis=0) == 0
    data[:, ix] = 255
    img_data = data.transpose(1, 2, 0)
    img_extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    return img_data, img_extent, bounds

def fetch_modis_image(nav: dict, date_str: str, padding_deg: float = 3.0) -> tuple:
    """
    Download VIIRS/MODIS TrueColor from NASA GIBS, save to disk,
    reproject to NorthPolarStereo via rasterio (same as load_geotiff),
    replace black pixels with white.
    Returns (img_data HxWx3 uint8, img_extent tuple) in NorthPolarStereo metres.
    """
    lon_min = float(nav["lon"].min()) - padding_deg
    lon_max = float(nav["lon"].max()) + padding_deg
    lat_min = float(nav["lat"].min()) - padding_deg
    lat_max = float(nav["lat"].max()) + padding_deg
    lon_min = max(lon_min, -180.0)
    lon_max = min(lon_max, 180.0)
    lat_min = max(lat_min, -90.0)
    lat_max = min(lat_max, 90.0)

    bbox = (lon_min, lat_min, lon_max, lat_max)
    print(f" WMS bbox: lon=[{lon_min:.2f}, {lon_max:.2f}] lat=[{lat_min:.2f}, {lat_max:.2f}]")

    wms = owslib.wms.WebMapService(
        "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?",
        version="1.1.1")
    
    tmp_png = OUTPUT_DIR / f"modis_{date_str}_tmp.png"
    tmp_tiff = OUTPUT_DIR / f"modis_{date_str}_tmp_geo.tif"

    img_data = None
    for layer in [
        "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
        "VIIRS_SNPP_CorrectedReflectance_TrueColor",
        "MODIS_Aqua_CorrectedReflectance_TrueColor",
        "MODIS_Terra_CorrectedReflectance_TrueColor",
    ]:
        print(f" Trying layer: {layer} …")
        response = wms.getmap(
            layers=[layer],
            srs="EPSG:4326",
            bbox=bbox,
            size=(2048, 1024),
            time=date_str,
            format="image/png",
            transparent=False,
        )
        # Save raw PNG to disk
        with open(str(tmp_png), "wb") as f:
            f.write(response.read())

        # Quick check: open with PIL, skip if all white
        _chk = np.array(Image.open(str(tmp_png)).convert("RGB"), dtype=np.uint8)
        if _chk.min() == 255:
            print("  → empty (all white), skipping")
            continue
        unique_count = len(np.unique(_chk.reshape(-1, 3), axis=0))
        print(f"  → OK: shape={_chk.shape} unique_colors={unique_count}")
        img_data = _chk
        break

    if img_data is None:
        print(" WARNING: all layers empty, using blank")
        img_data = np.full((1024, 2048, 3), 200, dtype=np.uint8)

    # Write PNG as georeferenced GeoTIFF (EPSG:4326) so rasterio can reproject it
    src_crs = CRS.from_epsg(4326)
    h, w = img_data.shape[:2]
    # Pixel size in degrees
    src_transform = rasterio.transform.from_bounds(
        lon_min, lat_min, lon_max, lat_max, w, h)

    with rasterio.open(
        str(tmp_tiff), "w",
        driver="GTiff",
        height=h, width=w,
        count=3,
        dtype=np.uint8,
        crs=src_crs,
        transform=src_transform,
    ) as dst:
        for i in range(3):
            dst.write(img_data[:, :, i], i + 1)

    print(f" GeoTIFF written → {tmp_tiff}")

    # Reproject to NorthPolarStereo — identical to load_geotiff
    target_crs = CRS.from_proj4(ccrs.NorthPolarStereo(central_longitude=10).proj4_init)
    with rasterio.open(str(tmp_tiff)) as src:
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds)
        kwargs = src.meta.copy()
        kwargs.update({"crs": target_crs, "transform": transform,
                       "width": width, "height": height})
        with MemoryFile() as memfile:
            with memfile.open(**kwargs) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        resampling=Resampling.bilinear,
                    )
            with memfile.open() as dst:
                data = dst.read()
                bounds = dst.bounds

    # Replace black (no-data) pixels with white
    ix = data.sum(axis=0) == 0
    data[:, ix] = 255
    out_img = data.transpose(1, 2, 0)  # HxWx3
    img_extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)

    print(f" Reprojected shape: {out_img.shape}  extent (m): {img_extent}")
    return out_img, img_extent

def load_aircraft_image(aircraft_file: Path) -> np.ndarray:
    """
    Load aircraft PNG, convert to RGBA, make white pixels transparent.
    Returns float32 RGBA array.
    """
    img = mpimg.imread(str(aircraft_file)).astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0
    if img.shape[2] == 3:
        alpha = np.ones((*img.shape[:2], 1), dtype=np.float32)
        img = np.concatenate([img, alpha], axis=2)
    white = (img[..., 0] > 0.85) & (img[..., 1] > 0.85) & (img[..., 2] > 0.85)
    img[white, 3] = 0.0
    return np.clip(img, 0.0, 1.0)


def rotate_aircraft(img_rgba: np.ndarray, angle: float) -> np.ndarray:
    """Rotate aircraft RGBA image by angle degrees."""
    r = ndimage_rotate(img_rgba, angle, reshape=True, mode="constant", cval=0.0)
    return np.clip(r, 0.0, 1.0)


def get_map_north_angle(lon: float, lat: float,
                        map_proj, data_proj, delta: float = 0.01) -> float:
    """Compute the rotation offset between geographic north and map north."""
    p1 = map_proj.transform_point(lon, lat, data_proj)
    p2 = map_proj.transform_point(lon, lat + delta, data_proj)
    return np.degrees(np.arctan2(p2[0] - p1[0], p2[1] - p1[1]))


def nav_index_at_time(nav: dict, query_dt: datetime) -> int:
    """Return the index in nav arrays closest to query_dt."""
    deltas = np.array([abs((t - query_dt).total_seconds()) for t in nav["time"]])
    return int(np.argmin(deltas))

# =============================================================================
# MAIN: load everything
# =============================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("=" * 60)
print("Loading navigation data …")
nav = load_navigation(NAV_FILE)
print(f"  Nav points: {len(nav['time'])}  "
      f"{nav['time'][0].time()} → {nav['time'][-1].time()}")

print("=" * 60)
if USE_GEOTIFF:
    print("Loading local GeoTIFF …")
    map_img_data, map_img_extent, _ = load_geotiff(GEOTIFF_FILE)
    print(f" GeoTIFF loaded, extent: {map_img_extent}")
else:
    print("Fetching MODIS satellite image from NASA GIBS …")
    map_img_data, map_img_extent = fetch_modis_image(nav, MODIS_DATE, MODIS_PADDING_DEG)

print("=" * 60)
print("Loading aircraft image re.search")
aircraft_rgba = load_aircraft_image(AIRCRAFT_FILE)
print(f"  Aircraft image shape: {aircraft_rgba.shape}")

print("=" * 60)
print("Loading FOX sessions …")
fox_sessions = load_fox_sessions(FOX_DIR, FOX_DARK_LINES)

print("=" * 60)
print("Loading HAWK sessions …")
hawk_sessions = load_hawk_sessions(HAWK_DIR, HAWK_DARK_LINES)

print("=" * 60)
print("Loading HAWK radiometric calibration (with filter) …")
cal_coeffs, cal_hdr = load_radiometric_cal(HAWK_CAL_DIR)
print(f"  Cal shape: {cal_coeffs.shape}  mean={cal_coeffs.mean():.6f}")

print("=" * 60)
print("Loading Nikon images …")
nikon_images = load_nikon_images(NIKON_DIR)

print("=" * 60)
print("Finding FOX ↔ HAWK overlaps …")
overlapping_pairs = find_overlapping_pairs(fox_sessions, hawk_sessions)

if not overlapping_pairs:
    raise RuntimeError("No temporal overlap found between any FOX and HAWK session!")

# =============================================================================
# ANIMATION: one animation per overlapping pair
# =============================================================================

for pair_idx, (fox_rec, hawk_rec, t_ovl_start, t_ovl_end) in enumerate(overlapping_pairs):

    print(f"\n{'=' * 60}")
    print(f"Animation {pair_idx + 1}/{len(overlapping_pairs)}: "
          f"FOX {fox_rec['session']} ↔ HAWK {hawk_rec['session']}")

    # --- Band indices ---
    fox_wl = fox_rec["wavelengths"]
    hawk_wl = hawk_rec["wavelengths"]
    fox_band = int(np.argmin(np.abs(fox_wl - FOX_TARGET_WL_NM)))
    hawk_band = int(np.argmin(np.abs(hawk_wl - HAWK_TARGET_WL_NM)))
    fox_actual = fox_wl[fox_band] if len(fox_wl) > 0 else FOX_TARGET_WL_NM
    hawk_actual = hawk_wl[hawk_band] if len(hawk_wl) > 0 else HAWK_TARGET_WL_NM

    print(f"  FOX  band: {fox_band}  ({fox_actual:.1f} nm)")
    print(f"  HAWK band: {hawk_band} ({hawk_actual:.1f} nm)")

    # --- Convert overlap window to line indices ---
    fox_line_start = int(datetime_to_line(fox_rec["t_start"], fox_rec["t_stop"],
                                          t_ovl_start, fox_rec["n_science"]))
    fox_line_end = int(datetime_to_line(fox_rec["t_start"], fox_rec["t_stop"],
                                        t_ovl_end, fox_rec["n_science"])) + 1
    hawk_line_start = int(datetime_to_line(hawk_rec["t_start"], hawk_rec["t_stop"],
                                           t_ovl_start, hawk_rec["n_science"]))
    hawk_line_end = int(datetime_to_line(hawk_rec["t_start"], hawk_rec["t_stop"],
                                         t_ovl_end, hawk_rec["n_science"])) + 1

    fox_line_end = min(fox_line_end, fox_rec["n_science"])
    hawk_line_end = min(hawk_line_end, hawk_rec["n_science"])

    n_fox_overlap = fox_line_end - fox_line_start
    n_hawk_overlap = hawk_line_end - hawk_line_start

    print(f"  FOX  overlap lines: {fox_line_start} – {fox_line_end}  ({n_fox_overlap} lines)")
    # print(f"  HAWK overlap lines: {hawk_line_start} – {hawk_line_end} ({n_hawk_overlap := n_hawk_overlap} lines)")

    # Animation frames: advance by ANIMATION_STEP_LINES each frame (in FOX line space)
    frame_fox_centers = list(range(fox_line_start,
                                   fox_line_end,
                                   ANIMATION_STEP_LINES))
    if not frame_fox_centers:
        print("  Skipping: overlap too short for animation steps")
        continue

    # --- Pre-load Nikon images in overlap time range ---
    nikon_in_range = []
    for ni in nikon_images:
        ni_dt = datetime.combine(date(2000, 1, 1), ni["dt"].time())
        if t_ovl_start <= ni_dt <= t_ovl_end:
            nikon_in_range.append(ni)
    print(f"  Nikon images in overlap: {len(nikon_in_range)}")

    # Pre-cache Nikon RGBs to avoid repeated rawpy reads during animation
    print("  Pre-loading Nikon images …")
    nikon_cache = {}
    for ni in nikon_in_range:
        with rawpy.imread(str(ni["path"])) as raw:
            nikon_cache[ni["fname"]] = raw.postprocess(
                use_camera_wb=True, no_auto_bright=True, output_bps=8)
    # Fallback blank image if no Nikon available
    nikon_blank = np.zeros((100, 100, 3), dtype=np.uint8)

    # --- Percentile stretch helpers (computed once over full overlap) ---
    def compute_percentiles(record, band_idx, line_s, line_e, cal=None):
        """Sample up to 2000 lines for fast percentile estimation."""
        step = max(1, (line_e - line_s) // 2000)
        lines = list(range(line_s, line_e, step))
        img = record["img"]
        dark = record["dark_per_sample"]
        tint = record["tint_ms"]
        vals = []
        for line in lines:
            chunk = img.read_subregion((line, line + 1), (0, record["n_samples"])).astype(np.float32)
            dc = np.clip(chunk - dark[np.newaxis, :, :], 0, None)
            if cal is not None:
                v = dc[0, :, band_idx] * cal[:, band_idx] / tint
            else:
                v = dc[0, :, band_idx]
            vals.append(v)
        arr = np.concatenate(vals)
        return float(np.percentile(arr, 2)), float(np.percentile(arr, 98))

    print("  Computing FOX display percentiles …")
    fox_vmin, fox_vmax = compute_percentiles(fox_rec, fox_band,
                                             fox_line_start, fox_line_end)
    print("  Computing HAWK display percentiles …")
    hawk_vmin, hawk_vmax = compute_percentiles(hawk_rec, hawk_band,
                                               hawk_line_start, hawk_line_end,
                                               cal=cal_coeffs)

    # --- Set up figure ---
    map_proj = ccrs.NorthPolarStereo(central_longitude=10)
    data_proj = ccrs.PlateCarree()

    fig = plt.figure(figsize=(22, 10))
    gs = gridspec.GridSpec(2, 2, width_ratios=[2, 1],
                           left=0.05, right=0.97,
                           top=0.88, bottom=0.08,
                           wspace=0.06, hspace=0.18)

    ax_fox = fig.add_subplot(gs[0, 0])                        # top-left:    FOX
    ax_hawk = fig.add_subplot(gs[1, 0])                        # bottom-left: HAWK
    ax_nikon = fig.add_subplot(gs[0, 1])                        # top-right:   Nikon
    ax_map = fig.add_subplot(gs[1, 1], projection=map_proj)   # bottom-right: Map

    ax_nikon.axis("off")

    # Initial window: first WINDOW_SIZE lines of overlap
    def window_bounds(center_fox_line):
        """Return (win_start, win_end) for the scrolling window."""
        half = WINDOW_SIZE // 2
        ws = center_fox_line - half
        we = ws + WINDOW_SIZE
        if ws < fox_line_start:
            ws = fox_line_start
            we = min(ws + WINDOW_SIZE, fox_line_end)
        if we > fox_line_end:
            we = fox_line_end
            ws = max(we - WINDOW_SIZE, fox_line_start)
        return int(ws), int(we)

    def fox_to_hawk_line(fox_line: int) -> float:
        t = line_to_datetime(fox_rec["t_start"], fox_rec["t_stop"],
                             fox_line, fox_rec["n_science"],
                             fps=fox_rec.get("fps"))
        return datetime_to_line(hawk_rec["t_start"], hawk_rec["t_stop"],
                                t, hawk_rec["n_science"],
                                fps=hawk_rec.get("fps"))

    # --- First frame bootstrap ---
    init_fox_center = frame_fox_centers[0]
    win_s, win_e = window_bounds(init_fox_center)

    fox_strip_init = extract_strip(fox_rec, fox_band, win_s, win_e)
    hawk_win_center = fox_to_hawk_line(init_fox_center)
    hawk_win_s = max(hawk_line_start, int(hawk_win_center) - WINDOW_SIZE // 2)
    hawk_win_e = min(hawk_line_end, hawk_win_s + WINDOW_SIZE)
    hawk_strip_init = extract_strip(hawk_rec, hawk_band, hawk_win_s, hawk_win_e,
                                    cal_coeffs=cal_coeffs)

    # init_t defined here – used by map setup, time_text, and Nikon below
    init_t = line_to_datetime(fox_rec["t_start"], fox_rec["t_stop"],
                              init_fox_center, fox_rec["n_science"],
                              fps=fox_rec.get("fps"))
    
    # Satellite image already reprojected to NorthPolarStereo by fetch_modis_image
    ax_map.imshow(map_img_data, extent=map_img_extent,
                  origin="upper", interpolation="nearest",
                  zorder=1)

    # Set extent from flight track in NorthPolarStereo metres, with minimum size
    nav_xy = map_proj.transform_points(data_proj, nav["lon"], nav["lat"])
    nav_x, nav_y = nav_xy[:, 0], nav_xy[:, 1]
    cx = (nav_x.min() + nav_x.max()) / 2
    cy = (nav_y.min() + nav_y.max()) / 2
    pad_x = (nav_x.max() - nav_x.min()) * 0.15
    pad_y = (nav_y.max() - nav_y.min()) * 0.15
    half_x = max((nav_x.max() - nav_x.min()) / 2 + pad_x, MAP_MIN_EXTENT_M / 2)
    half_y = max((nav_y.max() - nav_y.min()) / 2 + pad_y, MAP_MIN_EXTENT_M / 2)
    ax_map.set_extent(
        [cx - half_x, cx + half_x,
         cy - half_y, cy + half_y],
        crs=map_proj)

    # Coastlines
    ax_map.add_feature(cfeature.COASTLINE, linewidth=1.0,
                       edgecolor="white", zorder=3)

    # Gridlines with lat/lon labels, matching the example
    gl = ax_map.gridlines(draw_labels=True, dms=True,
                          x_inline=False, y_inline=False,
                          color="white", alpha=0.4,
                          linestyle="--", linewidth=0.5)
    gl.xlabel_style = {"rotation": 45, "color": "white", "fontsize": 7}
    gl.ylabel_style = {"color": "white", "fontsize": 7}
    gl.top_labels = False
    gl.right_labels = False

    # Full flight track in black
    ax_map.plot(nav["lon"], nav["lat"],
                color="blue", lw=1.5, alpha=0.7,
                transform=data_proj, zorder=4)

    # Highlighted overlap segment in orange
    nav_mask = np.array([t_ovl_start <= t <= t_ovl_end for t in nav["time"]])
    if nav_mask.any():
        ax_map.plot(nav["lon"][nav_mask], nav["lat"][nav_mask],
                    color="orange", lw=2.5, alpha=0.9,
                    transform=data_proj, zorder=5)

    rf_name = BASE_DIR.name.split("_")[-1]
    ax_map.set_title(f"Flight track: {rf_name}", fontsize=8, color="white")

    # Initial aircraft icon
    init_nav_idx = nav_index_at_time(nav, init_t)
    init_angle = 90 - nav["heading"][init_nav_idx] - get_map_north_angle(nav["lon"][init_nav_idx],
                                                                         nav["lat"][init_nav_idx],
                                                                         map_proj, data_proj)
    init_ac_img = rotate_aircraft(aircraft_rgba, init_angle)
    aircraft_box = OffsetImage(init_ac_img, zoom=AIRCRAFT_ZOOM)
    aircraft_ab = AnnotationBbox(
        aircraft_box,
        xy=(nav["lon"][init_nav_idx], nav["lat"][init_nav_idx]),
        xycoords=data_proj._as_mpl_transform(ax_map),
        xybox=(0, 0), boxcoords="offset points",
        frameon=False, pad=0, zorder=10)
    ax_map.add_artist(aircraft_ab)

    im_fox = ax_fox.imshow(fox_strip_init,
                           aspect="auto", cmap="gray",
                           vmin=fox_vmin, vmax=fox_vmax,
                           extent=[win_s, win_e, fox_rec["n_samples"], 0])
    im_hawk = ax_hawk.imshow(hawk_strip_init,
                             aspect="auto", cmap="gray",
                             vmin=hawk_vmin, vmax=hawk_vmax,
                             extent=[hawk_win_s, hawk_win_e,
                                     hawk_rec["n_samples"], 0])

    vline_fox = ax_fox.axvline(init_fox_center, color="red", lw=2, alpha=0.9)
    vline_hawk = ax_hawk.axvline(hawk_win_center, color="red", lw=2, alpha=0.9)

    time_text = fig.text(0.5, 0.96,
                         f"UTC {init_t.time().isoformat(timespec='milliseconds')}",
                         ha="center", va="top", fontsize=13, color="white",
                         bbox=dict(boxstyle="round,pad=0.4",
                                   facecolor="#333333", alpha=0.85))

    ax_fox.set_xlabel("")
    ax_fox.set_ylabel("Sample (across track)", fontsize=9)
    ax_fox.set_title(f"FOX {fox_actual:.0f} nm | {fox_rec['session']}", fontsize=9)
    ax_hawk.set_xlabel("Line (along track)", fontsize=9)
    ax_hawk.set_ylabel("Sample (across track)", fontsize=9)
    ax_hawk.set_title(f"HAWK {hawk_actual:.0f} nm | {hawk_rec['session']}", fontsize=9)
    ax_nikon.set_title("Nikon (closest)", fontsize=9)

    ni_init = find_closest_nikon(nikon_in_range, init_t) or find_closest_nikon(nikon_images, init_t)
    nikon_init = nikon_cache.get(ni_init["fname"], nikon_blank) if ni_init else nikon_blank
    im_nikon = ax_nikon.imshow(nikon_init, aspect="equal")
    
    fig.patch.set_facecolor("#1a1a1a")
    for ax in (ax_fox, ax_hawk):
        ax.tick_params(colors="white", labelsize=7)
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#555555")
    ax_nikon.title.set_color("white")

    # ---- Strip cache to avoid re-reading identical windows ----
    _strip_cache = {}

    def get_strip(record, band_idx, ws, we, cal=None):
        key = (id(record), band_idx, ws, we, cal is not None)
        if key not in _strip_cache:
            _strip_cache[key] = extract_strip(record, band_idx, ws, we, cal)
        return _strip_cache[key]

    # --- Animation update function ---
    def update(frame_idx):
        fox_center = frame_fox_centers[frame_idx]
        ws_f, we_f = window_bounds(fox_center)

        # FOX strip
        fox_strip = get_strip(fox_rec, fox_band, ws_f, we_f)
        im_fox.set_data(fox_strip)
        im_fox.set_extent([ws_f, we_f, fox_rec["n_samples"], 0])
        ax_fox.set_xlim(ws_f, we_f)
        vline_fox.set_xdata([fox_center, fox_center])

        # HAWK: map FOX center time → HAWK line, then compute HAWK window
        hawk_center = fox_to_hawk_line(fox_center)
        hw_s = max(hawk_line_start, int(hawk_center) - WINDOW_SIZE // 2)
        hw_e = min(hawk_line_end, hw_s + WINDOW_SIZE)
        if hw_e > hawk_line_end:
            hw_e = hawk_line_end
            hw_s = max(hawk_line_start, hw_e - WINDOW_SIZE)

        hawk_strip = get_strip(hawk_rec, hawk_band, hw_s, hw_e, cal_coeffs)
        im_hawk.set_data(hawk_strip)
        im_hawk.set_extent([hw_s, hw_e, hawk_rec["n_samples"], 0])
        ax_hawk.set_xlim(hw_s, hw_e)
        vline_hawk.set_xdata([hawk_center, hawk_center])

        # Current UTC time at fox_center
        cur_t = line_to_datetime(fox_rec["t_start"], fox_rec["t_stop"],
                                 fox_center, fox_rec["n_science"],
                                 fps=fox_rec.get("fps"))
        time_text.set_text(f"UTC {cur_t.time().isoformat(timespec='milliseconds')}")

        # Nikon: closest to current time, prefer in-range
        ni = find_closest_nikon(nikon_in_range, cur_t) or find_closest_nikon(nikon_images, cur_t)
        if ni:
            rgb = nikon_cache.get(ni["fname"], nikon_blank)
            im_nikon.set_data(rgb)
            ni_t = datetime.combine(date(2000, 1, 1), ni["dt"].time())
            delta_s = abs((ni_t - datetime.combine(date(2000, 1, 1),
                                                   cur_t.time())).total_seconds())
            ax_nikon.set_title(
                f"Nikon Δt={delta_s:.1f}s\n{ni['fname'][:22]}",
                fontsize=8, color="white")
        else:
            im_nikon.set_data(nikon_blank)

        # Map: move aircraft to current position
        nav_idx = nav_index_at_time(nav, cur_t)
        north_off = get_map_north_angle(nav["lon"][nav_idx],
                                        nav["lat"][nav_idx],
                                        map_proj, data_proj)
        angle = -nav["heading"][nav_idx] + nav["pitch"][nav_idx] - north_off
        ac_img = rotate_aircraft(aircraft_rgba, angle)
        aircraft_box.set_data(ac_img)
        aircraft_ab.xy = (nav["lon"][nav_idx], nav["lat"][nav_idx])

        return [im_fox, im_hawk, vline_fox, vline_hawk, im_nikon, time_text]

    anim = FuncAnimation(fig, update,
                         frames=len(frame_fox_centers),
                         interval=1000 / ANIMATION_FPS,
                         blit=False,
                         repeat=False)

    if SHOW_ANIMATION:
        plt.show(block=False)
        plt.pause(len(frame_fox_centers) / ANIMATION_FPS + 1)

    if SAVE_GIF:
        gif_path = OUTPUT_DIR / f"fox_hawk_nikon_pair{pair_idx + 1:02d}.gif"
        print(f" Saving GIF → {gif_path} …")
        anim.save(str(gif_path), writer=PillowWriter(fps=ANIMATION_FPS),
                  dpi=ANIMATION_DPI)
        print(" GIF saved.")

    if SAVE_MP4:
        from matplotlib.animation import FFMpegWriter
        mp4_path = OUTPUT_DIR / f"fox_hawk_nikon_pair{pair_idx + 1:02d}.mp4"
        print(f" Saving MP4 → {mp4_path} …")
        writer_mp4 = FFMpegWriter(
            fps=ANIMATION_FPS,
            bitrate=2000,
            extra_args=["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"]
        )
        anim.save(str(mp4_path), writer=writer_mp4, dpi=ANIMATION_DPI)
        print(" MP4 saved.")

    plt.close(fig)
    _strip_cache.clear()

print("\nDone.")
