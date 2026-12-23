# app.py
# Run from the SAYALI_IITM folder with:  streamlit run app.py
# SPI-1 explorer for June to September, 2012 to 2026. The user uploads the daily rainfall .nc files.

import glob
import os
import shutil
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")                                  # draw without a screen (needed for Streamlit)
import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import stats

st.set_page_config(page_title="SPI-1 explorer", layout="wide")
warnings.filterwarnings("ignore")

# ---------- 1. SETTINGS ----------
BASE = os.path.dirname(os.path.abspath(__file__))      # the folder that holds app.py
SHAPEFILE_PATH = os.path.join(BASE, "dist_india_shapefile", "dist_shape_fromJSON", "dist2023.shp")

BASELINE_FIRST_YEAR = 1981                             # the curve is fitted on 1981 to 2010
BASELINE_LAST_YEAR = 2010
SHOW_FIRST_YEAR = 2012                                 # results are shown for 2012 to 2026
SHOW_LAST_YEAR = 2026
JJAS = {"June": 6, "July": 7, "August": 8, "September": 9}   # month names and numbers

CLASS_NAMES = ["Extremely dry (≤ −2.0)", "Severely dry (−2.0 to −1.5)", "Moderately dry (−1.5 to −1.0)",
               "Near normal (−1.0 to +1.0)", "Moderately wet (+1.0 to +1.5)", "Very wet (+1.5 to +2.0)",
               "Extremely wet (≥ +2.0)"]
CLASS_COLOURS = ["#67000d", "#cb181d", "#fb6a4a", "#c7e9c0", "#6baed6", "#2171b5", "#08306b"]

# Paper constants (McKee et al. 1993)
C0, C1, C2 = 2.515517, 0.802853, 0.010328
D1, D2, D3 = 1.432788, 0.189269, 0.001308


def spi_class(value):
    """Class number (0 = extremely dry ... 6 = extremely wet), or None for a blank value."""
    if pd.isna(value):
        return None
    if value <= -2.0: return 0
    if value <= -1.5: return 1
    if value <= -1.0: return 2
    if value < 1.0:   return 3
    if value < 1.5:   return 4
    if value < 2.0:   return 5
    return 6


# ---------- 2. DISTRICTS (read once) ----------
@st.cache_resource(show_spinner="Loading district boundaries...")
def load_districts():
    d = gpd.read_file(SHAPEFILE_PATH).to_crs(epsg=4326)
    d["state_code"] = d["state_code"].astype(str).str.strip()
    d["state_name"] = d["state_name"].astype(str).str.strip()
    d["district_code"] = d["district_c"].astype(str).str.strip()
    d["district_name"] = d["district_n"].astype(str).str.strip()
    return d


# ---------- 3. UPLOADED RAINFALL FILES ----------
def save_uploads(uploads):
    """Write the uploaded .nc files to a temporary folder. Reuse it while the same files stay selected."""
    key = tuple(sorted((u.name, u.size) for u in uploads))
    if st.session_state.get("upload_key") != key:
        old = st.session_state.get("upload_folder")
        if old:
            shutil.rmtree(old, ignore_errors=True)            # remove the previous upload
        folder = tempfile.mkdtemp(prefix="spi_")
        for u in uploads:
            with open(os.path.join(folder, u.name), "wb") as f:
                f.write(u.getbuffer())
        st.session_state["upload_key"] = key
        st.session_state["upload_folder"] = folder
    return st.session_state["upload_folder"]


@st.cache_resource(show_spinner="Opening the rainfall files...")
def open_rain(folder):
    """Join the uploaded files in time order and keep one copy of each day."""
    files = sorted(glob.glob(os.path.join(folder, "*.nc")))
    if not files:
        raise FileNotFoundError("No .nc files were found in the upload.")
    parts = [xr.open_dataset(f)["RAINFALL"] for f in files]
    rain = xr.concat(parts, dim="TIME", join="exact").sortby("TIME")   # fails if the grids differ
    _, first_copy = np.unique(rain["TIME"].values, return_index=True)
    return rain.isel(TIME=first_copy).transpose("TIME", "LATITUDE", "LONGITUDE")


@st.cache_resource(show_spinner=False)
def get_square_points(folder):
    """The centre of each grid square that has data in the first baseline year."""
    rain = open_rain(folder)
    first_year = rain.sel(TIME=slice(f"{BASELINE_FIRST_YEAR}-01-01", f"{BASELINE_FIRST_YEAR}-12-31"))
    share = first_year.notnull().mean(dim="TIME").transpose("LATITUDE", "LONGITUDE").values
    has_data = share >= 0.9
    lat = rain["LATITUDE"].values
    lon = rain["LONGITUDE"].values
    rows, cols = np.meshgrid(np.arange(len(lat)), np.arange(len(lon)), indexing="ij")
    rows, cols = rows[has_data], cols[has_data]
    return gpd.GeoDataFrame({"row": rows, "col": cols},
                            geometry=gpd.points_from_xy(lon[cols], lat[rows]), crs="EPSG:4326")


def squares_for_state(folder, state_code):
    """Which grid squares belong to each district of this state."""
    districts = load_districts()
    square_points = get_square_points(folder)
    dist = districts[districts["state_code"] == state_code]

    inside = gpd.sjoin(square_points, dist[["district_code", "geometry"]], predicate="within")
    pairs = inside[["district_code", "row", "col"]]

    # Very small districts can contain no square centre: use the nearest square instead
    missing = dist[~dist["district_code"].isin(set(pairs["district_code"]))]
    if len(missing):
        metres = missing.estimate_utm_crs()
        nearest = gpd.sjoin_nearest(missing.to_crs(metres)[["district_code", "geometry"]],
                                    square_points.to_crs(metres)[["row", "col", "geometry"]])
        nearest = nearest.drop_duplicates(subset="district_code")[["district_code", "row", "col"]]
        pairs = pd.concat([pairs, nearest], ignore_index=True)

    still_missing = set(dist["district_code"]) - set(pairs["district_code"])
    if still_missing:
        raise ValueError(f"These districts have no grid square: {sorted(still_missing)}")
    return pairs.drop_duplicates()


# ---------- 4. MONTHLY RAINFALL FOR A STATE ----------
def monthly_rain_for_state(folder, pairs):
    """Average each district's squares day by day, then add up each month (mm)."""
    rain = open_rain(folder)
    r0, r1 = pairs["row"].min(), pairs["row"].max() + 1
    c0, c1 = pairs["col"].min(), pairs["col"].max() + 1
    box = rain.isel(LATITUDE=slice(r0, r1), LONGITUDE=slice(c0, c1)).load()
    values = box.values
    days = pd.DatetimeIndex(box["TIME"].values)

    daily = pd.DataFrame(index=days)
    for code, g in pairs.groupby("district_code"):
        rows = g["row"].values - r0
        cols = g["col"].values - c0
        daily[code] = np.nanmean(values[:, rows, cols], axis=1)

    every_day = pd.date_range(days.min(), days.max(), freq="D")
    daily = daily.reindex(every_day)
    monthly = daily.resample("MS").sum(min_count=1)
    days_present = daily.notna().resample("MS").sum()
    days_needed = pd.Series(1, index=every_day).resample("MS").sum()
    return monthly.where(days_present.eq(days_needed, axis=0))


# ---------- 5. SPI-1 (paper method, McKee et al. 1993) ----------
def fit_gamma(values):
    """Shape and scale of the gamma curve, from the baseline rainy years."""
    x = np.asarray(values, dtype=float)
    x = x[x > 0]
    if len(x) < 3:
        return np.nan, np.nan
    A = np.log(x.mean()) - np.mean(np.log(x))
    if A <= 0:
        return np.nan, np.nan
    alpha = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
    beta = x.mean() / alpha
    return alpha, beta


def spi_from_probability(H):
    """Turn a probability into an SPI value."""
    H = np.clip(np.asarray(H, dtype=float), 1e-9, 1 - 1e-9)
    dry = H <= 0.5
    Hs = np.where(dry, H, 1.0 - H)
    t = np.sqrt(np.log(1.0 / Hs ** 2))
    z = t - (C0 + C1 * t + C2 * t ** 2) / (1 + D1 * t + D2 * t ** 2 + D3 * t ** 3)
    return np.where(dry, -z, z)


def compute_spi(folder, state_code):
    """SPI-1 for every district of one state, for June to September, 2012 to 2026."""
    districts = load_districts()
    names = districts.drop_duplicates("district_code").set_index("district_code")["district_name"]

    pairs = squares_for_state(folder, state_code)
    monthly = monthly_rain_for_state(folder, pairs)

    long = (monthly.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="district_code", value_name="rain_mm")
            .dropna(subset=["rain_mm"]))
    long["district_name"] = long["district_code"].map(names)
    long["year"] = long["date"].dt.year
    long["month"] = long["date"].dt.month
    long = long[long["month"].isin(list(JJAS.values()))]      # fit only the months we show

    scored = []
    for (code, month), m in long.groupby(["district_code", "month"]):
        m = m.copy()
        base = m.loc[m["year"].between(BASELINE_FIRST_YEAR, BASELINE_LAST_YEAR), "rain_mm"].values
        if len(base) == 0:
            continue
        q = np.mean(base == 0)
        alpha, beta = fit_gamma(base)
        if np.isnan(alpha):
            continue
        G = stats.gamma.cdf(m["rain_mm"].values, a=alpha, scale=beta)
        m["spi1"] = spi_from_probability(q + (1 - q) * G)
        scored.append(m)

    if not scored:
        raise ValueError("No SPI values could be calculated for this state.")
    result = pd.concat(scored, ignore_index=True)
    result = result[result["year"].between(SHOW_FIRST_YEAR, SHOW_LAST_YEAR)]
    return result[["district_code", "district_name", "year", "month", "rain_mm", "spi1"]].reset_index(drop=True)


@st.cache_data(show_spinner="Calculating SPI-1 for this state (first time only, about a minute)...")
def get_state_spi(folder, state_code):
    return compute_spi(folder, state_code)


# ---------- 6. DRAWING ----------
def draw_table(spi, state_name, month_name, from_year, to_year):
    """Districts (rows) against years (columns) for one month, coloured by SPI class."""
    years = list(range(from_year, to_year + 1))
    chosen = spi[(spi["month"] == JJAS[month_name]) & (spi["year"].isin(years))]
    if chosen.empty:
        return None
    names = chosen.drop_duplicates("district_code").set_index("district_code")["district_name"].sort_values()
    table = (chosen.pivot(index="district_code", columns="year", values="spi1")
             .reindex(columns=years).loc[names.index])
    values = table.to_numpy(dtype=float)

    classes = np.full(values.shape, np.nan)
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            k = spi_class(values[r, c])
            if k is not None:
                classes[r, c] = k

    cmap = ListedColormap(CLASS_COLOURS)
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(0.8 * len(years) + 5, 0.3 * len(names) + 3))
    ax.imshow(np.ma.masked_invalid(classes), cmap=cmap, vmin=0, vmax=6, aspect="auto")
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=90, fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names.values, fontsize=9)

    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            if not np.isnan(values[r, c]):
                dark = classes[r, c] in (0, 1, 5, 6)
                ax.text(c, r, f"{values[r, c]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if dark else "black")

    ax.set_title(f"Standardised Precipitation Index (SPI-1)\n{state_name}: {month_name}, {from_year} to {to_year}\n"
                 f"Baseline {BASELINE_FIRST_YEAR} to {BASELINE_LAST_YEAR}", fontsize=12, fontweight="bold")
    handles = [Patch(facecolor=col, edgecolor="grey", label=label) for label, col in zip(CLASS_NAMES, CLASS_COLOURS)]
    ax.legend(handles=handles, title="SPI-1 category", loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def draw_map(districts, spi, state_code, state_name, month_name, year):
    """Colour each district of one state by its SPI class for one month and year."""
    values = spi[(spi["month"] == JJAS[month_name]) & (spi["year"] == year)][["district_code", "spi1"]]
    if values.empty:
        return None, []
    shapes = districts[districts["state_code"] == state_code][["district_code", "district_name", "geometry"]]
    shapes = shapes.merge(values, on="district_code", how="left")       # blank where a district has no value
    shapes["class_no"] = shapes["spi1"].apply(spi_class)

    fig, ax = plt.subplots(figsize=(9, 7))
    for k in range(7):
        part = shapes[shapes["class_no"] == k]
        if len(part):
            part.plot(ax=ax, color=CLASS_COLOURS[k], edgecolor="#444444", linewidth=0.5)
    blank = shapes[shapes["class_no"].isna()]
    if len(blank):
        blank.plot(ax=ax, color="white", edgecolor="#444444", linewidth=0.5)

    min_x, min_y, max_x, max_y = shapes.total_bounds
    ax.set_aspect(1 / np.cos(np.deg2rad((min_y + max_y) / 2)))          # keep the shape true

    for _, row in shapes.iterrows():
        point = row.geometry.representative_point()
        ax.text(point.x, point.y, row["district_name"], fontsize=6, ha="center", va="center")

    ax.set_title(f"Standardised Precipitation Index (SPI-1)\n{state_name}: {month_name} {year}\n"
                 f"Baseline {BASELINE_FIRST_YEAR} to {BASELINE_LAST_YEAR}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle=":", linewidth=0.5, color="grey")

    ax.annotate("", xy=(0.06, 0.92), xytext=(0.06, 0.80), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="black"))
    ax.text(0.06, 0.93, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=11, fontweight="bold")

    handles = [Patch(facecolor=col, edgecolor="#444444", label=label) for label, col in zip(CLASS_NAMES, CLASS_COLOURS)]
    ax.legend(handles=handles, title="SPI-1 category", loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, fontsize=8, title_fontsize=9)
    fig.text(0.01, 0.01, "Source: IMD daily gridded rainfall (0.25°). Baseline 1981 to 2010.\n"
             "Colours are assigned from unrounded SPI values. Values beyond ±3 are in the end classes.",
             fontsize=7, ha="left")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig, blank["district_name"].tolist()


def draw_trend(spi, state_name, codes, names, from_year, to_year):
    """Four charts (June to September), one line per selected district, the same scale in each."""
    years = list(range(from_year, to_year + 1))
    subset = spi[spi["district_code"].isin(codes) & spi["year"].isin(years)]
    low = min(-3.0, subset["spi1"].min()) - 0.3
    high = max(3.0, subset["spi1"].max()) + 0.3

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharey=True)
    colours = plt.cm.tab10.colors
    for ax, month_name in zip(axes.flat, JJAS):
        month = JJAS[month_name]
        for k, code in enumerate(codes):
            d = subset[(subset["month"] == month) & (subset["district_code"] == code)].sort_values("year")
            ax.plot(d["year"], d["spi1"], marker="o", markersize=4, linewidth=1.8,
                    color=colours[k % 10], label=names[code])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhline(-1, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(month_name, fontsize=13, fontweight="bold")
        ax.set_ylim(low, high)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(True, linestyle=":", linewidth=0.5)
        ax.legend(fontsize=9, loc="upper left")

    for ax in axes[1, :]:
        ax.set_xlabel("Year")
    for ax in axes[:, 0]:
        ax.set_ylabel("SPI-1")

    fig.suptitle(f"SPI-1 for June to September, {state_name}, {years[0]} to {years[-1]}\n"
                 "Each chart is one month. Each coloured line is one district. Baseline 1981 to 2010.",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.01, "Solid black line = 0 (normal). Dashed black line = -1 (dry). Points are one per year.",
             fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    return fig


def trend_table(spi, codes, names, from_year, to_year):
    """Linear trend of SPI-1 against year, for each selected district and month."""
    rows = []
    for code in codes:
        for month_name, month in JJAS.items():
            d = spi[(spi["district_code"] == code) & (spi["month"] == month)
                    & (spi["year"].between(from_year, to_year))]
            if len(d) >= 3:
                r = stats.linregress(d["year"], d["spi1"])
                rows.append({"District": names[code], "Month": month_name,
                             "Slope per year": round(r.slope, 3), "p-value": round(r.pvalue, 3)})
    return pd.DataFrame(rows)


# ---------- 7. THE SCREEN ----------
st.title("SPI-1 explorer: June to September, 2012 to 2026")

uploads = st.file_uploader("Upload the daily rainfall .nc files (1981 to 2026)",
                           type=["nc"], accept_multiple_files=True)
if not uploads:
    st.info("Upload the rainfall .nc files to begin. The first calculation for each state takes about a minute.")
    st.stop()
folder = save_uploads(uploads)

districts = load_districts()
state_table = districts[["state_code", "state_name"]].drop_duplicates().sort_values("state_name")
labels = {row.state_code: f"{row.state_name} ({row.state_code})" for row in state_table.itertuples()}
state_codes = list(labels)
default_state = next((c for c in state_codes if labels[c].startswith("Maharashtra")), state_codes[0])

show_as = st.radio("Show as", ["Table", "Map", "Trend"], horizontal=True)
state_code = st.selectbox("State", state_codes, index=state_codes.index(default_state),
                          format_func=labels.get)
state_name = districts.loc[districts["state_code"] == state_code, "state_name"].iloc[0]

try:
    spi = get_state_spi(folder, state_code)
except Exception as err:
    st.error(f"Could not calculate the SPI for {state_name}: {err}")
    st.stop()

years = list(range(SHOW_FIRST_YEAR, SHOW_LAST_YEAR + 1))

if show_as == "Table":
    c1, c2, c3 = st.columns(3)
    month_name = c1.selectbox("Month", list(JJAS), key="table_month")
    from_year = c2.selectbox("From year", years, index=0, key="table_from")
    to_year = c3.selectbox("To year", years, index=len(years) - 1, key="table_to")
    if from_year > to_year:
        st.warning("'From year' must be the same as or earlier than 'To year'.")
    else:
        fig = draw_table(spi, state_name, month_name, from_year, to_year)
        if fig is None:
            st.warning("No data for these years and this month.")
        else:
            st.pyplot(fig)
            plt.close(fig)

elif show_as == "Map":
    c1, c2 = st.columns(2)
    month_name = c1.selectbox("Month", list(JJAS), key="map_month")
    map_year = c2.selectbox("Map year", years, index=len(years) - 1, key="map_year")
    fig, blank = draw_map(districts, spi, state_code, state_name, month_name, map_year)
    if fig is None:
        st.warning(f"No value for {month_name} {map_year}.")
    else:
        st.pyplot(fig)
        plt.close(fig)
        if blank:
            st.caption("No value for: " + ", ".join(blank))

else:  # Trend
    dist = districts[districts["state_code"] == state_code][["district_code", "district_name"]]
    dist = dist.drop_duplicates("district_code").sort_values("district_name")
    names = dict(zip(dist["district_code"], dist["district_name"]))
    codes_all = list(names)
    c1, c2, c3 = st.columns([2, 1, 1])
    chosen = c1.multiselect("Districts (up to 5)", codes_all, default=codes_all[:2],
                            format_func=names.get, max_selections=5, key=f"districts_{state_code}")
    from_year = c2.selectbox("From year", years, index=0, key="trend_from")
    to_year = c3.selectbox("To year", years, index=len(years) - 1, key="trend_to")
    if not chosen:
        st.info("Select at least one district.")
    elif from_year > to_year:
        st.warning("'From year' must be the same as or earlier than 'To year'.")
    else:
        fig = draw_trend(spi, state_name, chosen, names, from_year, to_year)
        st.pyplot(fig)
        plt.close(fig)
        st.subheader("Linear trend of SPI-1 for each district and month")
        st.dataframe(trend_table(spi, chosen, names, from_year, to_year), hide_index=True)
        st.caption("Slope = change in SPI-1 per year. A p-value below 0.05 is usually read as a significant trend.")
