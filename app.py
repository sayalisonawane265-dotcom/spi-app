# app.py
# Run with:  streamlit run app.py
# Shows saved SPI-1 results for June to September, 2012 to 2026.

import os
import warnings

import matplotlib
matplotlib.use("Agg")                                  # draw without a screen (needed for Streamlit)
import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import stats

st.set_page_config(page_title="SPI-1 explorer", layout="wide")
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
SHAPEFILE_PATH = os.path.join(BASE, "dist_india_shapefile", "dist_shape_fromJSON", "dist2023.shp")
RESULTS_PATH = os.path.join(BASE, "app_data", "spi1_jjas_2012_2026.csv")

BASELINE_FIRST_YEAR = 1981
BASELINE_LAST_YEAR = 2010
JJAS = {"June": 6, "July": 7, "August": 8, "September": 9}

CLASS_NAMES = ["Extremely dry (≤ −2.0)", "Severely dry (−2.0 to −1.5)", "Moderately dry (−1.5 to −1.0)",
               "Near normal (−1.0 to +1.0)", "Moderately wet (+1.0 to +1.5)", "Very wet (+1.5 to +2.0)",
               "Extremely wet (≥ +2.0)"]
CLASS_COLOURS = ["#67000d", "#cb181d", "#fb6a4a", "#c7e9c0", "#6baed6", "#2171b5", "#08306b"]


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


@st.cache_resource(show_spinner="Loading district boundaries...")
def load_districts():
    d = gpd.read_file(SHAPEFILE_PATH).to_crs(epsg=4326)
    d["state_code"] = d["state_code"].astype(str).str.strip()
    d["state_name"] = d["state_name"].astype(str).str.strip()
    d["district_code"] = d["district_c"].astype(str).str.strip()
    d["district_name"] = d["district_n"].astype(str).str.strip()
    return d


@st.cache_data(show_spinner="Loading saved SPI results...")
def load_results():
    return pd.read_csv(RESULTS_PATH, dtype={"state_code": str, "district_code": str})


def draw_table(spi, state_name, month_name, from_year, to_year):
    """Districts (rows) against years (columns), coloured by SPI class."""
    years = list(range(from_year, to_year + 1))
    chosen = spi[(spi["month"] == JJAS[month_name]) & (spi["year"].isin(years))]
    if chosen.empty:
        return None
    names = chosen.drop_duplicates("district_code").set_index("district_code")["district_name"].sort_values()
    table = chosen.pivot(index="district_code", columns="year", values="spi1").reindex(columns=years)
    values = table.loc[names.index].to_numpy(dtype=float)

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
    shapes = districts[districts["state_code"] == state_code][["district_code", "district_name", "geometry"]]
    shapes = shapes.merge(values, on="district_code", how="left")
    shapes["class_no"] = shapes["spi1"].apply(spi_class)
    if shapes["class_no"].isna().all():
        return None, []

    fig, ax = plt.subplots(figsize=(9, 7))
    for k in range(7):
        part = shapes[shapes["class_no"] == k]
        if len(part):
            part.plot(ax=ax, color=CLASS_COLOURS[k], edgecolor="#444444", linewidth=0.5)
    blank = shapes[shapes["class_no"].isna()]
    if len(blank):
        blank.plot(ax=ax, color="white", edgecolor="#444444", linewidth=0.5)

    min_x, min_y, max_x, max_y = shapes.total_bounds
    ax.set_aspect(1 / np.cos(np.deg2rad((min_y + max_y) / 2)))     # keep the shape true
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


# ---------- THE SCREEN ----------
st.title("SPI-1 explorer: June to September, 2012 to 2026")
st.caption("Standardised Precipitation Index (1-month). Baseline 1981 to 2010. Source: IMD daily gridded rainfall (0.25°).")

if not os.path.exists(RESULTS_PATH):
    st.error("The results file is missing: app_data/spi1_jjas_2012_2026.csv")
    st.stop()

districts = load_districts()
results = load_results()

state_names = districts.drop_duplicates("state_code").set_index("state_code")["state_name"].to_dict()
state_codes = sorted(results["state_code"].unique(), key=lambda c: state_names.get(c, c))
labels = {c: f"{state_names.get(c, c)} ({c})" for c in state_codes}
default_state = next((c for c in state_codes if labels[c].startswith("Maharashtra")), state_codes[0])
years = sorted(int(y) for y in results["year"].unique())

show_as = st.radio("Show as", ["Table", "Map", "Trend"], horizontal=True)
state_code = st.selectbox("State", state_codes, index=state_codes.index(default_state),
                          format_func=lambda c: labels[c])
state_name = state_names.get(state_code, state_code)
spi = results[results["state_code"] == state_code]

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
    dist = spi[["district_code", "district_name"]].drop_duplicates("district_code").sort_values("district_name")
    names = dict(zip(dist["district_code"], dist["district_name"]))
    codes_all = list(names)
    c1, c2, c3 = st.columns([2, 1, 1])
    chosen = c1.multiselect("Districts (up to 5)", codes_all, default=codes_all[:2],
                            format_func=lambda c: names[c], max_selections=5, key=f"districts_{state_code}")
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

    shapes = districts[districts["state_code"] == state_code][["district_code", "district_name", "geometry"]].copy()
    shapes = shapes[shapes.geometry.notna() & ~shapes.geometry.is_empty]     # drop missing outlines
    shapes = shapes.merge(values, on="district_code", how="left")
    shapes["class_no"] = shapes["spi1"].apply(spi_class)
    if shapes["class_no"].isna().all():
        return None, []

    fig, ax = plt.subplots(figsize=(9, 7))
    for k in range(7):
        part = shapes[shapes["class_no"] == k]
        if len(part):
            part.plot(ax=ax, color=CLASS_COLOURS[k], edgecolor="#444444", linewidth=0.5, aspect=None)
    blank = shapes[shapes["class_no"].isna()]
    if len(blank):
        blank.plot(ax=ax, color="white", edgecolor="#444444", linewidth=0.5, aspect=None)

    # Set the shape ratio here, with a safe fallback if the outline bounds are not usable
    min_x, min_y, max_x, max_y = shapes.total_bounds
    mid_lat = (min_y + max_y) / 2
    if np.isfinite(mid_lat) and abs(mid_lat) < 89:
        ax.set_aspect(1 / np.cos(np.deg2rad(mid_lat)))
    else:
        ax.set_aspect(1.0)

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

    shapes = districts[districts["state_code"] == state_code][["district_code", "district_name", "geometry"]].copy()
    shapes = shapes[shapes.geometry.notna() & ~shapes.geometry.is_empty]     # drop missing outlines
    shapes = shapes.merge(values, on="district_code", how="left")
    shapes["class_no"] = shapes["spi1"].apply(spi_class)
    if shapes["class_no"].isna().all():
        return None, []

    fig, ax = plt.subplots(figsize=(9, 7))
    for k in range(7):
        part = shapes[shapes["class_no"] == k]
        if len(part):
            part.plot(ax=ax, color=CLASS_COLOURS[k], edgecolor="#444444", linewidth=0.5, aspect=None)
    blank = shapes[shapes["class_no"].isna()]
    if len(blank):
        blank.plot(ax=ax, color="white", edgecolor="#444444", linewidth=0.5, aspect=None)

    # Set the shape ratio here, with a safe fallback if the outline bounds are not usable
    min_x, min_y, max_x, max_y = shapes.total_bounds
    mid_lat = (min_y + max_y) / 2
    if np.isfinite(mid_lat) and abs(mid_lat) < 89:
        ax.set_aspect(1 / np.cos(np.deg2rad(mid_lat)))
    else:
        ax.set_aspect(1.0)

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
