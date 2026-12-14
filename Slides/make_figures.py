"""Regenerate the English figures used in main.tex from the notebook's cached GFW data.

Run from the project folder:   .venv/bin/python Slides/make_figures.py   (add --records for only the species figure)
Inputs (written by Esfuerzo_pesquero_RMG.ipynb): datos/final_esfuerzo_rmg.parquet,
datos/final_serie_mensual_rmg.csv, datos/islas_galapagos.gpkg; plus NOAA's Oceanic Niño Index (downloaded).
"""
import json
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import shapely
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "datos", ROOT / "Slides" / "figures"
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
CELL = 0.1  # degrees; lat/lon in the GFW report are the cell's lower-left corner
SOURCE = ("Source: Global Fishing Watch, public-global-fishing-effort:v5.0. "
          "Apparent fishing inferred from AIS; not catch.")
SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
COLORS = {"El Niño": "#E07A5F", "La Niña": "#2A6F97"}
plt.rcParams.update({"font.size": 11})


def enso_phase(anom, run=5):
    """NOAA rule: El Niño / La Niña when the ONI is >= +0.5 / <= -0.5 for at least `run` consecutive seasons."""
    # ponytail: thresholds applied to the 2-decimal ONI; NOAA's table rounds to 1 decimal, so a borderline season can differ
    phase = ["Neutral"] * len(anom)
    for label, hit in (("El Niño", lambda a: a >= 0.5), ("La Niña", lambda a: a <= -0.5)):
        start = None
        for k, a in enumerate([*anom, 0.0]):  # the trailing 0.0 closes the last run
            if hit(a) and start is None:
                start = k
            elif not hit(a) and start is not None:
                if k - start >= run:
                    phase[start:k] = [label] * (k - start)
                start = None
    return phase


def load_oni():
    """Monthly ONI (each 3-month season is assigned to its middle month) with its ENSO phase."""
    lines = urlopen(ONI_URL, timeout=30).read().decode().splitlines()[1:]
    oni = pd.DataFrame([ln.split() for ln in lines if ln.strip()], columns=["season", "year", "total", "anom"])
    oni["date"] = pd.to_datetime(pd.DataFrame({"year": oni["year"].astype(int),
                                               "month": oni["season"].map(SEASONS.index) + 1, "day": 1}))
    oni["anom"] = oni["anom"].astype(float)
    oni["phase"] = enso_phase(oni["anom"].tolist())
    return oni.set_index("date")


def map_figure():
    """Total visible apparent fishing hours per 0.1° cell inside the GMR (log colour scale)."""
    cells = pd.read_parquet(DATA / "final_esfuerzo_rmg.parquet").groupby(["lat", "lon"], as_index=False)["hours"].sum()
    cells = cells[cells["hours"] > 0]
    cells = gpd.GeoDataFrame(cells, crs=4326, geometry=shapely.box(cells["lon"], cells["lat"],
                                                                   cells["lon"] + CELL, cells["lat"] + CELL))
    norm = LogNorm(cells["hours"].min(), cells["hours"].max())
    fig, ax = plt.subplots(figsize=(5.6, 5.4), layout="constrained")
    cells.plot(ax=ax, column="hours", cmap="viridis", norm=norm, edgecolor="none")
    gpd.read_file(DATA / "islas_galapagos.gpkg").plot(ax=ax, color="0.8", edgecolor="0.3", linewidth=0.5)
    x0, y0, x1, y1 = cells.total_bounds
    ax.set(xlim=(x0 - 0.3, x1 + 0.3), ylim=(y0 - 0.3, y1 + 0.3), aspect="equal",
           xlabel="Longitude (°)", ylabel="Latitude (°)",
           title="Visible (AIS) apparent fishing inside the GMR\nTotal hours per 0.1° cell, 2019–2025")
    fig.colorbar(plt.cm.ScalarMappable(norm, "viridis"), ax=ax, shrink=0.8, label="Apparent fishing hours (log scale)")
    fig.supxlabel(SOURCE, fontsize=6, color="0.35")
    fig.savefig(OUT / "visible_effort_map.png", dpi=200)


def series_figure(oni):
    """Monthly visible apparent fishing hours inside the GMR, with El Niño / La Niña months shaded."""
    s = pd.read_csv(DATA / "final_serie_mensual_rmg.csv", parse_dates=["mes"]).set_index("mes")["horas_pesca_aparente"]
    fig, ax = plt.subplots(figsize=(7.4, 3.3), layout="constrained")
    for date, phase in oni.loc[s.index.min():s.index.max(), "phase"].items():
        if phase in COLORS:
            ax.axvspan(date, date + pd.offsets.MonthBegin(), color=COLORS[phase], alpha=0.2, lw=0)
    ax.plot(s.index, s.to_numpy(), color="0.15", lw=1.4)
    ax.set(ylabel="Apparent fishing hours / month",
           title="Visible (AIS) apparent fishing inside the GMR, by month")
    ax.grid(alpha=0.3)
    ax.legend(handles=[Line2D([], [], color="0.15", lw=1.4, label="Fishing hours"),
                       *[Patch(color=c, alpha=0.35, label=p) for p, c in COLORS.items()]],
              loc="upper right", fontsize=9, ncol=3)
    fig.supxlabel(SOURCE + " ENSO phase: NOAA CPC Oceanic Niño Index.", fontsize=6, color="0.35")
    fig.savefig(OUT / "visible_effort_series.png", dpi=200)


SPECIES = {"Carcharhinus falciformis": "Silky shark", "Sphyrna lewini": "Scalloped hammerhead",
           "Dermochelys coriacea": "Leatherback turtle", "Pterodroma phaeopygia": "Galápagos petrel"}
STUDY_BOX = "POLYGON((-95 -4.5,-86 -4.5,-86 4.5,-95 4.5,-95 -4.5))"  # GMR + ~100 NM, as on the slides
ETP = "POLYGON((-125 -20,-70 -20,-80 -2,-77 4,-79.5 7.5,-83 8.5,-86 12,-92 15,-125 15,-125 -20))"  # Pacific side only


def obis_usable(species, wkt):
    """OBIS records of one species inside `wkt` whose location error is <= 5 km (missing error counts as precise)."""
    url = "https://api.obis.org/v3/occurrence?" + urlencode({"scientificname": species, "geometry": wkt, "size": 10000})
    df = pd.DataFrame(json.load(urlopen(url, timeout=120))["results"])
    df["year"] = pd.to_numeric(df["date_year"], errors="coerce")
    unc = pd.to_numeric(df.get("coordinateUncertaintyInMeters"), errors="coerce").fillna(0)
    return df[unc <= 5000]


def records_figure():
    """Usable records per year for the four species in the study area, against the AIS-gap window (2017 on)."""
    fig, axes = plt.subplots(len(SPECIES), 1, figsize=(4.9, 4.3), sharex=True, sharey=True, layout="constrained")
    for ax, (sci, name) in zip(axes, SPECIES.items()):
        df, etp = obis_usable(sci, STUDY_BOX), obis_usable(sci, ETP)
        per_year = df["year"].value_counts().sort_index()
        recent = int(df["year"].between(2017, 2025).sum())
        print(f"{name}: {len(df)} usable in study area ({df['year'].min():.0f}-{df['year'].max():.0f}), "
              f"{recent} in 2017-2025 | Eastern Tropical Pacific: {len(etp)} usable, "
              f"{int(etp['year'].between(2017, 2025).sum())} in 2017-2025")
        ax.axvspan(2016.5, 2025.5, color=COLORS["El Niño"], alpha=0.15, lw=0)
        ax.bar(per_year.index, per_year.to_numpy(), width=0.8, color="#0B3C5D")
        ax.text(0.01, 0.95, f"{name}: {len(df)} records, {recent} from 2017", transform=ax.transAxes,
                va="top", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=9)
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.45)  # headroom so the panel labels clear the tallest bar
    fig.legend(handles=[Patch(color=COLORS["El Niño"], alpha=0.25, label="Years with AIS-gap data (2017 on)")],
               loc="outside upper right", fontsize=9, frameon=False)
    axes[-1].set_xlim(1960, 2026)
    fig.supylabel("Records per year", fontsize=10)
    axes[-1].set_xticks(range(1960, 2030, 10))
    fig.supxlabel("OBIS, GMR + ~100 NM, location error ≤ 5 km. Same y-axis in every panel.",
                  fontsize=7, color="0.35")
    fig.savefig(OUT / "species_records.png", dpi=200)


def enso_episodes(oni, start, end):
    """Consecutive El Niño / La Niña months between start and end, as text (for the slides)."""
    sub = oni.loc[start:end, "phase"]
    runs = (sub != sub.shift()).cumsum()
    return [f"{grp.iloc[0]}: {grp.index[0]:%Y-%m} to {grp.index[-1]:%Y-%m}"
            for _, grp in sub.groupby(runs) if grp.iloc[0] != "Neutral"]


if __name__ == "__main__":
    assert enso_phase([0.6] * 5 + [0.4]) == ["El Niño"] * 5 + ["Neutral"]
    assert enso_phase([-0.6] * 4) == ["Neutral"] * 4
    assert enso_phase([-0.5] * 5 + [0.5] * 5) == ["La Niña"] * 5 + ["El Niño"] * 5

    OUT.mkdir(parents=True, exist_ok=True)
    records_figure()
    if "--records" in sys.argv:  # only the species-records figure (no GFW data needed)
        sys.exit()
    oni = load_oni()
    map_figure()
    series_figure(oni)

    effort = pd.read_parquet(DATA / "final_esfuerzo_rmg.parquet")
    print(f"Total visible hours: {effort['hours'].sum():,.0f} | ECU share: "
          f"{100 * effort.loc[effort['flag'] == 'ECU', 'hours'].sum() / effort['hours'].sum():.2f} %")
    print("ENSO episodes 2017-2026:", *enso_episodes(oni, "2017-01-01", "2026-12-01"), sep="\n  ")
    print("Latest ONI seasons:", oni[["season", "anom"]].tail(3).to_string(), sep="\n")
