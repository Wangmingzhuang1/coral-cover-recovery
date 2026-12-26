"""Figure 1A 大堡礁 144 个独立 LTMP 礁区斜轴地图（全英文、Times New Roman）。"""
from __future__ import annotations

import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

from data_sources import RAW, load_compound_exposure, load_reef_sites

DATA_DIR = str(RAW)


def get_reef_map_data() -> pd.DataFrame:
    sites = load_reef_sites().rename(columns={"latitude": "lat", "longitude": "lon"}).copy()
    comp = load_compound_exposure()
    comp = comp[comp["aims_year"] <= 2025].copy()
    sev_heat = comp.groupby("reef_key")["heat_sev"].sum()
    mod_heat = comp.groupby("reef_key")["heat_mod"].sum()
    sev_dist = comp.groupby("reef_key")["severe_disturbance"].sum()
    sites["severe_heat_years"] = sites["reef_key"].map(sev_heat).fillna(0)
    sites["moderate_heat_years"] = sites["reef_key"].map(mod_heat).fillna(0)
    sites["severe_disturbance_years"] = sites["reef_key"].map(sev_dist).fillna(0)
    sites["platform_label"] = np.select(
        [sites["in_photo"] & sites["in_manta"], sites["in_photo"], sites["in_manta"]],
        ["Both (n = 65)", "Photo only (n = 27)", "Manta only (n = 52)"],
        default="Other",
    )
    return sites


def draw_map_panel(ax, sites: pd.DataFrame, color_col: str, cmap: str, cbar_label: str, panel_letter: str = "") -> None:
    """绘制正北朝上、竖版狭长大堡礁空间分布图（144 个 LTMP 独立礁区）。"""
    lon_min, lon_max, lat_min, lat_max = 141.6, 154.2, -25.0, -9.8
    extent = [lon_min, lon_max, lat_min, lat_max]
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor("#edf4f7")

    nrm_shp = os.path.join(DATA_DIR, "NRM_Terrestrial_and_Marine_Regions_GBR_GDA20", "NRM_Terrestrial_and_Marine_Regions_GBR_GDA20.shp")
    if os.path.exists(nrm_shp):
        nrm = gpd.read_file(nrm_shp).to_crs(4326)
        nrm["geometry"] = nrm.geometry.make_valid().simplify(0.005, preserve_topology=True).make_valid()
        nrm = nrm[~nrm.geometry.is_empty]
        ax.add_geometries(nrm.geometry, crs=ccrs.PlateCarree(), facecolor="none", edgecolor="#949494", linestyle=":", linewidth=0.45, zorder=2, alpha=0.55)

    reef_shp = os.path.join(DATA_DIR, "Great_Barrier_Reef_Features", "Great_Barrier_Reef_Features.shp")
    if os.path.exists(reef_shp):
        rf = gpd.read_file(reef_shp).to_crs(4326)
        rf["geometry"] = rf.geometry.make_valid().simplify(0.004, preserve_topology=True).make_valid()
        rf = rf[~rf.geometry.is_empty]
        reefs_poly = rf[rf["FEAT_NAME"].isin(["Reef", "Cay", "Sand", "Rock"])]
        land_poly = rf[rf["FEAT_NAME"].isin(["Mainland", "Island"])]
        if not reefs_poly.empty:
            ax.add_geometries(reefs_poly.geometry, crs=ccrs.PlateCarree(), facecolor="#74c7bb", edgecolor="none", alpha=0.45, zorder=1)
        if not land_poly.empty:
            ax.add_geometries(land_poly.geometry, crs=ccrs.PlateCarree(), facecolor="#eef2ea", edgecolor="#3d3d3d", linewidth=0.5, zorder=4)
    else:
        ax.add_geometries(
            list(cfeature.LAND.intersecting_geometries([lon_min - 2, lon_max + 2, lat_min - 2, lat_max + 2])),
            crs=ccrs.PlateCarree(),
            facecolor="#eef2ea",
            edgecolor="#3d3d3d",
            linewidth=0.5,
            zorder=4,
        )

    sc = ax.scatter(
        sites["lon"],
        sites["lat"],
        c=sites[color_col],
        cmap=cmap,
        s=15,
        edgecolors="#1f1f1f",
        linewidths=0.28,
        alpha=0.92,
        zorder=10,
        transform=ccrs.PlateCarree(),
    )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.4,
        color="#9cabb2",
        alpha=0.55,
        linestyle=":",
        xlocs=[144, 148, 152],
        ylocs=[-24, -20, -16, -12],
        zorder=5,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 6.5, "color": "#222222"}
    gl.ylabel_style = {"size": 6.5, "color": "#222222"}

    # 正北指北针放在东北角海面空白处
    ax.annotate(
        "",
        xy=(0.90, 0.93),
        xytext=(0.90, 0.84),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=0.95, color="#111111"),
        zorder=20,
    )
    ax.text(0.90, 0.945, "N", transform=ax.transAxes, fontsize=7.5, fontweight="bold", ha="center", va="bottom", zorder=20)

    # Colorbar 置于左下昆士兰内陆区（无礁区），零遮挡
    cax = ax.inset_axes([0.07, 0.08, 0.44, 0.024])
    cbar = ax.figure.colorbar(sc, cax=cax, orientation="horizontal")
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
    cbar.set_label(cbar_label, fontsize=6.4, labelpad=2.5)
    cbar.ax.tick_params(labelsize=6.0, length=2, pad=1.5)
    cbar.ax.xaxis.set_label_position("top")

    if panel_letter:
        ax.text(0.03, 0.97, str(panel_letter).upper(), transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
