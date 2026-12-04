import os
import sys
import numpy as np
import xarray as xr
import pandas as pd
import holoviews as hv
import geoviews.feature as gf
import geoviews as gv
from scipy.stats import ttest_ind
import geopandas as gpd
from cartopy import crs
import xesmf as xe
from shapely.ops import clip_by_rect
import matplotlib.ticker as ticker
from scipy.stats import false_discovery_control, ttest_ind

# Se carga el motor gráfico de Geoviews.
gv.extension("matplotlib")
gv.output(size = 600)

def hook(plot, element):
    cax = plot.handles["cax"]
    ax = plot.handles["axis"]
    bbox = ax.get_position()
    l, b, w, h = bbox.x0, bbox.y0, bbox.width, bbox.height
    cax.set_position([l, 0.8*b, w, 0.05*h])

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

path_m = "/home/rodr/Datos/Mapas/"
map_dir = ["DominioSHAPEFILE", "mun23gw", "dest23gw", "ne_10m_graticules_1" ] 
path_map = [path_m + x for x in map_dir]

# Cargamos los municipios y mapas.
mega_shp = gpd.read_file( path_map[0],
    encoding = "utf-8" ).dissolve()
# Límites del país con padding.
bounds = tuple(mega_shp.buffer(0.1).total_bounds)
#bounds = (xlim[0], ylim[0], xlim[1], ylim[1])
mega = gv.Path(mega_shp).opts( linewidth = 4, color = "k",
    projection = crs.Mercator() )
# Cargamos los municipios y mapas.
mun = gpd.read_file( path_map[1],
    encoding = "utf-8" )[["NOMGEO", "geometry"]]
mun["geometry"] = mun["geometry"].apply( clip_by_rect, args = bounds )
mun = mun[~mun["geometry"].is_empty]
mun = gv.Path(mun).opts( linewidth = 0.25, color = "k",
    projection = crs.Mercator() )
# Divisiones estatales.
states = gpd.read_file( path_map[2],
    encoding = "utf-8" )[["NOMGEO", "geometry"]]
states["geometry"] = states["geometry"].apply( clip_by_rect, args = bounds )
states = states[~states["geometry"].is_empty]
states = gv.Path(states).opts( linewidth = 1.5, color = "k",
    projection = crs.Mercator() )
# lineas de latitud y longitud
grid = gpd.read_file( path_map[3] )[ ["display", "geometry"] ]
grid["geometry"] = grid["geometry"].apply( clip_by_rect, args = bounds )
grid = grid[~grid["geometry"].is_empty]
grid = gv.Path( grid ).opts( linewidth = 1, color = "k",
    linestyle = "dashdot", projection = crs.Mercator() )
lines = ( states * grid * mun * mega )

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = "_PV"
v = "P_mp"
title_0 = "PV generation"
clim = (-4, 4)
units = "%"

# Escenario
scn = ["2040_2060sinCUS", "2040_2060"]

# Cargamos los datos diarios
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])[[v]]
ds_2_t = xr.open_dataset(dir_r[1])[[v]]

# 1. Resample daily data to annual sums so samples are independent
ds_1_yr = ds_1_t.resample({"XTIME": "YS"}).sum()
ds_2_yr = ds_2_t.resample({"XTIME": "YS"}).sum()

# 2. Run Student's t-test on annual values (Welch's t-test with equal_var=False is safest)
_, p_vals = ttest_ind(
    ds_1_yr[v].values, ds_2_yr[v].values, axis=0, equal_var=False
)

# 3. Assign p-values to a spatial DataArray and clip to your shapefile FIRST
da_p = xr.DataArray(
    p_vals,
    coords={
        "XLAT": ds_1_t["XLAT"].isel(west_east=0).values,
        "XLONG": ds_1_t["XLONG"].isel(south_north=0).values,
    },
    dims=["XLAT", "XLONG"],
    name=v,
)
da_p = da_p.rio.set_spatial_dims(x_dim="XLONG", y_dim="XLAT").rio.write_crs(
    mega_shp.crs
)
da_p_clipped = da_p.rio.clip(mega_shp.geometry)

# 4. Apply Benjamini-Hochberg FDR only to valid (non-NaN) grid cells inside the shapefile
p_flat = da_p_clipped.values.ravel()
valid_mask = ~np.isnan(p_flat)

p_fdr_flat = np.full_like(p_flat, np.nan)
p_fdr_flat[valid_mask] = false_discovery_control(
    p_flat[valid_mask], method="bh"
)

da_p_fdr = da_p_clipped.copy(data=p_fdr_flat.reshape(da_p_clipped.shape))

# 5. Identify non-significant points (p_fdr > 0.05 or 0.10) for hatching
# Note: Wilks (2016) recommends alpha_FDR = 0.10 when targeting a global 0.05 level on correlated fields
alpha_fdr = 0.10
ds_i = xr.where(
    da_p_fdr.notnull(), xr.where(da_p_fdr > alpha_fdr, 1.0, 0.0), np.nan
).to_dataset(name=v)

# Convert to points for GeoViews hatching (matches your existing logic)
table = ds_i.to_dataframe().reset_index()
table = table[table[v] == 1]
table = table[
    (table["XLAT"] < bounds[3])
    & (table["XLAT"] > bounds[1])
    & (table["XLONG"] < bounds[2])
    & (table["XLONG"] > bounds[0])
]
hatch = gv.Points(table, kdims=["XLONG", "XLAT"], vdims=v).opts(
    color="k", s=10, alpha=1.0
)

print(
    f"% of significant points (FDR): {(100 * (1 - ds_i[v].mean())).values:.2f}%"
)

# Graficamos el cambio
ds_1 = ds_1_yr.mean("XTIME")
ds_2 = ds_2_yr.mean("XTIME")
ds_p = 100 * (ds_2 - ds_1) / ds_1
ds_p["XLONG"] = ds_p["XLONG"].isel(south_north=0)
ds_p["XLAT"] = ds_p["XLAT"].isel(west_east=0)
ds_p = ds_p.swap_dims({"south_north":"XLAT", "west_east":"XLONG"})
ds_p = ds_p.rename_vars({v: units})
ds_p = ds_p.rio.set_spatial_dims(
    x_dim="XLONG", y_dim="XLAT").rio.write_crs(mega_shp.crs)
title = "2006-2050"
ds_p = ds_p.rio.clip(mega_shp.geometry)
opt = { "colorbar": True, "cmap": "bwr", "projection": crs.Mercator(),
"fontscale": 5, "yticks": 4, "xticks": 5, "clim":clim, "title": title,
"colorbar_opts": {"format": "{x:,.0f}", "ticks":ticker.MultipleLocator(1)}}
a = gv.QuadMesh(gv.Dataset(ds_p, ["XLONG", "XLAT"],
    vdims = units)).options(**opt)
img_1 = a * hatch * lines

ds_p.to_dataframe()[[units]].describe(
    ).style.format(thousands=",", precision=2)

ds_p = ds_p.rename({"%": "pct_change"})
ds_p.to_netcdf("../data/figure_s3a.nc")
table.to_csv("../data/figure_s3a.csv")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = "_max"
v = "P_mp"
title_0 = "peak generation"
clim = (-1.8, 1.8)
units = "%"

# Escenario
scn = ["2040_2060sinCUS", "2040_2060"]

# Cargamos los datos diarios
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])[[v]]
ds_2_t = xr.open_dataset(dir_r[1])[[v]]

# 1. Resample daily data to annual sums so samples are independent
ds_1_yr = ds_1_t.resample({"XTIME": "YS"}).sum()
ds_2_yr = ds_2_t.resample({"XTIME": "YS"}).sum()

# 2. Run Student's t-test on annual values (Welch's t-test with equal_var=False is safest)
_, p_vals = ttest_ind(
    ds_1_yr[v].values, ds_2_yr[v].values, axis=0, equal_var=False
)

# 3. Assign p-values to a spatial DataArray and clip to your shapefile FIRST
da_p = xr.DataArray(
    p_vals,
    coords={
        "XLAT": ds_1_t["XLAT"].isel(XTIME=0, west_east=0).values,
        "XLONG": ds_1_t["XLONG"].isel(XTIME=0, south_north=0).values,
    },
    dims=["XLAT", "XLONG"],
    name=v,
)
da_p = da_p.rio.set_spatial_dims(x_dim="XLONG", y_dim="XLAT").rio.write_crs(
    mega_shp.crs
)
da_p_clipped = da_p.rio.clip(mega_shp.geometry)

# 4. Apply Benjamini-Hochberg FDR only to valid (non-NaN) grid cells inside the shapefile
p_flat = da_p_clipped.values.ravel()
valid_mask = ~np.isnan(p_flat)

p_fdr_flat = np.full_like(p_flat, np.nan)
p_fdr_flat[valid_mask] = false_discovery_control(
    p_flat[valid_mask], method="bh"
)

da_p_fdr = da_p_clipped.copy(data=p_fdr_flat.reshape(da_p_clipped.shape))

# 5. Identify non-significant points (p_fdr > 0.05 or 0.10) for hatching
# Note: Wilks (2016) recommends alpha_FDR = 0.10 when targeting a global 0.05 level on correlated fields
alpha_fdr = 0.10
ds_i = xr.where(
    da_p_fdr.notnull(), xr.where(da_p_fdr > alpha_fdr, 1.0, 0.0), np.nan
).to_dataset(name=v)

# Convert to points for GeoViews hatching (matches your existing logic)
table = ds_i.to_dataframe().reset_index()
table = table[table[v] == 1]
table = table[
    (table["XLAT"] < bounds[3])
    & (table["XLAT"] > bounds[1])
    & (table["XLONG"] < bounds[2])
    & (table["XLONG"] > bounds[0])
]
hatch = gv.Points(table, kdims=["XLONG", "XLAT"], vdims=v).opts(
    color="k", s=10, alpha=1.0
)

print(
    f"% of significant points (FDR): {(100 * (1 - ds_i[v].mean())).values:.2f}%"
)

# Graficamos el cambio
ds_1 = ds_1_yr.mean("XTIME")
ds_2 = ds_2_yr.mean("XTIME")
ds_p = 100 * (ds_2 - ds_1) / ds_1
ds_p = ds_p.assign_coords(
    XLAT=("south_north", ds_1_t["XLAT"].isel(XTIME=0, west_east=0).values),
    XLONG=("west_east", ds_1_t["XLONG"].isel(XTIME=0, south_north=0).values),
)
ds_p = ds_p.swap_dims({"south_north": "XLAT", "west_east": "XLONG"})
ds_p = ds_p.rename_vars({v: units})
ds_p = ds_p.rio.set_spatial_dims(
    x_dim="XLONG", y_dim="XLAT").rio.write_crs(mega_shp.crs)
title = "2006-2085"
ds_p = ds_p.rio.clip(mega_shp.geometry)
opt = { "colorbar": True, "cmap": "bwr", "projection": crs.Mercator(),
"fontscale": 5, "yticks": 4, "xticks": 5, "clim":clim, "title": title,
"colorbar_opts": {"format": "{x:,.0f}", "ticks":ticker.MultipleLocator(1)}}
a = gv.QuadMesh(gv.Dataset(ds_p, ["XLONG", "XLAT"],
    vdims = units)).options(**opt)
img_2 = a * hatch * lines

ds_p.to_dataframe()[[units]].describe(
    ).style.format(thousands=",", precision=2)

ds_p = ds_p.rename({"%": "pct_change"})
ds_p.to_netcdf("../data/figure_s3b.nc")
table.to_csv("../data/figure_s3b.csv")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = "_max"
v = "perc_morning"
title_0 = "% of morning generation"
clim = (-1.5, 1.5)
units = "%"

# Escenario
scn = ["2040_2060sinCUS", "2040_2060"]

# Cargamos los datos diarios
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])[[v]]
ds_2_t = xr.open_dataset(dir_r[1])[[v]]

# 1. Resample daily data to annual sums so samples are independent
ds_1_yr = ds_1_t.resample({"XTIME": "YS"}).sum()
ds_2_yr = ds_2_t.resample({"XTIME": "YS"}).sum()

# 2. Run Student's t-test on annual values (Welch's t-test with equal_var=False is safest)
_, p_vals = ttest_ind(
    ds_1_yr[v].values, ds_2_yr[v].values, axis=0, equal_var=False
)

# 3. Assign p-values to a spatial DataArray and clip to your shapefile FIRST
da_p = xr.DataArray(
    p_vals,
    coords={
        "XLAT": ds_1_t["XLAT"].isel(XTIME=0, west_east=0).values,
        "XLONG": ds_1_t["XLONG"].isel(XTIME=0, south_north=0).values,
    },
    dims=["XLAT", "XLONG"],
    name=v,
)
da_p = da_p.rio.set_spatial_dims(x_dim="XLONG", y_dim="XLAT").rio.write_crs(
    mega_shp.crs
)
da_p_clipped = da_p.rio.clip(mega_shp.geometry)

# 4. Apply Benjamini-Hochberg FDR only to valid (non-NaN) grid cells inside the shapefile
p_flat = da_p_clipped.values.ravel()
valid_mask = ~np.isnan(p_flat)

p_fdr_flat = np.full_like(p_flat, np.nan)
p_fdr_flat[valid_mask] = false_discovery_control(
    p_flat[valid_mask], method="bh"
)

da_p_fdr = da_p_clipped.copy(data=p_fdr_flat.reshape(da_p_clipped.shape))

# 5. Identify non-significant points (p_fdr > 0.05 or 0.10) for hatching
# Note: Wilks (2016) recommends alpha_FDR = 0.10 when targeting a global 0.05 level on correlated fields
alpha_fdr = 0.10
ds_i = xr.where(
    da_p_fdr.notnull(), xr.where(da_p_fdr > alpha_fdr, 1.0, 0.0), np.nan
).to_dataset(name=v)

# Convert to points for GeoViews hatching (matches your existing logic)
table = ds_i.to_dataframe().reset_index()
table = table[table[v] == 1]
table = table[
    (table["XLAT"] < bounds[3])
    & (table["XLAT"] > bounds[1])
    & (table["XLONG"] < bounds[2])
    & (table["XLONG"] > bounds[0])
]
hatch = gv.Points(table, kdims=["XLONG", "XLAT"], vdims=v).opts(
    color="k", s=10, alpha=1.0
)

print(
    f"% of significant points (FDR): {(100 * (1 - ds_i[v].mean())).values:.2f}%"
)

# Graficamos el cambio
ds_1 = ds_1_yr.mean("XTIME")
ds_2 = ds_2_yr.mean("XTIME")
ds_p = 100 * (ds_2 - ds_1) / ds_1
ds_p = ds_p.assign_coords(
    XLAT=("south_north", ds_1_t["XLAT"].isel(XTIME=0, west_east=0).values),
    XLONG=("west_east", ds_1_t["XLONG"].isel(XTIME=0, south_north=0).values),
)
ds_p = ds_p.swap_dims({"south_north": "XLAT", "west_east": "XLONG"})
ds_p = ds_p.rename_vars({v: units})
ds_p = ds_p.rio.set_spatial_dims(
    x_dim="XLONG", y_dim="XLAT").rio.write_crs(mega_shp.crs)
title = "2006-2085"
ds_p = ds_p.rio.clip(mega_shp.geometry)
opt = { "colorbar": True, "cmap": "bwr", "projection": crs.Mercator(),
"fontscale": 5, "yticks": 4, "xticks": 5, "clim":clim, "title": title,
"colorbar_opts": {"format": "{x:,.0f}", "ticks":ticker.MultipleLocator(1)}}
a = gv.QuadMesh(gv.Dataset(ds_p, ["XLONG", "XLAT"],
    vdims = units)).options(**opt)
img_3 = a * hatch * lines

ds_p.to_dataframe()[[units]].describe(
    ).style.format(thousands=",", precision=2)

ds_p = ds_p.rename({"%": "pct_change"})
ds_p.to_netcdf("../data/figure_s3c.nc")
table.to_csv("../data/figure_s3c.csv")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = ""
v = "GHI"
title_0 = "global horizontal irradiance"
clim = (-4, 4)
units = "%"

# Escenario
scn = ["2040_2060sinCUS", "2040_2060"]

# Cargamos los datos diarios
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])[[v]]
ds_2_t = xr.open_dataset(dir_r[1])[[v]]

# 1. Resample daily data to annual sums so samples are independent
ds_1_yr = ds_1_t.resample({"XTIME": "YS"}).sum()
ds_2_yr = ds_2_t.resample({"XTIME": "YS"}).sum()

# 2. Run Student's t-test on annual values (Welch's t-test with equal_var=False is safest)
_, p_vals = ttest_ind(
    ds_1_yr[v].values, ds_2_yr[v].values, axis=0, equal_var=False
)

# 3. Assign p-values to a spatial DataArray and clip to your shapefile FIRST
da_p = xr.DataArray(
    p_vals,
    coords={
        "XLAT": ds_1_t["XLAT"].isel(west_east=0).values,
        "XLONG": ds_1_t["XLONG"].isel(south_north=0).values,
    },
    dims=["XLAT", "XLONG"],
    name=v,
)
da_p = da_p.rio.set_spatial_dims(x_dim="XLONG", y_dim="XLAT").rio.write_crs(
    mega_shp.crs
)
da_p_clipped = da_p.rio.clip(mega_shp.geometry)

# 4. Apply Benjamini-Hochberg FDR only to valid (non-NaN) grid cells inside the shapefile
p_flat = da_p_clipped.values.ravel()
valid_mask = ~np.isnan(p_flat)

p_fdr_flat = np.full_like(p_flat, np.nan)
p_fdr_flat[valid_mask] = false_discovery_control(
    p_flat[valid_mask], method="bh"
)

da_p_fdr = da_p_clipped.copy(data=p_fdr_flat.reshape(da_p_clipped.shape))

# 5. Identify non-significant points (p_fdr > 0.05 or 0.10) for hatching
# Note: Wilks (2016) recommends alpha_FDR = 0.10 when targeting a global 0.05 level on correlated fields
alpha_fdr = 0.10
ds_i = xr.where(
    da_p_fdr.notnull(), xr.where(da_p_fdr > alpha_fdr, 1.0, 0.0), np.nan
).to_dataset(name=v)

# Convert to points for GeoViews hatching (matches your existing logic)
table = ds_i.to_dataframe().reset_index()
table = table[table[v] == 1]
table = table[
    (table["XLAT"] < bounds[3])
    & (table["XLAT"] > bounds[1])
    & (table["XLONG"] < bounds[2])
    & (table["XLONG"] > bounds[0])
]
hatch = gv.Points(table, kdims=["XLONG", "XLAT"], vdims=v).opts(
    color="k", s=10, alpha=1.0
)

print(
    f"% of significant points (FDR): {(100 * (1 - ds_i[v].mean())).values:.2f}%"
)

# Graficamos el cambio
ds_1 = ds_1_yr.mean("XTIME")
ds_2 = ds_2_yr.mean("XTIME")
ds_p = 100 * (ds_2 - ds_1) / ds_1
ds_p["XLONG"] = ds_p["XLONG"].isel(south_north=0)
ds_p["XLAT"] = ds_p["XLAT"].isel(west_east=0)
ds_p = ds_p.swap_dims({"south_north":"XLAT", "west_east":"XLONG"})
ds_p = ds_p.rename_vars({v: units})
ds_p = ds_p.rio.set_spatial_dims(
    x_dim="XLONG", y_dim="XLAT").rio.write_crs(mega_shp.crs)
title = "2006-2085"
ds_p = ds_p.rio.clip(mega_shp.geometry)
opt = { "colorbar": True, "cmap": "bwr", "projection": crs.Mercator(),
"fontscale": 5, "yticks": 4, "xticks": 5, "clim":clim, "title": title,
"colorbar_opts": {"format": "{x:,.0f}", "ticks":ticker.MultipleLocator(1)}}
a = gv.QuadMesh(gv.Dataset(ds_p, ["XLONG", "XLAT"],
    vdims = units)).options(**opt)
img_4 = a * hatch * lines

ds_p.to_dataframe()[[units]].describe(
    ).style.format(thousands=",", precision=2)

ds_p = ds_p.rename({"%": "pct_change"})
ds_p.to_netcdf("../data/figure_s3d.nc")
table.to_csv("../data/figure_s3d.csv")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

import holoviews as hv

# 1. Replace the Jupyter '%%opts Layout' magic with standard Python .opts()
layout = (img_1+img_2+img_3+img_4).opts(
    hv.opts.Layout(
        hspace=0.3,
        sublabel_format="",
        sublabel_position=(0, 0),
        title=f"Change in {title_0}",
        show_title=True,
        fontsize={"title": 12 * 5},
    )
).cols(2)


# 2. Save the figure directly to a file (PNG, PDF, or SVG)
hv.save(layout, "../figures/figure_s3.png", dpi=300)
