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
comp = ""
# Escenario
scn = ["NSRDB"]
vars = ["GHI"]

# Cargamos los datos promedio
#dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}_mean.nc" for x in scn]
#ds_1 = xr.open_dataset(dir_r[0])
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1 = xr.open_dataset(dir_r[0])[vars]/1000
ds_1 = ds_1.sel({"time": ds_1.time.dt.year.isin(range(1998, 2015))}
    ).resample({"time":"YS"}).sum().mean("time")

# Graficamos
clim = [(1600, 2400)]
title = ["Global horizontal irradiance"]
units = ["MWh/m²-year"]
for i, v in enumerate(vars):
    opt = { "colorbar": True, "cmap": "inferno", "projection": crs.Mercator(),
    "fontscale": 5, "yticks": 4, "xticks": 5,
    "title": title[i], "colorbar_opts": {"format": "{x:,.0f}"}
    }
    # Graficamos el cambio
    ds_p = ds_1
    ds_p = ds_p.rename_vars({v: units[i]})
    a = gv.QuadMesh(gv.Dataset(ds_p, ["lon", "lat"],
        vdims = units[i])).options(**opt)
    img_1 = a * lines

ds_1.to_netcdf("../data/figure_s2a.nc")
ds_2 = ds_1.rio.set_spatial_dims(
    x_dim="lon", y_dim="lat").rio.write_crs(mega_shp.crs)
ds_2 = ds_2.rio.clip(mega_shp.geometry)
print(ds_2.to_dataframe()[vars].describe())

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = "_max"
# Escenario
scn = ["NSRDB"]
# Graficamos
vars = ["P_mp"]

# Cargamos los datos promedio
dir_r  = [
    f"/datos/rodr/recurso_solar/WRF/{x}/{x}_PV_mean.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])
# Cargamos los datos promedio
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1 = xr.open_dataset(dir_r[0])[vars]
ds_1 = ds_1.sel({"time": ds_1.time.dt.year.isin(range(1998, 2015))}
    ).mean("time")
ds_1["lat"] = ds_1_t["lat"]
ds_1["lon"] = ds_1_t["lon"]

# Graficamos
vars = ["P_mp"]
clim = [(0.45, 0.775)]
title = ["Peak generation"]
units = ["kW/kWp"]
for i, v in enumerate(vars):
    opt = { "colorbar": True, "cmap": "inferno", "projection": crs.Mercator(),
    "fontscale": 5, "yticks": 4, "xticks": 5,
    "title": title[i], "colorbar_opts": {"format": "{x:,.3f}"}
    }
    # Graficamos el cambio
    ds_p = ds_1
    ds_p = ds_p.rename_vars({v: units[i]})
    a = gv.QuadMesh(gv.Dataset(ds_p, ["lon", "lat"],
        vdims = units[i])).options(**opt)
    img_2 = a * lines

ds_1.to_netcdf("../data/figure_s2b.nc")
ds_2 = ds_1.rio.set_spatial_dims(
    x_dim="lon", y_dim="lat").rio.write_crs(mega_shp.crs)
ds_2 = ds_2.rio.clip(mega_shp.geometry)
print(ds_2.to_dataframe()[vars].describe())

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = "_max"
# Escenario
scn = ["NSRDB"]
vars = ["hour"]

# Cargamos los datos promedio
dir_r  = [
    f"/datos/rodr/recurso_solar/WRF/{x}/{x}_PV_mean.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])
# Cargamos los datos promedio
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1 = xr.open_dataset(dir_r[0])[vars]-7
ds_1 = ds_1.sel({"time": ds_1.time.dt.year.isin(range(1998, 2015))}
    ).mean("time")
ds_1["lat"] = ds_1_t["lat"]
ds_1["lon"] = ds_1_t["lon"]

# Graficamos
clim = [(11.2, 12.8)]
title = ["Peak hour"]
units = ["hour"]
for i, v in enumerate(vars):
    opt = { "colorbar": True, "cmap": "inferno", "projection": crs.Mercator(),
    "fontscale": 5, "yticks": 4, "xticks": 5,
    "title": title[i], "colorbar_opts": {"format": "{x:,.1f}"}
    }
    # Graficamos el cambio
    ds_p = ds_1
    ds_p = ds_p.rename_vars({v: units[i]})
    a = gv.QuadMesh(gv.Dataset(ds_p, ["lon", "lat"],
        vdims = units[i])).options(**opt)
    img_3 = a * lines

ds_1.to_netcdf("../data/figure_s2c.nc")
ds_2 = ((ds_1-12)*60).rio.set_spatial_dims(
    x_dim="lon", y_dim="lat").rio.write_crs(mega_shp.crs)
ds_2 = ds_2.rio.clip(mega_shp.geometry)
print(ds_2.to_dataframe()[vars].describe())

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Valor a comparar
comp = "_max"
# Escenario
scn = ["NSRDB"]
vars = ["perc_morning"]

# Cargamos los datos promedio
dir_r  = [
    f"/datos/rodr/recurso_solar/WRF/{x}/{x}_PV.nc" for x in scn]
ds_1_t = xr.open_dataset(dir_r[0])
# Cargamos los datos promedio
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1 = xr.open_dataset(dir_r[0])[vars]*100
ds_1 = ds_1.sel({"time": ds_1.time.dt.year.isin(range(1998, 2015))}
    ).mean("time")
ds_1["lat"] = ds_1_t["lat"]
ds_1["lon"] = ds_1_t["lon"]

# Graficamos
clim = [(38, 51)]
title = ["% of morning generation"]
units = ["%"]
for i, v in enumerate(vars):
    opt = { "colorbar": True, "cmap": "inferno_r", "projection": crs.Mercator(),
    "fontscale": 5, "yticks": 4, "xticks": 5, 
    "title": title[i], "colorbar_opts": {"format": "{x:,.0f}"}
    }
    # Graficamos el cambio
    ds_p = ds_1
    ds_p = ds_p.rename_vars({v: units[i]})
    a = gv.QuadMesh(gv.Dataset(ds_p, ["lon", "lat"],
        vdims = units[i])).options(**opt)
    img_4 = a * lines

ds_1.to_netcdf("../data/figure_s2d.nc")
ds_2 = ds_1.rio.set_spatial_dims(
    x_dim="lon", y_dim="lat").rio.write_crs(mega_shp.crs)
ds_2 = ds_2.rio.clip(mega_shp.geometry)
print(ds_2.to_dataframe()[vars].describe())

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
        title=f"Historical values 1998-2014",
        show_title=True,
        fontsize={"title": 12 * 5},
    )
).cols(2)


# 2. Save the figure directly to a file (PNG, PDF, or SVG)
hv.save(layout, "../figures/figure_s2.png", dpi=300)