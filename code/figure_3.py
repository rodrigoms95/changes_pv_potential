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
# Escenario
scn = ["NSRDB"]

# Cargamos los datos promedio
#dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}_mean.nc" for x in scn]
#ds_1 = xr.open_dataset(dir_r[0])
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}.nc" for x in scn]
ds_1 = xr.open_dataset(dir_r[0])
ds_1 = ds_1.sel({"time": ds_1.time.dt.year.isin(range(1998, 2015))}
    ).resample({"time":"YS"}).sum().mean("time")

# Graficamos
vars = ["P_mp"]
title = ["PV generation, 1998-2014"]
units = ["kWh/kWp-year"]
for i, v in enumerate(vars):
    opt = { "colorbar": True, "cmap": "inferno", "projection": crs.Mercator(),
    "fontscale": 5, "yticks": 4, "xticks": 5, "clim":(1250, 1950),
    "title": title[i], "colorbar_opts": {"format": "{x:,.0f}"}
    }
    # Graficamos el cambio
    ds_p = ds_1
    ds_p = ds_p.rename_vars({v: units[i]})
    a = gv.QuadMesh(gv.Dataset(ds_p, ["lon", "lat"],
        vdims = units[i])).options(**opt)

ds_2 = ds_1.rio.set_spatial_dims(
    x_dim="lon", y_dim="lat").rio.write_crs(mega_shp.crs)
ds_2 = ds_2.rio.clip(mega_shp.geometry)
print(ds_2.to_dataframe()[["P_mp"]].describe())

ds_1.to_netcdf("../data/figure_3.nc")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

import holoviews as hv

# 2. Save the figure directly to a file (PNG, PDF, or SVG)
hv.save(a * lines, "../figures/figure_3.png", dpi=300, size=600)
