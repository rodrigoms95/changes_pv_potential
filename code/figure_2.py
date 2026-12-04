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

# Elevación

f_name = ("/home/rodr/buffalo/rodr/WRF/2080_2089/"
    + "2080_2089/zSalidaIRainWRF_2089_10-12.nc")
height = xr.open_dataset(f_name)[["HGT"]].isel({"XTIME": 0})
height["XLAT"] = height["XLAT"].isel({"west_east": 0})
height["XLONG"] = height["XLONG"].isel({"south_north": 0})
height = height.rename({"XLONG": "longitude", "XLAT": "latitude"}
    ).swap_dims({"south_north": "latitude", "west_east": "longitude"})
height = height.rio.set_spatial_dims(
    x_dim="longitude", y_dim="latitude").rio.write_crs(mega_shp.crs)
#height = height.rio.clip(mega_shp.geometry)

# Opciones de graficado.
opt = { "colorbar": True, "cmap": "terrain", "projection": crs.Mercator(),
    "fontscale": 5, "yticks": 4, "xticks": 5, "clim":(0, 5000),
    "title": "Elevation", "colorbar_opts": {"format": "{x:,.0f}"}
    }
var = "HGT"

n_var = "Elevation [masl]"
ds_v = (height[[var]]).rename_vars({var: n_var})
gv_ds = gv.Dataset(ds_v, kdims = ["longitude", "latitude"], vdims = n_var)
GHI = gv_ds.to(gv.Image, ["longitude", "latitude"], rtol = 1e-5).opts(**opt)
img_elev = GHI * lines
#img_elev

ds_v.to_netcdf("../data/figure_2a.nc")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

# Zonas urbanizadas
f_urban_0="/datos/rodr/WRF/Miroc6/Urbano/z_Msk_Rural_1985_2014.nc"
urban_pre=xr.open_dataset(f_urban_0).fillna(-1).isel({"Times":0})
urban_pre=urban_pre.where(urban_pre==1,xr.zeros_like(urban_pre),
    xr.full_like(urban_pre, fill_value=1))
urban = height.rename_vars({"HGT": "CUS"}).copy()
urban["CUS"].values = urban_pre["CUS"].values

f_urban_1="/datos/rodr/WRF/Miroc6/Urbano/z_Msk_Rural_2040_2060.nc"
urban_pre=xr.open_dataset(f_urban_1).fillna(-1).isel({"Times":0})
urban_pre=urban_pre.where(urban_pre==1,xr.zeros_like(urban_pre),
    xr.full_like(urban_pre, fill_value=2))
urban["CUS"].values += urban_pre["CUS"].values

f_urban_2="/datos/rodr/WRF/Miroc6/Urbano/z_Msk_Rural_2080_2100.nc"
urban_pre=xr.open_dataset(f_urban_2).fillna(-1).isel({"Times":0})
urban_pre=urban_pre.where(urban_pre==1,xr.zeros_like(urban_pre),
    xr.full_like(urban_pre, fill_value=3))
urban["CUS"].values += urban_pre["CUS"].values

# Opciones de graficado.
opt = { "colorbar": False, "color_levels":4, "projection": crs.Mercator(),
    "fontscale":5, "yticks":4, "xticks":5,
    "cmap":["pink", "red", "darkred", "white"],
    "title": "Urbanization"}
var = "CUS"

n_var = "Urban areas"
ds_v = (urban[[var]]).rename_vars({var: n_var})
gv_ds = gv.Dataset(ds_v, kdims = ["longitude", "latitude"], vdims = n_var)
GHI = gv_ds.to(gv.Image, ["longitude", "latitude"], rtol = 1e-5).opts(**opt)
img_urb = GHI * lines
#img_urb

ds_v.to_netcdf("../data/figure_2b.nc")

###############################################################################
#------------------------------------------------------------------------------
###############################################################################

import holoviews as hv

# 1. Replace the Jupyter '%%opts Layout' magic with standard Python .opts()
layout = (img_elev+img_urb).opts(
    hv.opts.Layout(
        hspace=0.375,
        sublabel_format="",
        sublabel_position=(0, 0),
        show_title=True,
        fontsize={"title": 12 * 5},
    )
).cols(2)


# 2. Save the figure directly to a file (PNG, PDF, or SVG)
hv.save(layout, "../figures/figure_2.png", dpi=300)