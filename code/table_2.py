import os
import sys
import numpy as np
import xarray as xr
import pandas as pd
import geopandas as gpd
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
from scipy.interpolate import CubicSpline
from scipy.integrate import simpson


path_m = "/home/rodr/Datos/Mapas/"
map_dir = ["DominioSHAPEFILE", "mun23gw", "dest23gw", "ne_10m_graticules_1" ] 
path_map = [path_m + x for x in map_dir]

# Cargamos los municipios y mapas.
mega_shp = gpd.read_file( path_map[0],
    encoding = "utf-8" ).dissolve()
# Límites del país con padding.
bounds = tuple(mega_shp.buffer(0.1).total_bounds)
#bounds = (xlim[0], ylim[0], xlim[1], ylim[1])


f_name = ("/home/rodr/buffalo/rodr/WRF/2080_2089/"
    + "2080_2089/zSalidaIRainWRF_2089_10-12.nc")
height = xr.open_dataset(f_name)[["HGT"]].isel({"XTIME": 0})
height["XLAT"] = height["XLAT"].isel({"west_east": 0})
height["XLONG"] = height["XLONG"].isel({"south_north": 0})
height = height.rename({"XLONG": "longitude", "XLAT": "latitude"}
    ).swap_dims({"south_north": "latitude", "west_east": "longitude"})
height = height.rio.set_spatial_dims(
    x_dim="longitude", y_dim="latitude").rio.write_crs(mega_shp.crs)
var = "HGT"

n_var = "Elevation [masl]"
ds_v = (height[[var]]).rename_vars({var: n_var})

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

var = "CUS"
urban = urban.where(urban>0, np.nan, xr.full_like(urban, fill_value=1))


# Valor a comparar
comp = "_PV"
# Escenario
scn = ["1985_2014", "2040_2060", "2080_2089"]
legend = ["1998-2014", "2040-2060", "2080-2089"]
alpha=[0.1, 0.1, 0.1]
colors=["r", "b", "k"]

# Cargamos los datos promedio
dir_r  = [f"/datos/rodr/recurso_solar/WRF/{x}/{x}{comp}_hour.nc" for x in scn]
ds=[]
ds2=[]
step=0.25
energy = pd.DataFrame(index=scn, columns=[0.05, 0.5, 0.95])
energy2 = energy.copy()
energy_m = energy.copy()
energy2_m = energy.copy()
for i in range(len(dir_r)):
    if i==0:
        ds_o =  xr.open_dataset(f"{dir_r[i][:-8]}.nc")
        ds_o = ds_o.sel({"XTIME":
            ds_o["XTIME"].dt.year.isin(range(1998, 2015))})
        ds.append(ds_o.groupby(ds_o["XTIME"].dt.hour).mean().copy())
        del ds_o
    else: ds.append(xr.open_dataset(dir_r[i]))
    ds[i]["XLONG"] = ds[i]["XLONG"].isel(south_north=0)
    ds[i]["XLAT"] = ds[i]["XLAT"].isel(west_east=0)
    ds[i] = ds[i].swap_dims({"south_north":"XLAT", "west_east":"XLONG"})
    ds[i] = ds[i].rio.set_spatial_dims(
        x_dim="XLONG", y_dim="XLAT").rio.write_crs(mega_shp.crs)
    ds[i][var] = (["XLAT", "XLONG"], urban[var].data)
    ds[i] = ds[i].rio.clip(mega_shp.geometry)
    ds[i] = ds[i].to_dataframe().dropna()
    ds2.append(ds[i][ds[i][var]==i+1].copy())
    ds[i] = ds[i].reset_index().groupby(
        "hour").quantile([0.05, 0.5, 0.95])[["P_mp"]]
    ds[i] = ds[i].reset_index(level=1)
    ds[i].index = (ds[i].index - 6)%24
    ds[i] = ds[i].sort_index().pivot(columns="level_1")
    df = pd.DataFrame(index=np.arange(0, 24, step), columns=[0.05, 0.5, 0.95])
    for c in df.columns:
        df[c] = CubicSpline(ds[i].index, ds[i][[('P_mp', c)]].values[:, 0]
            ).__call__(df.index)
    df = df.where(df>0, 0)
    print(f"Max hour: {scn[i]}")
    print("Entire megalopolis")
    if i==0: 
        df_0 = df.copy()
        print(df_0.max())
        print(df_0.idxmax())
    else: 
        print(100*df.max()/df_0.max()-100)
        print(df.idxmax()-df_0.idxmax())
    
    ds2[i] = ds2[i].reset_index().groupby(
        "hour").quantile([0.05, 0.5, 0.95])[["P_mp"]]
    ds2[i] = ds2[i].reset_index(level=1)
    ds2[i].index = (ds2[i].index - 6)%24
    ds2[i] = ds2[i].sort_index().pivot(columns="level_1")
    df2 = pd.DataFrame(index=np.arange(0, 24, step), columns=[0.05, 0.5, 0.95])
    for c in df2.columns:
        df2[c] = CubicSpline(ds2[i].index, ds2[i][[('P_mp', c)]].values[:, 0]
            ).__call__(df2.index)
    df2 = df2.where(df2>0, 0)
    print("Urbanized regions")
    if i==0: 
        df2_0 = df2.copy()
        print(df2_0.max())
        print(df2_0.idxmax())
    else: 
        print(100*df2.max()/df2_0.max()-100)
        print(df2.idxmax()-df2_0.idxmax())
    print()

    for n in [0.05, 0.5, 0.95]:
        energy.loc[scn[i], n] = simpson(y=df[n], x=df.index)
        energy2.loc[scn[i], n] = simpson(y=df2[n], x=df2.index)
        energy_m.loc[scn[i], n] = ( 100 
            * simpson(y=df.loc[:12-step, n], x=df.loc[:12-step].index)
            / simpson(y=df.loc[:, n], x=df.loc[:].index))
        energy2_m.loc[scn[i], n] = ( 100
            * simpson(y=df2.loc[:12-step, n], x=df2.loc[:12-step].index)
            / simpson(y=df2.loc[:, n], x=df2.loc[:].index))

energy.iloc[1:] = 100*energy.iloc[1:]/energy.iloc[0]-100
energy2.iloc[1:] = 100*energy2.iloc[1:]/energy2.iloc[0]-100
energy_m.iloc[1:] = energy_m.iloc[1:] - energy_m.iloc[0]
energy2_m.iloc[1:] = energy2_m.iloc[1:] - energy2_m.iloc[0]
print()
print("PV generation")
print("Entire megalopolis")
print(energy)
print("Urbanized regions")
print(energy2)
print()
print("% morning generation")
print("Entire megalopolis")
print(energy_m)
print("Urbanized regions")
print(energy2_m)

energy.to_csv("../data/table_2a.csv")
energy2.to_csv("../data/table_2b.csv")
energy_m.to_csv("../data/table_2c.csv")
energy2_m.to_csv("../data/table_2d.csv")