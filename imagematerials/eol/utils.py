"""Utilities for the end of life sector."""

import warnings
import pandas as pd
import prism
import xarray as xr

# define interpolation method
def interpolate_eol_rates(
    ds: xr.DataArray,
    anchor_year: int = 2020,
    target_year: int = 2060,
    min_value: float = 0,
    max_value: float = 1,
    full_time: list[int] = None,
    ) -> xr.DataArray:
    """
    Interpolate rates from anchor_year to target_year.
    - Constant before anchor_year
    - Linear interpolation between anchor_year and target_year
    - Constant after target_year
    - Clipped between min_value and max_value
    """
    # Fill pre-anchor with anchor value
    ds = ds.reindex(time=full_time)
    ds_before = ds.sel(time=anchor_year)
    ds.loc[dict(time=slice(None, anchor_year - 1))] = ds_before

    # Interpolate between anchor and target
    ds = ds.interpolate_na(dim="time", method="linear")

    # Fill post-target with target value
    ds_after = ds.sel(time=target_year)
    ds.loc[dict(time=slice(target_year + 1, None))] = ds_after

    # Clip to valid range
    return ds.clip(min=min_value, max=max_value)

# def build_region_array(df: pd.DataFrame,
#                        regions: list,
#                        default="global") -> xr.DataArray:
#     """DataFrame with columns time, Region, [Sector], Type, <materials...>
#     -> DataArray (time, Region, Type, material) over `regions`.
#     A region uses its own rows if present, otherwise the `default` ('global') rows.

#     """
#     # create xarray
#     da = (
#         df.drop(columns="Sector", errors="ignore")
#           .set_index(["time", "Region", "Type"])  # set_index([...]) moves the id columns into the index, so the remaining columns (steel, concrete, and so on) are the materials
#           .rename_axis(columns="material")   # all other columns = materials -> name the column axis materials
#           .stack()                           # columns -> 'material' index level
#           .to_xarray()                       # dims: time, Region, Type, material
#     )
#     da.name = "value"

#     # check if there are unkown region names in the data
#     labels = set(da.Region.values.tolist())
#     unknown = labels - set(regions) - {default}
#     if unknown:
#         raise ValueError(f"Regions in file not in model regions: {sorted(unknown)}")

#     # expand dimension Region to include all regions (all IMAGE regions)
#     # if regions have individual values (they appear in the input data specifically, e.g. 2020,CAN,Electricity,grid,0.7650,...)
#     # these values are used, if they do not appear in the input data, the general value for "global"
#     # is used
#     out = da.reindex(Region=regions)                           # NaN where a region has no rows
#     if default in labels:
#         out = out.fillna(da.sel(Region=default, drop=True))    # fill from global, broadcast

#     if out.isnull().any():
#         raise ValueError(f"Missing values after fallback to '{default}'")

#     return out.transpose("time", "Region", "Type", "material")



def build_region_array(df: pd.DataFrame,
                       regions: list,
                       types: list,
                       sector_of_type: dict,
                       materials: list,
                       default_region="global",
                       default_type="all") -> xr.DataArray:
    """Long DataFrame (time, Region, Sector, Type, material, value)
    -> DataArray (time, Region, Type, material) over `regions` and `types`.
    There is no Sector dimension in the result, only Type (=sub-sector: grid, storage, passenger, ...).
    For every value the first one found is used:
      1. region + sub-sector   2. region + 'all'   3. default region ('global') + sub-sector   4. default region + 'all'
    What is still missing after that is 0.

    """
    # ---------------------------------------------------------------- 1. checks on the input file
    # region names must be model regions or the default region (catches typos and 'World' vs 'Global')
    unknown = set(df["Region"]) - set(regions) - {default_region}
    if unknown:
        raise ValueError(f"Regions in file not in model regions: {sorted(unknown)}")
    # material names must be known (otherwise they would be silently dropped later by reindex)
    unknown = set(df["material"]) - set(materials)
    if unknown:
        raise ValueError(f"Materials in file not in model materials: {sorted(unknown)}")
    # sector names must be known
    unknown = set(df["Sector"]) - set(sector_of_type.values())
    if unknown:
        raise ValueError(f"Sectors in file not in model sectors: {sorted(unknown)}")
    # a specific type must sit under its own sector (e.g. 'grid' under 'Electricity'); 'all' may sit under any sector
    for sector, typ in df[["Sector", "Type"]].drop_duplicates().itertuples(index=False):
        if typ != default_type and sector_of_type.get(typ) != sector:
            raise ValueError(f"Type '{typ}' does not belong to Sector '{sector}'")

    # ---------------------------------------------------------------- 2. long table -> DataArray
    # one row per (time, Region, Sector, Type, material) becomes one cell of a 5-dimensional array;
    # combinations that have no row in the file become NaN (= "no value given")
    da = df.set_index(["time", "Region", "Sector", "Type", "material"])["value"].to_xarray()
    # make sure every model sector, every model type and 'all' exist as labels, so the .sel() calls below always work
    da = da.reindex(Sector=sorted(set(sector_of_type.values())), Type=types + [default_type])

    # ---------------------------------------------------------------- 3. one model type at a time
    arrays = []
    for t in types:
        s = sector_of_type[t]                                       # sector this type belongs to

        # values given specifically for this type, e.g. Electricity / grid   -> dims (time, Region, material)
        # (drop=True removes the Sector and Type dimensions, so only time, Region, material remain)
        specific = da.sel(Sector=s, Type=t, drop=True)
        # values given for 'all' sub-sectors of this sector, e.g. Electricity / all
        general = da.sel(Sector=s, Type=default_type, drop=True)

        # per region and material: use the specific value, where there is none use the 'all' value
        # (steps 1 and 2 of the order above; a region only falls back to its own 'all' row here)
        a = specific.fillna(general)

        # regions: take the Global values (specific, else 'all') ...
        if default_region in a.Region.values:
            glob = a.sel(Region=default_region, drop=True)          # Global values, dims (time, material)
            # ... expand to all model regions (regions without any rows become NaN) and fill the NaN from Global
            # (steps 3 and 4). Regions with their own value keep it, because fillna only fills gaps.
            a = a.reindex(Region=regions).fillna(glob)
        else:
            a = a.reindex(Region=regions)                           # no Global rows in the file at all
        arrays.append(a)

    # stack the results of all types into one array with a new dimension 'Type' (labels = the model types)
    out = xr.concat(arrays, dim=pd.Index(types, name="Type"))

    # ---------------------------------------------------------------- 4. missing values
    # a cell that still has no value after the fallbacks means 0 (e.g. a material that is used in 
    # electricity but not in buildings will have no value for the building types and becomes NaN, 
    # which is replaced by 0 here)
    out = out.fillna(0)

    # same dimension order as before: no Sector dimension, only time, Region, Type, material
    return out.transpose("time", "Region", "Type", "material")