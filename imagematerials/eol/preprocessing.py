import pandas as pd
import xarray as xr
import numpy as np
from pathlib import Path

from imagematerials.constants import IMAGE_REGIONS, ALL_MATERIALS
from imagematerials.util import (
    flag_enabled,
    overwrite_future_rates,
    read_circular_economy_data,
    read_resource_efficiency_flags,
)
from imagematerials.eol.constants import (
    full_time,
    SECTOR_OF_TYPE,
    MODEL_TYPES,
)
from imagematerials.eol.utils import (
    interpolate_eol_rates,
    build_region_array,
)

def eol_preprocessing(base_dir,
                      circular_economy_data_file=None,
                      resource_efficiency_flags_file=None):
    """Prepare the end-of-life rates (collection, reuse, recycling) per time, region, type and material.

    Reads the three csv files in ``<base_dir>/end_of_life/standard_data/``, expands them to all
    IMAGE regions and all sub-sectors, optionally overwrites the 2060 reuse and recycling rates
    with resource-efficiency targets, and interpolates the rates between 2020 and 2060.

    Input csv files (``collection.csv``, ``reuse.csv``, ``recycling.csv``), long format with the
    columns ``time, Region, Sector, Type, material, value``:
      - Region: an IMAGE region or the default region ("Global"). A region without its own row uses
        the Global value.
      - Type: a sub-sector of the model (e.g. grid, passenger) or "all" = valid for all sub-sectors of
        the Sector. A sub-sector row has priority over "all".
      - A value that is missing in the file is 0.
      - Target year: rows for 2050 are relabelled to 2060 (the model uses 2060 as target year).

    Steps:
      1. Read the three csv files and convert them to arrays (see ``build_region_array``).
      2. Relabel the time coordinate 2050 -> 2060.
      3. If ``FlagLifetimeExtension`` is enabled: overwrite the 2060 *reuse* rate of buildings, vehicles,
         electricity, hydrogen and EV batteries with ``eol_reuse_rate_2060`` from the configuration.
      4. If ``FlagRecycling`` is enabled: overwrite the 2060 *recycling* rate of the same sectors with
         ``eol_recycling_rate_2060`` from the configuration.
      5. Inter- and extrapolate each rate from the anchor year 2020 to the target year 2060
         (limited to 0-1) on the time axis ``full_time``.
    The collection rate is never changed by a flag. Types of sectors without an override
    (e.g. fossil fuel infrastructure) keep the values from the csv.

    Parameters
    ----------
    base_dir : str or Path
        Base directory of the model input. The csv files are read from
        ``base_dir/end_of_life/standard_data/``.
    circular_economy_data_file : str or Path, optional
        Configuration file with the circular economy targets (read by ``read_circular_economy_data``).
        Only needed if one of the flags above is enabled.
    resource_efficiency_flags_file : str or Path, optional
        File that defines which resource-efficiency flags are enabled
        (read by ``read_resource_efficiency_flags``).

    Returns
    -------
    dict of xarray.DataArray
        Keys ``"collection"``, ``"reuse"`` and ``"recycling"``. Each array has the dimensions
        (time, Region, Type, material): all IMAGE regions, all sub-sectors,
        all materials in ``ALL_MATERIALS``. Rates are between 0 and 1.

    Raises
    ------
    ValueError
        If a csv file contains an unknown region, sector, type or material, or a type that does not
        belong to its sector (raised in ``build_region_array``).

    """
    circular_economy_config = read_circular_economy_data(circular_economy_data_file)
    resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)

    # input data with columns time,Region,Sector,Type,material,...
    # Region can contain values for specific IMAGE regions (CAN, USA, ...), values for a generalized
    # "global" region or a mix (if data are available for some regions, while others will be assigned
    # default values)
    collection_data = pd.read_csv(Path(base_dir, "end_of_life", "standard_data", "collection.csv"))
    reuse_data = pd.read_csv(Path(base_dir, "end_of_life", "standard_data", "reuse.csv"))
    recycling_data = pd.read_csv(Path(base_dir, "end_of_life","standard_data","recycling.csv"))

    # build DataArray (time, Region, Type, material) over all IMAGE regions and all types (sub-sectors) in the model
    # xr_collection = build_region_array(collection_data, IMAGE_REGIONS)
    # xr_reuse =      build_region_array(reuse_data, IMAGE_REGIONS)
    # xr_recycling =  build_region_array(recycling_data, IMAGE_REGIONS)
    xr_collection = build_region_array(collection_data, IMAGE_REGIONS, MODEL_TYPES, SECTOR_OF_TYPE, ALL_MATERIALS)
    xr_reuse      = build_region_array(reuse_data,      IMAGE_REGIONS, MODEL_TYPES, SECTOR_OF_TYPE, ALL_MATERIALS)
    xr_recycling  = build_region_array(recycling_data,  IMAGE_REGIONS, MODEL_TYPES, SECTOR_OF_TYPE, ALL_MATERIALS)
    
    # add other materials, fill w/ 0 and reorder
    xr_collection = xr_collection.reindex(material=ALL_MATERIALS, fill_value=0)
    xr_reuse = xr_reuse.reindex(material=ALL_MATERIALS, fill_value=0)
    xr_recycling = xr_recycling.reindex(material=ALL_MATERIALS, fill_value=0)
    
    # set targets for 2060 instead of 2050
    xr_collection = xr_collection.assign_coords(time = [2060 if t == 2050 else t for t in xr_collection.time.values])
    xr_reuse = xr_reuse.assign_coords(time = [2060 if t == 2050 else t for t in xr_reuse.time.values])
    xr_recycling = xr_recycling.assign_coords(time = [2060 if t == 2050 else t for t in xr_recycling.time.values])

    # types of each sector, taken from SECTOR_OF_TYPE (the order follows the order in that dict)
    building_supertypes    = [t for t, sector in SECTOR_OF_TYPE.items() if sector == "Buildings"]
    vehicles_supertypes    = [t for t, sector in SECTOR_OF_TYPE.items() if sector == "Vehicles"]
    electricity_supertypes = [t for t, sector in SECTOR_OF_TYPE.items() if sector == "Electricity"]
    ev_battery_supertypes  = [t for t, sector in SECTOR_OF_TYPE.items() if sector == "EV Batteries"]
    hydrogen_supertypes    = [t for t, sector in SECTOR_OF_TYPE.items() if sector == "Hydrogen Production"]

    if flag_enabled(resource_efficiency_flags, "end_of_life", "FlagLifetimeExtension"):
        eol_lifetime_extension = circular_economy_config["end_of_life"]["FlagLifetimeExtension"]
        reuse_rate_buildings = eol_lifetime_extension["buildings"]["eol_reuse_rate_2060"]
        reuse_rate_vehicles = eol_lifetime_extension["vehicles"]["eol_reuse_rate_2060"]
        reuse_rate_electricity = eol_lifetime_extension["electricity"]["eol_reuse_rate_2060"]
        reuse_rate_ev_batteries = eol_lifetime_extension["ev_batteries"]["eol_reuse_rate_2060"]
        reuse_rate_hydrogen = eol_lifetime_extension["hydrogen"]["eol_reuse_rate_2060"]

        xr_reuse = overwrite_future_rates(xr_reuse,2060,building_supertypes,reuse_rate_buildings)
        print("implemented FlagLifetimeExtension for Buildings EoL")
        xr_reuse = overwrite_future_rates(xr_reuse,2060,vehicles_supertypes,reuse_rate_vehicles)
        print("implemented FlagLifetimeExtension for Vehicles EoL")
        xr_reuse = overwrite_future_rates(xr_reuse,2060,electricity_supertypes,reuse_rate_electricity)
        print("implemented FlagLifetimeExtension for Electricity EoL")
        xr_reuse = overwrite_future_rates(xr_reuse,2060,hydrogen_supertypes,reuse_rate_hydrogen)
        print("implemented FlagLifetimeExtension for Hydrogen EoL")
        xr_reuse = overwrite_future_rates(xr_reuse,2060,ev_battery_supertypes,reuse_rate_ev_batteries)
        print("implemented FlagLifetimeExtension for EV Batteries EoL")

    if flag_enabled(resource_efficiency_flags, "end_of_life", "FlagRecycling"):
        eol_recycling = circular_economy_config["end_of_life"]["FlagRecycling"]
        recycling_rate_buildings = eol_recycling["buildings"]["eol_recycling_rate_2060"]
        recycling_rate_vehicles = eol_recycling["vehicles"]["eol_recycling_rate_2060"]
        recycling_rate_electricity = eol_recycling["electricity"]["eol_recycling_rate_2060"]
        recycling_rate_hydrogen = eol_recycling["hydrogen"]["eol_recycling_rate_2060"]
        recycling_rate_ev_batteries = eol_recycling["ev_batteries"]["eol_recycling_rate_2060"]

        xr_recycling = overwrite_future_rates(xr_recycling,2060,building_supertypes,recycling_rate_buildings)
        print("implemented FlagRecycling for Buildings EoL")
        xr_recycling = overwrite_future_rates(xr_recycling,2060,vehicles_supertypes,recycling_rate_vehicles)
        print("implemented FlagRecycling for Vehicles EoL")
        xr_recycling = overwrite_future_rates(xr_recycling,2060,electricity_supertypes,recycling_rate_electricity)
        print("implemented FlagRecycling for Electricity EoL")
        xr_recycling = overwrite_future_rates(xr_recycling,2060,hydrogen_supertypes,recycling_rate_hydrogen)
        print("implemented FlagRecycling for Hydrogen EoL")
        xr_recycling = overwrite_future_rates(xr_recycling,2060,ev_battery_supertypes,recycling_rate_ev_batteries)
        print("implemented FlagRecycling for EV Batteries EoL")

    # inter and extrapolated collection, reuse and recycling xr 
    collection = interpolate_eol_rates(xr_collection, anchor_year=2020, target_year=2060, min_value=0, max_value=1, full_time=full_time)
    reuse = interpolate_eol_rates(xr_reuse, anchor_year=2020, target_year=2060, min_value=0, max_value=1, full_time=full_time)
    recycling = interpolate_eol_rates(xr_recycling, anchor_year=2020, target_year=2060, min_value=0, max_value=1, full_time=full_time)

    return {
        "collection": collection,
        "reuse": reuse,
        "recycling": recycling,
    }