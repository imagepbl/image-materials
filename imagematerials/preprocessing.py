import warnings
from pathlib import Path
from typing import Union

import numpy as np

from imagematerials.vehicles.preprocessing.main import vehicles_preprocessing as prep_vhc
from imagematerials.vehicles.preprocessing.battery import get_preprocessing_data_evbattery as prep_battery
from imagematerials.buildings.preprocessing.main import buildings_preprocessing as prep_bld
from imagematerials.electricity.preprocessing.generation import get_preprocessing_data_gen as prep_elc_gen
from imagematerials.electricity.preprocessing.grid import get_preprocessing_data_grid as prep_elc_grid
from imagematerials.electricity.preprocessing.storage import get_preprocessing_data_stor as prep_elc_stor
from imagematerials.hydrogen.preprocessing.main import get_preprocessing_data_hydrogen as prep_hydrogen
from imagematerials.appliances.preprocessing.main import appliances_preprocessing
from imagematerials.rest_of.preprocessing.main import rest_of_preprocessing as prep_rest
from imagematerials.eol.preprocessing import eol_preprocessing as prep_eol
from imagematerials.infrastructure.preprocessing import get_preprocessing_data_infrastructure as prep_infra

from imagematerials.fossil_fuels.preprocessing.main import get_preprocessing_data_extraction as prep_ff_extr
from imagematerials.fossil_fuels.preprocessing.main import get_preprocessing_data_processing as prep_ff_proc
from imagematerials.fossil_fuels.preprocessing.main import get_preprocessing_data_pipelines as prep_ff_pipe
from imagematerials.fossil_fuels.preprocessing.main import get_preprocessing_data_transport as prep_ff_trp
from imagematerials.fossil_fuels.preprocessing.main import get_preprocessing_data_storage as prep_ff_str  

from imagematerials.factory import Sector
from imagematerials.util import (
    export_to_netcdf,
    import_from_netcdf,
    read_circular_economy_data,
    read_climate_policy_config,
    read_resource_efficiency_flags,
    rebroadcast_prep_data,
)
from imagematerials.constants import IMAGE_REGIONS
from imagematerials.util import flag_enabled

# get prep data functions --------------------------------------------------------------------------
def _get_vehicles_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                            resource_efficiency_flags_file=None):

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
        circular_economy_config = read_circular_economy_data(circular_economy_data_file)
        resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)
        prep_data = prep_vhc(base_dir, climate_policy_config, circular_economy_config,
                             resource_efficiency_flags)

    return prep_data

def _get_fossilfuels_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                                resource_efficiency_flags_file=None):

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
        circular_economy_config = read_circular_economy_data(circular_economy_data_file)
        resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)

        prep_data_extraction = prep_ff_extr(base_dir, climate_policy_config, circular_economy_config, resource_efficiency_flags)
        prep_data_processing = prep_ff_proc(base_dir, climate_policy_config, circular_economy_config, resource_efficiency_flags)
        prep_data_pipelines = prep_ff_pipe(base_dir, climate_policy_config, circular_economy_config, resource_efficiency_flags)
        prep_data_storage = prep_ff_str(base_dir, climate_policy_config, circular_economy_config, resource_efficiency_flags)
            
        prep_data = {
            "prep_data_extraction": prep_data_extraction,
            "prep_data_processing": prep_data_processing,
            "prep_data_pipelines": prep_data_pipelines,
            "prep_data_storage": prep_data_storage  

        }
                    
        if flag_enabled(resource_efficiency_flags, "fossil_fuels", "FlagIncludeTransportation"):
            # transport is only included if flag is set to true
            prep_data_transport = prep_ff_trp(base_dir, climate_policy_config, circular_economy_config, resource_efficiency_flags)
            prep_data["prep_data_transport"] = prep_data_transport

    return prep_data

def _get_ev_battery_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                              resource_efficiency_flags_file=None):

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
        circular_economy_config = read_circular_economy_data(circular_economy_data_file)
        prep_data = prep_battery(base_dir, climate_policy_config, circular_economy_config)

    return prep_data

def _get_buildings_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                             resource_efficiency_flags_file=None):
    climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
    circular_economy_config = read_circular_economy_data(circular_economy_data_file)
    resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)
    prep_data = prep_bld(base_dir, climate_policy_config, circular_economy_config,
                         resource_efficiency_flags=resource_efficiency_flags)
    return prep_data

def _get_electricity_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                               resource_efficiency_flags_file=None):

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
        circular_economy_config = read_circular_economy_data(circular_economy_data_file)
        resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)
        prep_data_gen = prep_elc_gen(base_dir, climate_policy_config, circular_economy_config,
                                     resource_efficiency_flags)
        prep_data_grid_lines, prep_data_grid_add = prep_elc_grid(base_dir, climate_policy_config, circular_economy_config,
                                                                  resource_efficiency_flags)
        prep_data_stor_phs, prep_data_stor_other = prep_elc_stor(base_dir, climate_policy_config, circular_economy_config,
                                                                  resource_efficiency_flags)

        prep_data = {
            "prep_data_gen": prep_data_gen,
            "prep_data_grid_lines": prep_data_grid_lines,
            "prep_data_grid_add": prep_data_grid_add,
            "prep_data_stor_phs": prep_data_stor_phs,
            "prep_data_stor_other": prep_data_stor_other
        }
    return prep_data

def _get_hydrogen_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                            resource_efficiency_flags_file=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
        circular_economy_config = read_circular_economy_data(circular_economy_data_file)
        resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)
        prep_data = prep_hydrogen(base_dir, climate_policy_config, circular_economy_config,
                             resource_efficiency_flags)
    return prep_data

def _get_infrastructure_prep_data(base_dir, climate_policy_scenario_dir, circular_economy_data_file,
                                  resource_efficiency_flags_file=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        climate_policy_config = read_climate_policy_config(climate_policy_scenario_dir)
        circular_economy_config = read_circular_economy_data(circular_economy_data_file)
        resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)
        prep_data = prep_infra(base_dir, climate_policy_config, circular_economy_config,
                               resource_efficiency_flags)
    return prep_data

def _get_rest_prep_data(base_dir, climate_policy_scenario_dir, scenario_name,
                        resource_efficiency_flags_file=None):
    prep_data = prep_rest(base_dir, climate_policy_scenario_dir, scenario_name,
                          resource_efficiency_flags_file)
    sector_rest = Sector("rest_of", prep_data)
    return sector_rest

def _get_end_of_life_prep_data(base_dir, circular_economy_data_file, resource_efficiency_flags_file=None):
    prep_data = prep_eol(base_dir, circular_economy_data_file, resource_efficiency_flags_file)
    return prep_data

# get sector functions -----------------------------------------------------------------------------
def _get_vehicles_sector(prep_data):
    output_coords_type = list(prep_data["stocks"].Type.values)
    knowledge_graph = prep_data["knowledge_graph"]
    new_prep_data = rebroadcast_prep_data(prep_data, knowledge_graph, dim="Type",
                                          output_coords=output_coords_type)
    # region_coords = np.sort(prep_data["stocks"].coords["Region"].values.astype(int)).astype(str)
    region_coords = IMAGE_REGIONS
    new_prep_data = rebroadcast_prep_data(new_prep_data, knowledge_graph, dim="Region",
                                          output_coords=region_coords)

    sec_vhc = Sector("vehicles", new_prep_data)
    return sec_vhc

def _get_ev_battery_sector(prep_data):
    sec_ev_battery = Sector("ev_battery", prep_data, check_coordinates=False)
    return sec_ev_battery

def _get_buildings_sector(prep_data):
    return Sector("buildings", prep_data)

def _get_fossilfuels_sector(prep_data):

    sec_ff_extr = Sector("ff_extr", prep_data["prep_data_extraction"])
    sec_ff_proc = Sector("ff_proc", prep_data["prep_data_processing"])
    sec_ff_pipe = Sector("ff_pipe", prep_data["prep_data_pipelines"])
    sec_ff_str = Sector("ff_str", prep_data["prep_data_storage"])

    sec_ff = [sec_ff_extr, sec_ff_proc, sec_ff_pipe, sec_ff_str]

    if "prep_data_transport" in prep_data:
        sec_ff_trp = Sector("ff_trp", prep_data["prep_data_transport"])
        sec_ff.append(sec_ff_trp)

    return sec_ff

def _get_electricity_sector(prep_data):

    sec_elc_gen = Sector("elc_gen", prep_data["prep_data_gen"], check_coordinates=False)
    sec_elc_grid_lines = Sector("elc_grid_lines", prep_data["prep_data_grid_lines"])
    sec_elc_grid_add = Sector("elc_grid_add", prep_data["prep_data_grid_add"])
    sec_elc_stor_phs = Sector("elc_stor_phs", prep_data["prep_data_stor_phs"])
    sec_elc_stor_other = Sector("elc_stor_other", prep_data["prep_data_stor_other"])

    sec_elc = [sec_elc_gen, sec_elc_grid_lines, sec_elc_grid_add, sec_elc_stor_phs, sec_elc_stor_other]

    return sec_elc

def _get_hydrogen_sector(prep_data):
    sec_hydrogen = Sector("hydrogen", prep_data, check_coordinates=False)
    return sec_hydrogen


def _get_infrastructure_sector(prep_data):
    # check_coordinates=False: permanent_aggregate_mi only covers the active types,
    # while stocks and material_intensities also contain the obsolete types
    return Sector("infrastructure", prep_data, check_coordinates=False)


def _get_appliances_sector(prep_data):
    return Sector("appliances", prep_data)

def _get_end_of_life_sector(prep_data):
    return Sector("eol", prep_data)

# general get preprocessing function that combines the above functions -----------------------------
def get_preprocessing_data(
        sector, base_dir=None,
        climate_policy_scenario_dir: Union[str, Path, None] = None,
        circular_economy_data_file: Union[str, Path, None] = None,
        resource_efficiency_flags_file: Union[str, Path, None] = None,
        scenario_name=None,
        cache: Union[bool, Path, str] = False,
        standard_scenario: str = "SSP2",
        year_start: int = 1971,
        year_end: int = 2100,
        year_out: int = 2100):
    """Get preprocessing data with optional caching.

    Parameters
    ----------
    sector
        Sector to get the preprocessing data for.
    base_dir, optional
        Base directory in which to find the SSP2/slow scenario, by default None
    climate_policy_scenario_dir, optional
        The climate policy scenario directory, by default None
    circular_economy_data_file, optional
        Path to a circular_economy_data.toml file (or a directory containing one),
        holding the parameter values for circular economy / resource efficiency
        measures, by default None (no measure data available).
    resource_efficiency_flags_file, optional
        Path to a resource_efficiency_flags.toml file (or a directory containing one),
        controlling which circular economy / resource efficiency measures are applied,
        by default None (no measures applied).
    scenario_name, optional
        The scenario name for the rest_of sector, by default None
    cache, optional
        Where to cache the preprocessing data, by default False in which case the result won't be
        cached.
    standard_scenario, optional
        The standard scenario to use, by default "SSP2". Change if different scenario should be selected

    year_start: int, optional
        The first year of the simulation timeline (typically the beginning of the
        historical dataset). Default is 1970.

    year_end: int, optional
        The final year of the simulation horizon. Defines the last year for which
        model results will be computed. Default is 2100.

    year_out: int, optional
        The target year of interest for reporting or extracting results. This is
        often a milestone year (e.g., 2050 or 2100) used in scenario analysis.
        Must fall between `year_start` and `year_end`. Default is 2100.


    Returns
    -------
    sector:
        Sector object for either vehicles or buildings or another sector.

    Raises
    ------
    ValueError
        If the sector is unknown or the wrong arguments are supplied.

    """
    if climate_policy_scenario_dir is None:
        if circular_economy_data_file is not None:
            raise ValueError("if circular_economy_data_file is set, climate_policy_scenario_dir has to be set too")
        climate_policy_scenario_dir = base_dir / standard_scenario

    if cache is False or not Path(cache).is_file():
        if sector == "vehicles":
            prep_data = _get_vehicles_prep_data(base_dir, climate_policy_scenario_dir,
                                                circular_economy_data_file,
                                                resource_efficiency_flags_file)
        elif sector == "ev_battery":
            prep_data = _get_ev_battery_prep_data(base_dir, climate_policy_scenario_dir,
                                                    circular_economy_data_file,
                                                    resource_efficiency_flags_file)
                    
        elif sector == "buildings":
            prep_data = _get_buildings_prep_data(base_dir, climate_policy_scenario_dir,
                                                 circular_economy_data_file,
                                                 resource_efficiency_flags_file)

        elif sector == "electricity":
            prep_data = _get_electricity_prep_data(base_dir, climate_policy_scenario_dir,
                                                   circular_economy_data_file,
                                                   resource_efficiency_flags_file)

        elif sector == "hydrogen":
            prep_data = _get_hydrogen_prep_data(base_dir, climate_policy_scenario_dir,
                                                    circular_economy_data_file,
                                                    resource_efficiency_flags_file)

        elif sector == "fossil_fuels":
                    prep_data = _get_fossilfuels_prep_data(base_dir, climate_policy_scenario_dir,
                                                           circular_economy_data_file,
                                                           resource_efficiency_flags_file)

        elif sector == "appliances":
            prep_data = appliances_preprocessing(base_dir, 
                                                 climate_policy_scenario_dir,
                                                 circular_economy_data_file,
                                                 resource_efficiency_flags_file)
        elif sector == "infrastructure":
            prep_data = _get_infrastructure_prep_data(base_dir, climate_policy_scenario_dir,
                                                      circular_economy_data_file,
                                                      resource_efficiency_flags_file)

        elif sector == "rest_of":
            prep_data = _get_rest_prep_data(base_dir, climate_policy_scenario_dir,
                                            scenario_name, resource_efficiency_flags_file)

        elif sector == "eol":
            prep_data = _get_end_of_life_prep_data(base_dir, circular_economy_data_file,
                                                    resource_efficiency_flags_file)

        else:
            raise ValueError(f"Unknown sector {sector}")
        if cache:
            export_to_netcdf(prep_data, cache)
    else:
        prep_data = import_from_netcdf(cache)

    if sector == "vehicles":
        return _get_vehicles_sector(prep_data)
    elif sector == "ev_battery":
            return _get_ev_battery_sector(prep_data)
    elif sector == "buildings":
        return _get_buildings_sector(prep_data)
    elif sector == "electricity":
        return _get_electricity_sector(prep_data)
    elif sector == "hydrogen":
            return _get_hydrogen_sector(prep_data)
    elif sector == "fossil_fuels":
        return _get_fossilfuels_sector(prep_data)
    elif sector == "appliances":
        return _get_appliances_sector(prep_data)
    elif sector == "infrastructure":
        return _get_infrastructure_sector(prep_data)
    elif sector == "rest_of":
        return prep_data
    elif sector == "eol":
        return _get_end_of_life_sector(prep_data)
    raise ValueError(f"Unknown sector {sector}")
