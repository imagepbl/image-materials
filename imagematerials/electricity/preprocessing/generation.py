# Import modules and constants
import pandas as pd
import numpy as np
from pathlib import Path
import pint
import xarray as xr
from importlib.resources import files

import prism
from imagematerials.read_mym import read_mym_df
from imagematerials.util import (
    convert_lifetime,
    flag_enabled,
    interpolate_xr,
    read_circular_economy_data,
    read_resource_efficiency_flags,
    fill_unused_materials,
)
from imagematerials.concepts import create_electricity_graph, create_region_graph
from imagematerials.electricity.utils import (
    add_historic_stock,
)
from imagematerials.electricity.preprocessing.circular_economy_measures import (
    apply_ce_measures_to_elc_generation
)

from imagematerials.constants import IMAGE_REGIONS

from imagematerials.electricity.constants import (
    STANDARD_SCEN_EXTERNAL_DATA,
    YEAR_FIRST_GRID,
    EPG_TECHNOLOGIES_WITH_FREE12,
    EPG_TECHNOLOGIES,
    EPG_SUB_TECHNOLOGIES,
    STD_LIFETIMES_ELECTR,
)

def get_preprocessing_data_gen(path_base: str,
                               climate_policy_config: dict,
                               circular_economy_data_file: dict,
                               resource_efficiency_flags_file: dict = None
                               ):
    """Prepare preprocessing input data for the electricity generation sub-module including gen. sub-technologies.

    This function reads scenario-dependent power generation data from a combination of IMAGE/TIMER 
    outputs (generation capacity) and external data files (lifetimes, material intensities). It 
    converts them into standardized xarray structures, applies interpolation and optional circular 
    economy (CE) measures, and returns all inputs in a unified format required by the stock model.

    Parameters
    ----------
    path_base : str
        Base directory containing external electricity grid data.
    circular_economy_data_file : str or Path, optional
        Configuration file with the circular economy targets (read by ``read_circular_economy_data``).
        Only needed if one of the flags above is enabled.
    resource_efficiency_flags_file : str or Path, optional
        File that defines which resource-efficiency flags are enabled
        (read by ``read_resource_efficiency_flags``).

    Returns
    -------
    prep_data : dict
        Dictionary containing preprocessed model inputs:
        - "lifetimes": dict of lifetime distributions per technology
        - "market_shares": xarray.DataArray with generation sub-technologies
        - "stocks": xarray.DataArray of generation capacity (MW)
        - "material_intensities": xarray.DataArray (kg/MW)
        - "knowledge_graph": electricity knowledge graph object
        - "set_unit_flexible": unit placeholder used internally by the model

    Notes
    -----
    Due to limitations in the SharesInflowStocks model, a workaround is required to implement
    sub-technologies. Not all power generation technologies from TIMER (referred to here as
    SuperTypes) have resolved sub-technologies — in fact most do not. However, the model
    requires market shares to be defined for all SuperTypes. As a workaround, each SuperType
    without actual sub-technologies is assigned a placeholder sub-technology
    (e.g. SPV -> SPV_tech1).

    To remap the Type coordinates back to their final names after the model run, the following
    must be called before saving the output:

    .. code-block:: python

        from imagematerials.electricity.constants import EPG_TECHNOLOGIES_FINAL
        from imagematerials.electricity.utils import rebroadcast_type_dims

        model.simulate(simulation_timeline)
        rebroadcast_type_dims(model.elc_gen, knowledge_graph_electricity, EPG_TECHNOLOGIES_FINAL)
        all_output[scen_id] = model

    """
    scen = Path(climate_policy_config["config_file_path"]).name
    path_external_data_standard = Path(path_base, "electricity", "standard_data")
    path_external_data_scenario = Path(path_base, "electricity", scen) #test
    # test if path_external_data_scenario exists and if not set to standard scenario
    if not path_external_data_scenario.exists():
        path_external_data_scenario = Path(path_base, "electricity", STANDARD_SCEN_EXTERNAL_DATA)

    circular_economy_config = read_circular_economy_data(circular_economy_data_file)
    resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)

    year_start = YEAR_FIRST_GRID
    year_end = 2100

    ###########################################################################################################
    # Read in files #

    # 1. External Data --------------------------------------------- 

    # lifetimes of Gcap tech (original data according to van Vuuren 2006, PhD Thesis)
    lifetimes = pd.read_csv(path_external_data_standard / "generation_lifetimes.csv",
                            usecols=["Time","technology","sub_technology","value"])        

    # material compositions of electricity generation tecnologies (kg/MW)
    material_intensities = pd.read_csv(path_external_data_standard / "generation_material_intensities_long.csv",
                            usecols=["Time","technology","sub_technology","material","value"], comment="#")

    # market shares
    market_shares = pd.read_csv(path_external_data_standard / "generation_market_shares.csv",
                            usecols=["Time","technology","sub_technology","value"])

    # 2. IMAGE/TIMER files -----------------------------------------
    # Generation capacity (stock demand per generation technology) in MW peak capacity
    # gcap_data = read_mym_df(path_image_output / "EnergyServices" / 'GCap.out')
    gcap_data = read_mym_df(
        climate_policy_config["config_file_path"] /
        climate_policy_config["data_files"]['GCap']
    )

    ###########################################################################################################
    # Transform to xarray #
    knowledge_graph_region = create_region_graph()
    knowledge_graph_electr = create_electricity_graph()

    # Gcap ------
    gcap_data = gcap_data.loc[~gcap_data['DIM_1'].isin([27,28])]  # exclude region 27 & 28 (empty & global total), mind that the columns represent generation technologies
    gcap_data = gcap_data.loc[gcap_data['time'].isin(range(year_start, year_end + 1)), ['time', 'DIM_1', *range(1, len(EPG_TECHNOLOGIES_WITH_FREE12) + 1)]]  # only keep relevant years and technology columns
    # Extract coordinate labels
    years = sorted(gcap_data['time'].unique())
    regions = sorted(gcap_data['DIM_1'].unique())
    techs = list(range(1, len(EPG_TECHNOLOGIES_WITH_FREE12)+1))
    # Convert to 3D array: (Year, Region, Tech)
    data_array = gcap_data[techs].to_numpy().reshape(len(years), len(regions), len(techs))
    # Build xarray DataArray
    gcap_da = xr.DataArray(
        data_array,
        dims=('time', 'Region', 'SuperType'),
        coords={
            'time': years,
            'Region': [str(r) for r in regions],
            'SuperType': [str(r) for r in techs]
        },
        name='GenerationCapacity'
    )
    gcap_da = prism.Q_(gcap_da, "MW")
    gcap_da = knowledge_graph_region.rebroadcast_xarray(gcap_da, output_coords=IMAGE_REGIONS, dim="Region")
    gcap_da = knowledge_graph_electr.rebroadcast_xarray(gcap_da, output_coords=EPG_TECHNOLOGIES_WITH_FREE12, dim="SuperType")
    gcap_da = gcap_da.drop_sel(SuperType=["FREE12"]) # drop empty/placeholder 

    # material intensities (kg/MW) -----------------------------------------------------------------
    # create new column with sub-technology name if available, otherwise technology name
    # material_intensities["Type"] = material_intensities["sub_technology"].fillna(material_intensities["technology"])
    material_intensities["Type"] = (
            material_intensities["technology"] + "_" + material_intensities["sub_technology"]
        )
    material_intensities_da = (
        material_intensities.set_index(["Time", "Type", "material"])["value"]
        .to_xarray()
        .rename({"Time": "Cohort"})
    )
    unit_mi = "kg/MW"
    material_intensities_da = prism.Q_(material_intensities_da, unit_mi)
    material_intensities_da.name = "GenerationMaterialIntensities"
    material_intensities_da = knowledge_graph_electr.rebroadcast_xarray(material_intensities_da, output_coords=EPG_SUB_TECHNOLOGIES, dim="Type")

    # market shares (%) ----------------------------------------------------------------------------
    market_shares["Type"] = (
                market_shares["technology"] + "_" + market_shares["sub_technology"]
            )
    market_shares_da = (
        market_shares.set_index(["Time", "Type"])["value"]
        .to_xarray()
        .rename({"Time": "Cohort"})
    )
    market_shares_da = prism.Q_(market_shares_da, "dimensionless")
    market_shares_da.name = "GenerationMarketShares"

    # lifetimes (yr) -------------------------------------------------------------------------------
    # create new column with sub-technology name if available, otherwise technology name
    lifetimes["Type"] = (
                lifetimes["technology"] + "_" + lifetimes["sub_technology"]
            )
    lifetimes_da = (
        lifetimes.set_index(["Time", "Type"])["value"]
        .to_xarray()
        .rename({"Time": "Cohort"})
    )
    lifetimes_da = lifetimes_da.expand_dims({"DistributionParams": ["mean", "stdev"]})
    lifetimes_da.name = "GenerationLifetime"


    ###########################################################################################################
    # Interpolate #

    # interpolate_xr: The lifetimes & material intensities are only given for specific years (2020 and 2050), so we linearly interpolate to get values for the years 2020-2050.
    # The values before 2020 are kept constant at the 2020 level, and the values after 2050 are kept constant at the 2050 level.
    lifetimes_da_interp = interpolate_xr(lifetimes_da, year_start, year_end)
    lifetimes_da_interp.loc[dict(DistributionParams="stdev")] = lifetimes_da_interp.loc[dict(DistributionParams="mean")] * STD_LIFETIMES_ELECTR
    material_intensities_da_interp = interpolate_xr(material_intensities_da, year_start, year_end)
    material_intensities_da_interp = fill_unused_materials(material_intensities_da_interp, unit_mi)
    market_shares_da_interp = interpolate_xr(market_shares_da, year_start, year_end)

    # TIMER data only start in 1971, so we add a historic tail back to YEAR_FIRST_GRID=1921 #TODO to be adjusted
    gcap_da_interp = add_historic_stock(gcap_da, year_start)

    ###########################################################################################################
    # CE measures #

    # Depending on circular economy scenario, apply different measures
    if circular_economy_config is not None:
        material_intensities_da_interp, lifetimes_da_interp = apply_ce_measures_to_elc_generation(material_intensities_da_interp,
                                                                                                lifetimes_da_interp,
                                                                                                circular_economy_config,
                                                                                                resource_efficiency_flags)

    ###########################################################################################################
    # Prep_data File #

    # The lifetimes are converted to the proper format for the model (dictionary with keys:distribution name, values:datarrays containing distribution parameters)
    lifetimes_da_interp = convert_lifetime(lifetimes_da_interp)

    # bring preprocessing data into a generic format for the model
    prep_data = {}
    prep_data["stocks"] = gcap_da_interp
    prep_data["lifetimes"] = lifetimes_da_interp
    prep_data["shares"] = market_shares_da_interp
    prep_data["material_intensities"] = material_intensities_da_interp
    prep_data["knowledge_graph"] = create_electricity_graph()
    prep_data["set_unit_flexible"] = str(prism.U_(prep_data["stocks"])) # prism.U_ gives the unit back

    return prep_data


#############################################################################################################
#############################################################################################################


def get_preprocessing_data_gen_supertype(path_base: str, climate_policy_config: dict, circular_economy_config: dict):
    """ Prepare preprocessing input data for the electricity generation sub-module for SuperTypes only.

    This function reads scenario-dependent power generation data from a combination of IMAGE/TIMER 
    outputs (generation capacity) and external data files (lifetimes, material intensities). It 
    converts them into standardized xarray structures, applies interpolation and optional circular 
    economy (CE) measures, and returns all inputs in a unified format required by the stock model.

    Parameters
    ----------
    path_base : str
        Base directory containing external electricity grid data.
    climate_policy_config : dict
        Configuration dictionary providing paths to IMAGE/TIMER input files.
    circular_economy_config : dict or None
        Configuration for circular economy measures. If provided, material
        intensities and lifetimes are adjusted accordingly.
    year_start : int
        First simulation year.
    year_end : int
        Last simulation year.

    Returns
    -------
    prep_data : dict
        Dictionary containing preprocessed model inputs:
        - "lifetimes": dict of lifetime distributions per technology
        - "stocks": xarray.DataArray of generation capacity (MW)
        - "material_intensities": xarray.DataArray (g/MW)
        - "knowledge_graph": electricity knowledge graph object
        - "set_unit_flexible": unit placeholder used internally by the model

    """
    scen = Path(climate_policy_config["config_file_path"]).name
    path_external_data_standard = Path(path_base, "electricity", "standard_data")
    path_external_data_scenario = Path(path_base, "electricity", scen) #test
    # test if path_external_data_scenario exists and if not set to standard scenario
    if not path_external_data_scenario.exists():
        path_external_data_scenario = Path(path_base, "electricity", STANDARD_SCEN_EXTERNAL_DATA)

    year_start = YEAR_FIRST_GRID
    year_end = 2100

    ###########################################################################################################
    # Read in files #

    # 1. External Data --------------------------------------------- 

    # lifetimes of Gcap tech (original data according to van Vuuren 2006, PhD Thesis)
    gcap_lifetime_data = pd.read_csv(path_external_data_scenario / 'LTTechnical_dynamic.csv', index_col=['Year','DIM_1'])        
    
    # material compositions of electricity generation tecnologies (g/MW)
    gcap_materials_data = pd.read_csv(path_external_data_scenario / 'composition_generation.csv',index_col=[0,1]).transpose()

    # 2. IMAGE/TIMER files -----------------------------------------
    # Generation capacity (stock demand per generation technology) in MW peak capacity
    gcap_data = read_mym_df(
        climate_policy_config["config_file_path"] /
        climate_policy_config["data_files"]['GCap']
    )
    ###########################################################################################################
    # Transform to xarray #
    knowledge_graph_region = create_region_graph()
    knowledge_graph_electr = create_electricity_graph()


    # Lifetimes -------
    values = gcap_lifetime_data["TechnicalLT"].unstack().to_numpy(dtype=float)
    # Create coordinates
    times = gcap_lifetime_data.index.levels[0].to_numpy()
    types = gcap_lifetime_data.index.levels[1].to_numpy()
    scipy_params = ["mean", "stdev"]
    # Build full array: shape (ScipyParam, Time, Type)
    data_array = np.stack([values, np.full_like(values, np.nan)], axis=0)
    # Create DataArray
    gcap_lifetime_xr = xr.DataArray(
        data_array,
        dims=["DistributionParams", "Cohort", "Type"],
        coords={
            "DistributionParams": scipy_params,
            "Cohort": times,
            "Type": [str(r) for r in types]
        },
        name="GenerationLifetime"
    )
    gcap_lifetime_xr = prism.Q_(gcap_lifetime_xr, "year")
    gcap_lifetime_xr = knowledge_graph_electr.rebroadcast_xarray(gcap_lifetime_xr, output_coords=EPG_TECHNOLOGIES, dim="Type") # convert technology names to the standard names from TIMER
    gcap_lifetime_xr = gcap_lifetime_xr.assign_coords(Type=np.array(gcap_lifetime_xr.Type.values, dtype=object)) # rebroadcast_xarray changes the type of the coordinates to numpy strings (np.str_), so convert back to python strings (str)


    # Material Intensities -------
    # Extract coordinate labels
    gcap_materials_data.columns = gcap_materials_data.columns.rename([None, None]) # remove column MultiIndex name "g/MW" as it causes issues when converting to xarray
    years = sorted(gcap_materials_data.columns.get_level_values(0).unique())
    techs = gcap_materials_data.columns.get_level_values(1).unique()
    materials = gcap_materials_data.index
    # Convert to 3D array: (Material, Year, Tech)
    data_array = gcap_materials_data.to_numpy().reshape(len(materials),len(years), len(techs))
    # Build xarray DataArray
    gcap_materials_xr = xr.DataArray(
        data_array,
        dims=('material', 'Cohort', 'Type'),
        coords={
            'material': materials,
            'Cohort': years,
            'Type': techs,
        },
        name='GenerationMaterialIntensities'
    )
    gcap_materials_xr = prism.Q_(gcap_materials_xr, "g/MW")
    gcap_materials_xr = knowledge_graph_electr.rebroadcast_xarray(gcap_materials_xr, output_coords=EPG_TECHNOLOGIES, dim="Type")
    gcap_materials_xr = gcap_materials_xr.assign_coords(Type=np.array(gcap_materials_xr.Type.values, dtype=object)) # rebroadcast_xarray changes the type of the coordinates to numpy strings (np.str_), so convert back to python strings (str)

    # Gcap ------
    gcap_data = gcap_data.loc[~gcap_data['DIM_1'].isin([27,28])]  # exclude region 27 & 28 (empty & global total), mind that the columns represent generation technologies
    gcap_data = gcap_data.loc[gcap_data['time'].isin(range(year_start, year_end + 1)), ['time', 'DIM_1', *range(1, len(EPG_TECHNOLOGIES) + 1)]]  # only keep relevant years and technology columns
    # Extract coordinate labels
    years = sorted(gcap_data['time'].unique())
    regions = sorted(gcap_data['DIM_1'].unique())
    techs = list(range(1, len(EPG_TECHNOLOGIES)+1))
    # Convert to 3D array: (Year, Region, Tech)
    data_array = gcap_data[techs].to_numpy().reshape(len(years), len(regions), len(techs))
    # Build xarray DataArray
    gcap_da = xr.DataArray(
        data_array,
        dims=('time', 'Region', 'Type'),
        coords={
            'time': years,
            'Region': [str(r) for r in regions],
            'Type': [str(r) for r in techs]
        },
        name='GenerationCapacity'
    )
    gcap_da = prism.Q_(gcap_da, "MW")
    gcap_da = knowledge_graph_region.rebroadcast_xarray(gcap_da, output_coords=IMAGE_REGIONS, dim="Region") 
    gcap_da = knowledge_graph_electr.rebroadcast_xarray(gcap_da, output_coords=EPG_TECHNOLOGIES, dim="Type")
    
    ################################################################################################
    # Interpolate #

    # interpolate_xr: The lifetimes & material intensities are only given for specific years (2020 and 2050), so we linearly interpolate to get values for the years 2020-2050.
    # The values before 2020 are kept constant at the 2020 level, and the values after 2050 are kept constant at the 2050 level.
    gcap_lifetime_xr_interp = interpolate_xr(gcap_lifetime_xr, year_start, year_end)
    gcap_lifetime_xr_interp.loc[dict(DistributionParams="stdev")] = gcap_lifetime_xr_interp.loc[dict(DistributionParams="mean")] * STD_LIFETIMES_ELECTR
    gcap_materials_xr_interp = interpolate_xr(gcap_materials_xr, year_start, year_end)

    # TIMER data only start in 1971, so we add a historic tail back to YEAR_FIRST_GRID=1921 #TODO to be adjusted
    gcap_da_interp = add_historic_stock(gcap_da, year_start)


    ################################################################################################
    # CE measures #

    # Depending on circular economy scenario, apply different measures
    if circular_economy_config is not None:
        gcap_materials_xr_interp, gcap_lifetime_xr_interp = apply_ce_measures_to_elc_generation(gcap_materials_xr_interp,
                                                                                                gcap_lifetime_xr_interp,
                                                                                                circular_economy_config)

    ################################################################################################
    # Prep_data File #

    # The lifetimes are converted to the proper format for the model (dictionary with keys:distribution name, values:datarrays containing distribution parameters)
    gcap_lifetime_xr_interp = convert_lifetime(gcap_lifetime_xr_interp)
    
    # bring preprocessing data into a generic format for the model
    prep_data = {}
    prep_data["lifetimes"] = gcap_lifetime_xr_interp
    prep_data["stocks"] = gcap_da_interp
    prep_data["material_intensities"] = gcap_materials_xr_interp
    prep_data["knowledge_graph"] = create_electricity_graph()
    prep_data["set_unit_flexible"] = str(prism.U_(prep_data["stocks"])) # prism.U_ gives the unit back
    # set_unit_flexible is needed by the model to deal with the fact the in the beginning of the model it doesn't know th data yet and needs to work with a placeholder/flexible unit (see model.py) 

    return prep_data