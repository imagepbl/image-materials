import pandas as pd
import numpy as np
import xarray as xr
import prism

from pathlib import Path

from imagematerials.constants import IMAGE_REGIONS
from imagematerials.concepts import create_region_graph

from imagematerials.read_mym import read_mym_df
from imagematerials.buildings.preprocessing.population import compute_population

from imagematerials.rest_of.preprocessing.regressions_all_materials import (fit_models_all_materials, get_X_max_scaling_factor,
                                                                            make_gompertz_coefs_da, 
                                                                            mean_historic_other_fraction_consumption_to_xr, 
                                                                            historic_other_fraction_consumption_to_xr)

from imagematerials.util import flag_enabled, read_resource_efficiency_flags

def _load_fit(base_directory, fit_dir, filename):
    directory = Path(fit_dir) if fit_dir is not None else Path(base_directory) / "rest-of" / "gompertz_values"
    return xr.load_dataarray(directory / filename, engine="netcdf4")


def read_gompertz_values(base_directory, scenario: str, resource_efficiency_flags: dict = None, *, fit_dir=None):
    """Read the standard or resource-efficient fit for the selected sector coverage."""
    if flag_enabled(resource_efficiency_flags, "rest_of", "FlagResourceEfficiency"):
        print('Using Gompertz coefficients for resource efficiency measures')
        name = "coefs_gompertz_eff.nc"
    else:
        name = "coefs_gompertz.nc"

    return _load_fit(base_directory, fit_dir, name)


def read_historic_diff_cons_data_mean(base_directory, *, fit_dir=None):
    return prism.Q_(_load_fit(base_directory, fit_dir, "diff_cons_all_mean.nc"), "t")


def read_historic_diff_cons_data(base_directory, *, fit_dir=None):
    return prism.Q_(_load_fit(base_directory, fit_dir, "diff_cons_all.nc"), "t")


def read_image_gdp_cap_data(base_directory, image_scenario_directory, *, fit_dir=None):
    max_x = _load_fit(base_directory, fit_dir, "max_x_regressor.nc")
    image_directory = Path(image_scenario_directory)
    gdp_per_capita: pd.DataFrame = read_mym_df(image_directory.joinpath("Socioeconomic", "gdp_pc.scn"))

    # to xarry
    # drop empty and global region
    gdp_per_capita = gdp_per_capita.loc[:, :26]
    gdp_per_capita = gdp_per_capita.rename_axis(index = "time", columns = "Region")

    gdp_per_capita_xr = xr.DataArray(
        data=gdp_per_capita.values,                # Data values from the DataFrame
        dims=["time", "Region"],            # Names for the two dimensions
        coords={"time": gdp_per_capita.index,      # time coordinates from the DataFrame index
                "Region": gdp_per_capita.columns}  # Region coordinates from the DataFrame columns
    )
    gdp_per_capita_xr.coords["Region"]  = [str(x.values) for x in gdp_per_capita_xr.coords["Region"]]
    knowledge_graph_region = create_region_graph()
    gdp_per_capita_xr = knowledge_graph_region.rebroadcast_xarray(gdp_per_capita_xr, output_coords=IMAGE_REGIONS, dim="Region")

    downscaled_gdp_per_capita_xr = gdp_per_capita_xr/max_x # downscale gdp to avoid numerical issues
    return downscaled_gdp_per_capita_xr


def fit_all_materials_save_corrseponding_input_data(path_input_data, path_input_data_image):
    results, _ = fit_models_all_materials(
        path_input_data=path_input_data, path_input_data_image=path_input_data_image
    )
    directory = Path(path_input_data) / "gompertz_values"
    make_gompertz_coefs_da(results, output_dir=directory)
    mean_historic_other_fraction_consumption_to_xr(results, output_dir=directory)
    historic_other_fraction_consumption_to_xr(results, output_dir=directory)
    get_X_max_scaling_factor(results, save=True, output_dir=directory)


def rest_of_preprocessing(base_directory, image_scenario_directory, scenario: str,
                          resource_efficiency_flags_file=None, refit=False, *, fit_dir=None):
    """Load one consistent set of coefficients, scaling factors and historical residuals."""
    base_directory = Path(base_directory)
    if refit:
        if fit_dir is not None:
            raise ValueError("Rebuild the infrastructure fit with python -m examples.fit_rest_with_infrastructure")
        fit_all_materials_save_corrseponding_input_data(base_directory / "rest-of", base_directory / "image")

    resource_efficiency_flags = read_resource_efficiency_flags(resource_efficiency_flags_file)
    gompertz_values = read_gompertz_values(base_directory, scenario, resource_efficiency_flags, fit_dir=fit_dir)
    gdp_per_capita = read_image_gdp_cap_data(base_directory, image_scenario_directory, fit_dir=fit_dir)
    historic_diff_consumption_mean = read_historic_diff_cons_data_mean(base_directory, fit_dir=fit_dir)
    historic_diff_consumption_total = read_historic_diff_cons_data(base_directory, fit_dir=fit_dir)
    population = compute_population(image_scenario_directory, base_directory)
    # Filter to total population from 1971 onward.
    population = population.sel(Area="Total", time=slice(1971, None)).drop_vars("Area")
    # Total is duplicated across Quintile; collapse to a single time x Region series.
    if "Quintile" in population.dims:
        population = population.mean("Quintile")
    # from nr to Region abbreviations
    knowledge_graph_region = create_region_graph()
    population = knowledge_graph_region.rebroadcast_xarray(population, output_coords=IMAGE_REGIONS, dim="Region")

    preprocessing_dict = {
        "gompertz_coefs": gompertz_values,
        "gdp_per_capita": gdp_per_capita,
        "population": population,
        "historic_diff_consumption_mean": historic_diff_consumption_mean,
        "historic_diff_consumption_total": historic_diff_consumption_total
    }
    
    return preprocessing_dict