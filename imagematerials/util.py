import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Union

import netCDF4
import numpy as np
import xarray as xr
import warnings
import prism
import pint
from pint.errors import UnitStrippedWarning

if sys.version_info < (3, 11):
    import tomli as tomllib
else:
    import tomllib

from imagematerials.concepts import KnowledgeGraph
from imagematerials.constants import SUBTYPE_SEPARATOR
from imagematerials.distribution import ALL_DISTRIBUTIONS, NAME_TO_DIST
from imagematerials.vehicles.constants import (
    VEHICLES_SUBTYPES_TO_TYPES
)
from imagematerials.electricity.constants import (
    EPG_SUBTECH_TO_TECH,
)

NONE_SENTINEL = "__NETCDF_NONE_SENTINEL__"
END_YEAR = 2100
INTERMEDIATE_YEAR = 2080

def pandas_to_xarray(df, unit_mapping):
    ds = df.to_xarray()
    # Apply units to each dimension
    for dim in ds.dims:
        if dim in unit_mapping:
            ds[dim].attrs['units'] = unit_mapping[dim]
    return ds.pint.quantify()


def dataset_to_array(xar_dataset: xr.Dataset, main_coor: list[str], extra_dims: list[str],
                     merge: Optional[dict[str, list[str]]]=None) -> xr.DataArray:
    """Convert an xarray dataset to an xarray dataarray.

    Parameters
    ----------
    xar_dataset
        Input xArray dataset.
    main_coor:
        Names of the main coordinate(s) of the dataset, usually time or cohort.
    extra_dims
        Coordinates for the data variables for the input dataset in the correct order.
    merge, optional
        Merge columns in the dataframe for sub modes mainly, by default None, in which case
        nothing is merged. The key should be the name of the resulting coordinate,
        while the value is a list of columns that are the source of this resulting coordinate.
        The values in this list should be also present in the extra_dims argument.
        Merged columns will have their dimensions concatenated with a hyphen
        in between.

    Returns
    -------
        A xArray DataArray with the correct coordinates and dimensions.

    Examples
    --------
    >>> dataset_to_array(xr_data, ["mode", "type", "battery"], merge={"merged_mode": ["mode", "type"]})

    """
    coords = {}
    rename_coords = {}
    for i_coor, coor_name in enumerate(xar_dataset.coords.keys()):
        coords[coor_name] = xar_dataset.coords[coor_name]
        rename_coords[coor_name] = main_coor[i_coor]

    extra_dims = [("mode" if x is None else x) for x in extra_dims]

    # Reverse lookup for the merge dictionary.
    merge_dims = {}
    if merge is not None:
        for key, vals in merge.items():
            merge_dims.update({val: key for val in vals})

    # Compute all the dimensions for the coordinates.
    for i_dim, dim_name in enumerate(extra_dims):
        new_dim_name = dim_name
        if len(extra_dims) == 1 and merge is None:
            dim_values = np.unique([str(x) for x in xar_dataset.data_vars])
        elif dim_name in merge_dims:
            new_dim_name = merge_dims[dim_name]
            cur_merge_dims = merge[new_dim_name]
            if new_dim_name in coords:
                continue
            dim_values = []
            dim_idx = [extra_dims.index(name) for name in cur_merge_dims]
            for cur_data_var in xar_dataset.data_vars:
                dim_values.append(SUBTYPE_SEPARATOR.join(str(cur_data_var[i_dim])
                                                         for i_dim in dim_idx))
            dim_values = np.unique(dim_values)
        else:
            dim_values = np.unique([str(x[i_dim]) for x in xar_dataset.data_vars])

        coords[new_dim_name] = dim_values

    # Create the data array.
    result_array = xr.DataArray(0.0, dims = tuple(coords),
                                coords=coords)
    for dv in xar_dataset.data_vars:
        if len(extra_dims) == 1 and merge is None:
            loc = {extra_dims[0]: dv}
        elif merge is not None:
            loc = {key: str(value) for key, value in zip(extra_dims, dv) if key not in merge_dims}
            for dst, sources in merge.items():
                dst_idx = [extra_dims.index(name) for name in sources]
                dst_key = SUBTYPE_SEPARATOR.join(str(dv[idx]) for idx in dst_idx)
                loc[dst] = dst_key
        else:
            loc = {key: str(value) for key, value in zip(extra_dims, dv)}
        result_array.loc[loc] = xar_dataset[dv].to_numpy()
    return result_array.rename(rename_coords)


def merge_dims(xr_array, dim_one, dim_two):
    if dim_one not in xr_array.coords:
        raise ValueError(f"Dimension {dim_one} not found in data array.")
    if dim_two not in xr_array.coords:
        raise ValueError(f"Dimension {dim_two} not found in data array.")

    new_types = []
    for cur_coor_one in xr_array.coords[dim_one].values:
        for cur_coor_two in xr_array.coords[dim_two].values:
            new_types.append(SUBTYPE_SEPARATOR.join((cur_coor_one, cur_coor_two)))

    new_dims = [dim for dim in xr_array.coords.keys() if dim != dim_two]
    new_coords = {dim: coord.values for dim, coord in xr_array.coords.items() if dim not in [dim_one, dim_two]}
    new_coords.update({dim_one: new_types})
    new_array = xr.DataArray(
        0.0, dims=new_dims,
        coords = new_coords
    )
    # function strips unit, reattach unit, first check if unit exists
    if prism.U_(xr_array) is not None:
        new_array = prism.Q_(new_array, prism.U_(xr_array))
    for cur_coor_one in xr_array.coords[dim_one].values:
        for cur_coor_two in xr_array.coords[dim_two].values:
            new_coor_one = SUBTYPE_SEPARATOR.join((cur_coor_one, cur_coor_two))
            new_array.loc[{dim_one: new_coor_one}] = xr_array.loc[{dim_one: cur_coor_one, dim_two: cur_coor_two}]

    return new_array


def export_to_netcdf(prep_data: dict, out_fp):
    """Export the xarray data to a netcdf4 file.

    Parameters
    ----------
    prep_data
        xArray data from the preprocessing steps.
    out_fp
        Netcdf4 file to write to, recommended extension is .nc.

    """
    new_prep_data = {key: val for key, val in prep_data.items()}
    lifetimes = new_prep_data.pop("lifetimes")
    # xr.Dataset(new_prep_data).to_netcdf(out_fp, group="main", engine="netcdf4")
    xr.Dataset(lifetimes).to_netcdf(out_fp, group="lifetimes", mode="a", engine="netcdf4")
    for key, data in new_prep_data.items():
        try:
            data.to_netcdf(out_fp, group=key, mode="a", engine="netcdf4")

        except AttributeError:
            with netCDF4.Dataset(out_fp, "a") as rootgrp:
                if data is None:
                    setattr(rootgrp, key, NONE_SENTINEL)
                else:
                    setattr(rootgrp, key, data)


def import_from_netcdf(in_fp) -> dict:
    """Import the xarray data from a netcdf4 file.

    Parameters
    ----------
    in_fp
        File to read the xarray data file from (usualy with *.nc).

    Returns
    -------
        Dictionary containing the data arrays and datasets.

    """
    prep_data_dict = {}
    lt = xr.open_dataset(in_fp, group="lifetimes", engine="netcdf4").load()

    prep_data_dict["lifetimes"] = {dist_name: arr.dropna("Type")
                                            for dist_name, arr in lt.items()}
    # prep_data = xr.open_dataset(in_fp, group="main", engine="netcdf4").load()
    # prep_data_dict = {key: value for key, value in prep_data.items()}
    with netCDF4.Dataset(in_fp, "r") as data:
        all_groups = list(data.groups.keys())
        # Get attributes
        for key, val in data.__dict__.items():
            if val == NONE_SENTINEL:
                prep_data_dict[key] = None
            else:
                prep_data_dict[key] = val
    all_groups.remove("lifetimes")
    for key in all_groups:
        prep_data_dict[key] = xr.open_dataarray(in_fp, group=key, engine="netcdf4").load()

        if key == "knowledge_graph":
            prep_data_dict[key] = KnowledgeGraph.from_dataarray(prep_data_dict[key])
    return prep_data_dict


def summarize_prep_data(data):
    all_summary = {}
    for data_name, array in data.items():
        if isinstance(array, (dict, xr.Dataset)):
            all_summary[data_name] = summarize_prep_data(array)
        elif isinstance(array, xr.DataArray):
            all_summary[data_name] = _summarize_array(array)
        elif isinstance(array, KnowledgeGraph):
            continue
        elif isinstance(array, pint.Unit):
            continue
        elif array is None:
            all_summary[data_name] = array
        elif isinstance(array, str):
            all_summary[data_name] = array
        else:
            raise ValueError(f"Cannot compare data with name '{data_name}' with type {type(array)}")

    return normalize_dict(all_summary)


def _summarize_array(array):
    all_summary = {}
    for drop_coor in array.coords.keys():
        sum_over = set(x for x in list(array.coords.keys())) - set({drop_coor})
        summary = array.sum(sum_over)
        summary.attrs = array.attrs
        all_summary[drop_coor] = _listify(summary.to_dict())
    return all_summary


def _listify(data):
    if isinstance(data, dict):
        return {str(key): _listify(value) for key, value in data.items()}
    elif isinstance(data, tuple):
        return list(data)
    return data


def rebroadcast_prep_data(prep_data, knowledge_graph, dim, output_coords):
    new_prep_data = {}
    for data_name, data in prep_data.items():
        if not isinstance(data, xr.DataArray) or dim not in data.coords:
            new_prep_data[data_name] = data
        else:
            new_prep_data[data_name] = knowledge_graph.rebroadcast_xarray(data, output_coords, dim=dim)
    return new_prep_data


def read_climate_policy_config(scenario_folder) -> dict:
    """Extract data from a .toml-file.

    Parameters
    ----------
    scenario_folder
        Path to file that must be read

    Returns
    -------
        Dictionary containing the contents of the toml-file

    """
    return _read_config(scenario_folder)


def read_circular_economy_data(data_file: Union[Path, str, None]) -> dict:
    """Read circular economy / resource efficiency parameter data from one TOML file.

    Parameters
    ----------
    data_file
        Path to a circular_economy_data.toml file, or a directory containing one named
        'circular_economy_data.toml'. If None, returns an empty dict.

    Returns
    -------
        Nested dictionary keyed by sector, then flag name, e.g.
        data["buildings"]["FlagLifetimeExtension"]["eol_reuse_rate_2060"].

    """
    if data_file is None:
        return {}
    data_file = Path(data_file)
    if data_file.is_dir():
        data_file = data_file / "circular_economy_data.toml"
    with open(data_file, "rb") as f:
        return tomllib.load(f)


# Flags that may only be enabled if another flag is also enabled, because the
# dependent measure builds on the output of the flag it depends on, e.g. floorspace
# reduction assumes the floorspace trajectory has already been calibrated.
DEPENDENT_FLAGS = (
    ("buildings", "FlagFloorSpaceReductionResidential", "FlagFloorSpaceCalibrationResidential"),
    ("buildings", "FlagFloorSpaceReductionCommercial", "FlagFloorSpaceCalibrationCommercial"),
)

# Groups of flags within one sector of which at most one may be True at a time,
# because they are two implementations of the same measure.
# FlagLifetimeExtensionSlow applies the regional lifetime targets from
# circular_economy_data.toml on top of the SSP2_CP database;
# FlagLifetimeExtension2D_RE instead swaps in the pre-built SSP2_2D_RE lifetime
# database. Enabling both would double-count.
MUTUALLY_EXCLUSIVE_FLAGS = (
    ("buildings", ("FlagLifetimeExtensionSlow", "FlagLifetimeExtension2D_RE")),
)


def validate_resource_efficiency_flags(resource_efficiency_flags: dict) -> None:
    """Check resource-efficiency flag combinations are valid.

    Parameters
    ----------
    resource_efficiency_flags
        Nested dictionary as returned by read_resource_efficiency_flags.

    Raises
    ------
    ValueError
        If a flag is True while a flag it depends on (see DEPENDENT_FLAGS) is not,
        or if more than one flag in a mutually exclusive group (see
        MUTUALLY_EXCLUSIVE_FLAGS) is True.

    """
    if not resource_efficiency_flags:
        return
    for sector, dependent_flag, required_flag in DEPENDENT_FLAGS:
        if flag_enabled(resource_efficiency_flags, sector, dependent_flag) and not \
                flag_enabled(resource_efficiency_flags, sector, required_flag):
            raise ValueError(
                f"'{dependent_flag}' requires '{required_flag}' to also be True "
                f"in [{sector}] of resource_efficiency_flags.toml."
            )
    for sector, group in MUTUALLY_EXCLUSIVE_FLAGS:
        enabled = [f for f in group if flag_enabled(resource_efficiency_flags, sector, f)]
        if len(enabled) > 1:
            raise ValueError(
                f"Flags {enabled} in [{sector}] of resource_efficiency_flags.toml are "
                f"mutually exclusive; enable at most one of {list(group)}."
            )


def read_resource_efficiency_flags(flags_file: Union[Path, str, None]) -> dict:
    """Read the resource-efficiency on/off flags from a flags TOML file.

    Parameters
    ----------
    flags_file
        Path to a resource_efficiency_flags.toml file, or a directory containing one
        named 'resource_efficiency_flags.toml'. If None, all flags default to False
        (no circular economy / resource efficiency measures applied).

    Returns
    -------
        Nested dictionary keyed by sector then flag name, e.g.
        flags["buildings"]["FlagLifetimeExtension"].

    Raises
    ------
    ValueError
        If a dependent flag is True without its prerequisite (see DEPENDENT_FLAGS).

    """
    if flags_file is None:
        return {}
    flags_file = Path(flags_file)
    if flags_file.is_dir():
        flags_file = flags_file / "resource_efficiency_flags.toml"
    with open(flags_file, "rb") as f:
        flags = tomllib.load(f)
    validate_resource_efficiency_flags(flags)
    return flags


def flag_enabled(resource_efficiency_flags: dict, sector: str, flag_name: str) -> bool:
    """Check whether a named resource-efficiency flag is enabled for a sector.

    Parameters
    ----------
    resource_efficiency_flags
        Nested dictionary as returned by read_resource_efficiency_flags. May be None,
        in which case every flag is considered disabled.
    sector
        Sector the flag belongs to, e.g. 'buildings', 'vehicles', 'electricity', 'end_of_life'.
    flag_name
        Name of the flag, e.g. 'FlagLifetimeExtension'.

    Returns
    -------
        True if the flag is present and set to True, False otherwise.

    """
    if not resource_efficiency_flags:
        return False
    return bool(resource_efficiency_flags.get(sector, {}).get(flag_name, False))


def resolve_circular_economy_scenario(circular_economy_scenarios_dir: Union[Path, str],
                                       scenario_name: Union[str, None]) -> Path:
    """Resolve a named circular economy scenario to its data folder.

    Each named scenario is a self-contained subfolder of
    circular_economy_scenarios_dir holding its own
    'resource_efficiency_flags.toml' and 'circular_economy_data.toml', e.g.
    '<circular_economy_scenarios_dir>/narrow_product/'.

    Parameters
    ----------
    circular_economy_scenarios_dir
        The base 'circular_economy_scenarios' directory (containing one
        subfolder per named scenario).
    scenario_name
        Name of the scenario subfolder. If None, resolves to the 'base'
        scenario (every flag disabled).

    Returns
    -------
        Path to the resolved scenario folder, suitable for passing as both
        circular_economy_data_file and resource_efficiency_flags_file.

    Raises
    ------
    FileNotFoundError
        If the corresponding scenario folder doesn't exist.

    """
    circular_economy_scenarios_dir = Path(circular_economy_scenarios_dir)
    if scenario_name is None:
        scenario_name = "base"

    scenario_dir = circular_economy_scenarios_dir / scenario_name
    if not scenario_dir.is_dir():
        raise FileNotFoundError(
            f"No circular economy scenario folder found at {scenario_dir}"
        )
    return scenario_dir


def _read_config(scenario_folder) -> dict:
    """Extract data from a .toml-file.

    Parameters
    ----------
    scenario_folder
        Path to file that must be read

    Returns
    -------
        Dictionary containing the contents of the toml-file

    """
    # Turn the path into a Path object, if it wasn't already
    scenario_folder = Path(scenario_folder)
    with open(scenario_folder / "config.toml", "rb") as f:
        config_dict = tomllib.load(f)

    config_dict['config_file_path'] = scenario_folder.resolve()

    return config_dict


def convert_lifetime(lifetimes):
    if isinstance(lifetimes, xr.Dataset):
        return convert_lifetime_dataset(lifetimes)
    elif isinstance(lifetimes, xr.DataArray):
        return convert_lifetime_dataarray(lifetimes)
    else:
        raise TypeError("Input must be an xarray.Dataset or xarray.DataArray")


def convert_lifetime_dataset(lifetime_dataset: xr.Dataset) -> dict[str, xr.DataArray]:
    """Convert dataset with lifetimes to a dictonary.

    With keys = name of the distribution applied to the lifetimes (folded_normal, Weibull)
    values = xarray DataArray with the scipy parameters for the distribution

    This conversion should probably move to the preprocessing stage after we figure out
    the exact details of what the output should look like.

    Parameters
    ----------
    lifetime_dataset
        The input is a xarray dataset. It is supposed to be in a very particular format:
        it contains the parameters for each of the modes. However, the distribution types are not
        the same for each of the modes. Thus, the distribution types need to be inferred from the
        names of the parameters that are given. If multiple parameter sets for multiple distributions
        are given, the Weibull distribution is given preference over the FoldedNormal distribution.
        Only works when the dataset has dimensions (mode, param) and coordinate 'year'. #TODO: make
        it more flexible to work with Year, Time, Cohort, not only year?

    Returns
    -------
        A dictionary that contains a data array for each of the distributions.
        Given the setup there is an implicit assumption that only one distribution is used for each
        of the modes. If distribution types change over time, this data structure needs to be
        adjusted.

    """
    # 1. Build a dictionary of parameters available for each mode (technology)
    mode_param = defaultdict(list)
    for mode, par in lifetime_dataset.data_vars:
        mode_param[mode].append(par)

    # 2. Determine which distributions correspond to which modes
    dist_mode = defaultdict(list)
    modes_done = set()  # temporary
    for dist in ALL_DISTRIBUTIONS:
        for mode, param in mode_param.items():
            if mode not in modes_done and dist.has_param(param):
                dist_mode[dist.name].append(mode)
                modes_done.add(mode)

    # Raise error if nothing matched
    if not any(dist_mode.values()):
        accepted_params = {dist.name: dist.params for dist in ALL_DISTRIBUTIONS}
        raise ValueError(
        "No distributions matched the dataset. \n"
        "Possible cause: parameter name mismatch (e.g., 'stdv' vs 'stdev').\n"
        f"Accepted parameter names per distribution:\n{accepted_params}"
        )

    # 3. Build output arrays for each distribution
    ret_scipy_params = {}
    for dist_name, mode_list in dist_mode.items():
        if len(mode_list) == 0:
            continue
        dist = NAME_TO_DIST[dist_name]

        array = xr.DataArray(
            0.0, dims=("time", "Type", "ScipyParam"),
            coords={
                "time": lifetime_dataset.coords["year"].to_numpy(),
                "Type": mode_list,
                "ScipyParam": dist.variable_scipy_param})

        for mode in mode_list:
            orig_param_dict = {}
            for param in dist.params:
                if (str(mode), param) not in lifetime_dataset.data_vars:
                    raise ValueError(
                        f"Missing expected parameter '{param}' for mode '{mode}'. "
                        "Please verify that all required distribution parameters are present"
                        " in the dataset."
                    )
                orig_param_dict[param] = lifetime_dataset.data_vars[str(mode), param].to_numpy()

            scipy_params = dist.get_param(orig_param_dict)

            for cur_scipy_key, cur_scipy_par in scipy_params.items():
                if cur_scipy_key in dist.variable_scipy_param:
                    array.loc[:, str(mode), cur_scipy_key] = cur_scipy_par
                else:
                    array.attrs[cur_scipy_key] = cur_scipy_par

        ret_scipy_params[dist_name] = array

    return ret_scipy_params


def convert_lifetime_dataarray(lifetime_dataarray: xr.DataArray) -> dict[str, xr.DataArray]:
    """Convert DataArray with lifetimes to a dictonary.

    With keys = name of the distribution applied to the lifetimes (folded_normal, Weibull)
    values = xarray DataArray with the scipy parameters for the distribution

    Parameters
    ----------
    lifetime_dataarray : xr.DataArray
        DataArray with dimensions (DistributionParams, Cohort, Type), containing lifetime parameters. 

    Returns
    -------
    dict[str, xr.DataArray]
        Dictionary containing one DataArray per distribution, with dimensions (time, Type, ScipyParam),
        fully preserving coordinates for compatibility with downstream code.

    """
    #TODO: make it more flexible to work with Year, Time, year, not only Cohort?
    #TODO: works only when all modes ('Type') have the same distribution, so the same parameters in DistributionParams.
    # -> Support cases where different modes use different distributions with different parameters. In this case,
    # different parameters would be within DistributionParams (mean, stedv, shape, scale), and the values associated with 
    # modes in the Type coordinate would be either the right value for that distribution parameters, or NaN for the distribution parameters that do not apply to that mode.

    # 1. Build a dictionary of parameters available for each mode (technology)
    mode_param = defaultdict(list)
    for mode in lifetime_dataarray.coords["Type"].values:
        for par in lifetime_dataarray.coords["DistributionParams"].values:
            mode_param[mode].append(str(par))

    # 2. Determine which distributions correspond to which modes
    dist_mode = defaultdict(list)
    modes_done = set()
    for dist in ALL_DISTRIBUTIONS:
        for mode, param_list in mode_param.items():
            if mode not in modes_done and dist.has_param(param_list):
                dist_mode[dist.name].append(mode)
                modes_done.add(mode)

    # Raise error if nothing matched
    if not any(dist_mode.values()):
        accepted_params = {dist.name: dist.params for dist in ALL_DISTRIBUTIONS}
        raise ValueError(
        "No distributions matched the dataset. \n"
        "Possible cause: parameter name mismatch (e.g., 'stdv' vs 'stdev').\n"
        f"Accepted parameter names per distribution:\n{accepted_params}"
        )

    # 3. Build output arrays for each distribution
    ret_scipy_params = {}
    for dist_name, mode_list in dist_mode.items():
        if not mode_list:
            continue
        dist = NAME_TO_DIST[dist_name]

        array = xr.DataArray(
            0.0,
            dims=("time", "Type", "ScipyParam"),
            coords={
                "time": lifetime_dataarray.coords["Cohort"].to_numpy(),
                "Type": mode_list,
                "ScipyParam": dist.variable_scipy_param,
            },
        )

        for mode in mode_list:
            orig_param_dict = {}
            for param in dist.params:
                if param not in lifetime_dataarray.coords["DistributionParams"].values:
                    raise ValueError(
                        f"Missing expected parameter '{param}' for mode '{mode}'. "
                        "Please verify that all required distribution parameters are present in the dataset."
                    )
                orig_param_dict[param] = lifetime_dataarray.sel(Type=mode, DistributionParams=param).values

            scipy_params = dist.get_param(orig_param_dict)

            for cur_scipy_key, cur_scipy_par in scipy_params.items():
                if cur_scipy_key in dist.variable_scipy_param:
                    array.loc[:, str(mode), cur_scipy_key] = cur_scipy_par
                else:
                    array.attrs[cur_scipy_key] = cur_scipy_par

        ret_scipy_params[dist_name] = array

    return ret_scipy_params


def _extrap_to_zero(times, first_value, method='linear'):
    """Generate values ramping from 0 at times[0] to first_value at times[-1]. Used in interpolate_xr().

    Parameters
    ----------
    times : np.ndarray
        Array of time steps for the ramp.
    first_value : float
        Target value at the end of the ramp.
    method : str
        'linear'      : straight line
        'exponential' : exponential growth, slow start then accelerating
        'logistic'    : S-curve, slow start, fast middle, slow end

    """
    n = len(times)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([first_value])  # only one point, just return the target value

    # normalized x from 0 to 1
    x = np.linspace(0, 1, n)

    if method == 'linear':
        return first_value * x

    elif method == 'exponential':
        # exponential: y = first_value * (e^(kx) - 1) / (e^k - 1)
        # k controls steepness; higher k = more convex (slower start)
        k = 5
        return first_value * (np.exp(k * x) - 1) / (np.exp(k) - 1)

    elif method == 'logistic':
        # S-curve centered at midpoint, scaled to pass through (0,0) and (1, first_value)
        k = 10  # steepness
        x0 = 0.5  # midpoint
        s = 1 / (1 + np.exp(-k * (x - x0)))
        # rescale so it passes exactly through 0 and first_value
        s = (s - s[0]) / (s[-1] - s[0])
        return first_value * s

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'linear', 'exponential', or 'logistic'.")

def interpolate_xr(data_array: xr.DataArray, 
                   t_start: int | float | dict,
                   t_end: int | float,
                   interp_method: str='linear',
                   extrap_before: str='constant',
                   extrap_before_method: str='linear'):
    """Interpolate a DataArray and extend its boundary values beyond available data to span t_start - t_end.

    The function performs (linear) interpolation between all existing time
    coordinates in the input DataArray and fills values outside the
    original time range with either the first and last available data, respectively,
    or performs an extrapolation to 0 at t_start.
    If t_start is a dict, different start years can be specified per Region,
    with values linearly interpolated to 0 at the region-specific start year,
    and zero-filled between the global t_start and the region-specific start year.

    Parameters
    ----------
    data_array : xarray.DataArray
        Input DataArray with a 'time' coordinate containing numeric values (e.g. 2020, 2050).
    t_start : int, float, or dict
        Start year for the interpolation range. If a dict, keys are Region names
        and values are the year at which that region's data reaches 0. Regions not
        in the dict fall back to the minimum of the dict values.
    t_end : int or float
        End year for the interpolation range.
    interp_method : str, optional
        Interpolation method to use (default is 'linear'). See xarray documentation
        for available methods.
    extrap_before : str, optional
        How to handle values before the first available data point.
        - 'constant' : fill with the first available value (default)
        - 'zero'     : linearly ramp down to 0 at t_start (or region-specific start if t_start is a dict)
    extrap_before_method : str, optional
        If extrap_before is 'zero', this controls the shape of the ramp:
        - 'linear'      : straight line (default)
        - 'exponential' : exponential growth, slow start then accelerating
        - 'logistic'    : S-curve, slow start, fast middle, slow end

    Returns
    -------
    xarray.DataArray
        DataArray interpolated across the full range from `t_start` to `t_end`

    Note
    ----
    Units are temporarily stripped during interpolation but are reattached
    before returning the result. The corresponding warning is suppressed.

    """
    # Determine which dimension to use
    dim = 'time' if 'time' in data_array.dims else 'Cohort'

    # The interpolations strips the unit, so save it here and reattach later
    unit = prism.U_(data_array)
    data_array = prism.M_(data_array)  # strip unit to avoid UnitStrippedWarning

    # Get the coordinate values along that dimension
    coord_values = data_array[dim].values

    # --- Determine global t_start ---
    if isinstance(t_start, dict):
        global_t_start = min(t_start.values())
    else:
        global_t_start = t_start

    new_range = np.arange(global_t_start, t_end + 1)

    # --- In case NaNs exist, fill them first ---

    data_array = data_array.interpolate_na(dim=dim)

    # --- Handle the single-entry case ---
    # With only one coordinate value, (linear) interpolation is undefined.
    # Add one duplicate point at a range boundary so interp is defined and
    # produces a constant series
    if data_array.sizes[dim] == 1:
        anchor = t_end if data_array[dim].values[0] != t_end else global_t_start
        extra = data_array.isel({dim: [0]}).assign_coords({dim: [anchor]})
        data_array = xr.concat([data_array, extra], dim=dim)

    # --- Interpolate over full time range ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnitStrippedWarning)
        da_interp = data_array.interp({dim: new_range}, method=interp_method)

    # --- Fill beyond last data point (always constant) ---
    da_interp.loc[{dim: slice(coord_values.max(), None)}] = da_interp.sel({dim: coord_values.max()})

    # --- Handle extrapolation before first data point ---
    if isinstance(t_start, dict) and 'Region' in data_array.dims:
        # Region-specific start years — must iterate over regions
        regions = data_array.Region.values
        fallback_year = global_t_start #if not isinstance(t_start, dict) else min(t_start.values())

        for region in regions:
            region_start = t_start.get(region, fallback_year) if isinstance(t_start, dict) else t_start
            first_value = float(da_interp.sel(Region=region, **{dim: coord_values.min()}).values)

            if extrap_before == 'zero':
                # ramp from 0 at region_start to first_value at coord_values.min()
                ramp_times = np.arange(region_start, coord_values.min() + 1)
                # ramp_values = np.linspace(0, first_value, len(ramp_times))
                ramp_values = _extrap_to_zero(ramp_times, first_value, method=extrap_before_method)
                da_interp.loc[{dim: ramp_times, 'Region': region}] = ramp_values

                # zero-fill between global_t_start and region_start if there's a gap
                if region_start > global_t_start:
                    zero_times = np.arange(global_t_start, region_start)
                    da_interp.loc[{dim: zero_times, 'Region': region}] = 0.0

            else:  # 'constant'
                da_interp.loc[{dim: slice(None, coord_values.min()), 'Region': region}] = first_value

    elif isinstance(t_start, dict):
        raise ValueError("t_start is a dict but 'Region' is not a dimension in the DataArray.")

    else:
        # Uniform t_start — broadcast directly, no need to loop over regions       
        first_slice = da_interp.sel({dim: coord_values.min()})
        last_slice = da_interp.sel({dim: coord_values.max()})

        if extrap_before == 'zero':
            ramp_times = np.arange(global_t_start, coord_values.min() + 1)
            # Compute ramp for each element, then reassemble into the right shape
            # first_slice has shape (2, 34) — apply _extrap_to_zero per scalar value
            ramp_values = xr.apply_ufunc(
                lambda val: _extrap_to_zero(ramp_times, val, method=extrap_before_method),
                first_slice,
                vectorize=True,
                output_core_dims=[[dim]],
                dask='parallelized',
            )
            ramp_values[dim] = ramp_times
            da_interp.loc[{dim: ramp_times}] = ramp_values.transpose(*da_interp.dims)
        else:  # 'constant'
            da_interp.loc[{dim: slice(None, coord_values.min())}] = first_slice
            da_interp.loc[{dim: slice(coord_values.max(), None)}] = last_slice

    # --- Reattach unit ---
    if unit != prism.Unit('dimensionless'):
        da_interp = prism.Q_(da_interp, unit)

    return da_interp

def fill_unused_materials(mi: xr.DataArray,
                          unit: str,
                          cohort_dim: str = "Cohort") -> xr.DataArray:
    """Set to 0 the type/material combinations that are NaN for ALL cohorts
    ("material not used in this technology"). Partial NaNs (missing years) are
    left untouched and reported.
    """
    all_nan = mi.isnull().all(dim=cohort_dim)       # dims: everything except Cohort
    partial = mi.isnull().any(dim=cohort_dim) & ~all_nan

    if partial.any():
        bad = partial.to_series()
        bad = bad[bad].index.tolist()               # list of (Region, Type, material) tuples
        warnings.warn(
            f"Material intensities have missing cohorts (not filled): {bad}",
            RuntimeWarning,
        )

    return mi.where(~all_nan, prism.Q_(0.0, unit))  # keep mi where NOT all-NaN, else 0

def scenario_change(arr: xr.DataArray, base_year: int, target_year: int, change: dict,
                    implementation_rate: str, data_type: Optional[str]=None,
                    steepness: float=0.5) -> xr.DataArray:
    """Apply a time-based change to values in a Xarray.

    Between a base and target year using a specified implementation method.

    Parameters
    ----------
    arr
        A time-indexed Xarray containing mode-specific values, such as lifetime or mileage.
    base_year
        The starting year for the change.
    target_year
        The year by which the full change should be achieved.
    change
        A dictionary mapping modes to percentage increases (e.g., {'Cars': 20} for +20%).
    implementation_rate
        The implementation method; one of 'linear', 'immediate', or 's-curve'.
    data_type
        Indicates what kind of data is being modified; one of 'lifetime' or 'mileages'.
    steepness
        Steepness parameter for the 's-curve' implementation; default is 0.5.


    Returns
    -------
        A new Xarray with updated values for each year between base_year and target_year, and interpolated values where necessary.

    Raises
    ------
    ValueError
        If the implementation method is unsupported or if the specified column is not found in the DataFrame.

    Notes
    -----
    For verhicles, this function has an implementation that works on Pandas dataframes.

    """
    result = arr.copy()

    for region, increase in change.items():
        base_val = result.loc[{"time": target_year, "Region": region}]  # kept (not relied on)
        if region in result.Region:
            if implementation_rate == 'linear':
                # ramp progress: 0 at base_year, 1 at target_year, held at 1 after
                span = max(1, target_year - base_year)
                # apply to each year explicitly to preserve structure
                for year in range(base_year, target_year + 1):
                    progress = (year - base_year) / span
                    result.loc[{"time": year, "Region": region}] = (
                        arr.loc[{"time": year, "Region": region}] * (1 + (increase / 100.0) * progress)
                    )
                # after target_year, full effect but still relative to same-year baseline
                result.loc[{"time": slice(target_year + 1, None), "Region": region}] = (
                    arr.loc[{"time": slice(target_year + 1, None), "Region": region}] * (1 + increase / 100.0)
                )
                # keep explicit anchor years (only when data_type is set,
                # e.g. vehicles with sparse time steps)
                if data_type is not None:
                    if 'INTERMEDIATE_YEAR' in globals():
                        result.loc[{"Time": INTERMEDIATE_YEAR, "Region": region}] = (
                            arr.loc[{"Time": INTERMEDIATE_YEAR, "Region": region}] * (1 + increase / 100.0)
                        )
                    if 'END_YEAR' in globals():
                        result.loc[{"Time": END_YEAR, "Region": region}] = (
                            arr.loc[{"Time": END_YEAR, "Region": region}] * (1 + increase / 100.0)
                        )

            elif implementation_rate == 'immediate':
                # unchanged up to base_year; full step from base_year+1 onward, relative to same-year baseline
                result.loc[{"time": slice(None, base_year), "Region": region}] = \
                    arr.loc[{"time": slice(None, base_year), "Region": region}]
                result.loc[{"time": slice(base_year + 1, None), "Region": region}] = \
                    arr.loc[{"time": slice(base_year + 1, None), "Region": region}] * (1 + increase / 100.0)

            elif implementation_rate == 's-curve':
                years = list(range(base_year, target_year + 1))
                mid_year = (base_year + target_year) / 2
                # normalize logistic so progress(base)=0 and progress(target)=1
                s0 = 1.0 / (1.0 + np.exp(-steepness * (base_year - mid_year)))
                s1 = 1.0 / (1.0 + np.exp(-steepness * (target_year - mid_year)))
                for year in years:
                    s = 1.0 / (1.0 + np.exp(-steepness * (year - mid_year)))
                    progress = np.clip((s - s0) / (s1 - s0), 0.0, 1.0)
                    result.loc[{"time": year, "Region": region}] = (
                        arr.loc[{"time": year, "Region": region}] * (1 + (increase / 100.0) * progress)
                    )
                # after target_year, full effect relative to same-year baseline
                result.loc[{"time": slice(target_year + 1, None), "Region": region}] = (
                    arr.loc[{"time": slice(target_year + 1, None), "Region": region}] * (1 + increase / 100.0)
                )
            else: 
                raise ValueError(f"Unknown implementation method: '{implementation_rate}'. "
                                  "Supported methods are 'immediate', 'linear', and 's-curve'.")
        else:
            raise ValueError(f"Region {region} not found in DataArray.")
    return result.interpolate_na("time", method="cubic")


def apply_relative_change_per_region(arr: xr.DataArray, base_year: int, target_year: int, increase: float,
                            implementation_rate: str, data_type: Optional[str]=None,
                            steepness: float=0.5) -> xr.DataArray:
    """Apply a uniform percentage increase across all regions (columns).

    In the DataFrame using a specified implementation method.

    Parameters
    ----------
    arr (xarray):
        A time-indexed Xarray with regions as columns and a common structure across all regions.
        base_year (int): The starting year for the change.
        target_year (int): The year by which the full change should be achieved.
    increase:
        The percentage increase to apply to all regions (e.g., 10 for +10%).
        implementation_rate (str): The implementation method; one of 'linear', 'immediate', or 's-curve'.
        data_type (str): Indicates what kind of data is being modified; one of 'lifetime' or 'mileages'.
        steepness (float, optional): Steepness parameter for the 's-curve' implementation; default is 0.5.

    Returns
    -------
        array: An xarray with updated values for each region, aligned by year (index).

    """
    results = []
    for region, subarr in arr.groupby('Region'):
        regional_subarr = subarr.copy()
        result = scenario_change(
            regional_subarr, 
            base_year=base_year, 
            target_year=target_year, 
            change={region: float(increase.loc[{"Region": region}].item())}, 
            implementation_rate=implementation_rate, 
            data_type=data_type, 
            steepness=steepness,
        )
        results.append(result)
    # Concatenate results along columns (axis=1), aligning on index
    return xr.concat(results, 'Region')

def apply_relative_change_per_type(arr: xr.DataArray, 
                             base_year: int, 
                             target_year: int, 
                             change: dict,
                             implementation_rate: str, 
                             data_sector: Optional[str]=None, 
                             data_type: Optional[str]=None, 
                             steepness: float=0.5
                             ) -> xr.DataArray:
    r"""Apply CE measures to an xarray DataArray over time for (technology) types.

    The function modifies values by applying a percentage change according to a chosen
    implementation pathway (immediate, linear, or s-curve) between a base year and a target year.
    Changes are applied relative to the same-year baseline and preserve the original data structure.

    Parameters
    ----------
    arr : xr.DataArray
        Input DataArray containing a time dimension ('time' or 'Cohort') and a type
        classification dimension ('Type' or 'SuperType').
    base_year : int
        Year at which the implementation of lightweighting begins.
    target_year : int
        Year by which the full lightweighting effect is achieved.
    change : dict
        Mapping of type (matching entries in the type dimension) to percentage change
        to apply (e.g., {\"Solar PV\": -10} for a 10% reduction).
    implementation_rate : str
        Implementation pathway. One of {'immediate', 'linear', 's-curve'}.
    data_sector : str, optional
        To which sector data belong (e.g., 'electricity grid').
    data_type : str, optional
        Type of data being processed. Needed for the case of modifying lifetime distributions.
        Acccepted value is 'lifetime'.
    steepness : float, default 0.5
        Steepness parameter for the logistic function when using the 's-curve' implementation.

    Returns
    -------
    xr.DataArray
        A new DataArray with ce measure applied along the time dimension.

    Raises
    ------
    ValueError
        If required dimensions are missing, a specified vehicle type is not found,
        or an unsupported implementation_rate is provided.

    Notes
    -----
    - Supports DataArrays with either 'time' or 'Cohort' as the temporal dimension.
    - Supports either 'Type' or 'SuperType' as the vehicle classification dimension.
    - A pandas-based implementation exists for vehicle-level data.
    - A general xarray-based version is available in general utilities for regional data.

    """
    result = arr.copy()

    # Determine time and type dimensions (to support different types of DataArrays)
    if "time" in arr.dims:
        time_dim = "time"
    elif "Cohort" in arr.dims:
        time_dim = "Cohort"
    else:
        raise ValueError("Input DataArray must have either 'time' or 'Cohort' dimension.")

    if "Type" in arr.dims:
        type_dim = "Type"
    elif "SuperType" in arr.dims:
        type_dim = "SuperType"
    else:
        raise ValueError("Input DataArray must have either 'Type' or 'SuperType' dimension.")

    # If CE measures are only specified for aggregated grid items, expand to all relevant types
    # if data_sector == 'electricity grid':
    #     change = expand_change_dict_for_grid_items(change)

    # map parent-tech changes onto subtechs actually present
    change = expand_change_dict_for_subtech(change, available_types=result[type_dim].values, data_sector=data_sector)

    # If data_type is 'lifetime', we need to determine which distribution parameter to modify
    if data_type == "lifetime":
        dist_param = 'mean'
    elif data_type is None:
        pass
    else:
        raise ValueError(f"Unknown data_type: '{data_type}'. Supported types are 'lifetime' or None.")

    for type_stock, increase in change.items():
        if type_stock in result[type_dim]:
            if implementation_rate == 'linear':
                # ramp progress: 0 at base_year, 1 at target_year, held at 1 after
                span = max(1, target_year - base_year)
                # apply to each year explicitly to preserve structure
                for year in range(base_year + 1, target_year + 1):
                    progress = (year - base_year) / span
                    if data_type == "lifetime":
                        result.loc[{time_dim: year, type_dim: type_stock, "DistributionParams": dist_param}] = (
                            arr.loc[{time_dim: year, type_dim: type_stock, "DistributionParams": dist_param}] * (1 + ((increase / 100.0) * progress))
                        )
                    else:
                        result.loc[{time_dim: year, type_dim: type_stock}] = (
                            arr.loc[{time_dim: year, type_dim: type_stock}] * (1 + ((increase / 100.0) * progress))
                        )
                # after target_year, full effect but still relative to same-year baseline
                if data_type == "lifetime":
                    result.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock, "DistributionParams": dist_param}] = (
                        arr.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock, "DistributionParams": dist_param}] * ((1 + increase / 100.0))
                    )
                else:
                    result.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock}] = (
                        arr.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock}] * ((1 + increase / 100.0))
                    )

            elif implementation_rate == 'immediate':
                # unchanged up to base_year; full step from base_year+1 onward, relative to same-year baseline
                if data_type == "lifetime":
                    result.loc[{time_dim: slice(None, base_year), type_dim: type_stock, "DistributionParams": dist_param}] = \
                        arr.loc[{time_dim: slice(None, base_year), type_dim: type_stock, "DistributionParams": dist_param}]
                    result.loc[{time_dim: slice(base_year + 1, None), type_dim: type_stock, "DistributionParams": dist_param}] = \
                        arr.loc[{time_dim: slice(base_year + 1, None), type_dim: type_stock, "DistributionParams": dist_param}] * (1 + increase / 100.0)
                else:
                    result.loc[{time_dim: slice(None, base_year), type_dim: type_stock}] = \
                        arr.loc[{time_dim: slice(None, base_year), type_dim: type_stock}]
                    result.loc[{time_dim: slice(base_year + 1, None), type_dim: type_stock}] = \
                        arr.loc[{time_dim: slice(base_year + 1, None), type_dim: type_stock}] * (1 + increase / 100.0)

            elif implementation_rate == 's-curve':
                years = list(range(base_year, target_year + 1))
                mid_year = (base_year + target_year) / 2
                # normalize logistic so progress(base)=0 and progress(target)=1
                s0 = 1.0 / (1.0 + np.exp(-steepness * (base_year - mid_year)))
                s1 = 1.0 / (1.0 + np.exp(-steepness * (target_year - mid_year)))
                for year in years:
                    s = 1.0 / (1.0 + np.exp(-steepness * (year - mid_year)))
                    progress = np.clip((s - s0) / (s1 - s0), 0.0, 1.0)
                    if data_type == "lifetime":
                        result.loc[{time_dim: year, type_dim: type_stock, "DistributionParams": dist_param}] = (
                            arr.loc[{time_dim: year, type_dim: type_stock, "DistributionParams": dist_param}] * (1 + (increase / 100.0) * progress)
                        )
                    else:
                        result.loc[{time_dim: year, type_dim: type_stock}] = (
                            arr.loc[{time_dim: year, type_dim: type_stock}] * (1 + (increase / 100.0) * progress)
                        )
                # after target_year, full effect relative to same-year baseline
                if data_type == "lifetime":
                    result.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock, "DistributionParams": dist_param}] = (
                        arr.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock, "DistributionParams": dist_param}] * (1 + increase / 100.0)
                    )
                else:
                    result.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock}] = (
                        arr.loc[{time_dim: slice(target_year + 1, None), type_dim: type_stock}] * (1 + increase / 100.0)
                    )
            else:
                raise ValueError(f"Unknown implementation method: '{implementation_rate}'. "
                                "Supported methods are 'immediate', 'linear', and 's-curve'.")
        else:
            raise ValueError(f"{type_stock} not found in DataArray.")

    nan_mask = result.isnull()
    if nan_mask.any():
        years_with_nans = result[time_dim].where(nan_mask.any(dim=[d for d in result.dims if d != time_dim]), drop=True)
        warnings.warn(
            f"NaNs present in years: {years_with_nans.values}",
            RuntimeWarning
        )

    return result


def _implementation_progress(years,
                             base_year: int,
                             target_year: int,
                             implementation_rate: str,
                             steepness: float = 0.5) -> np.ndarray:
    r"""Implementation progress (0 = baseline, 1 = full target) for each year.

    Same pathway definitions as apply_ce_measures_to_elc:
    - 'immediate': 0 up to and including base_year, 1 from base_year + 1 onward.
    - 'linear':    0 at base_year, 1 at target_year, held at 1 afterwards.
    - 's-curve':   logistic, normalised so progress(base_year) = 0 and
                   progress(target_year) = 1, held at 1 afterwards.
    """
    years = np.asarray(years, dtype=float)

    if implementation_rate == "immediate":
        return (years > base_year).astype(float)

    if implementation_rate == "linear":
        span = max(1, target_year - base_year)
        return np.clip((years - base_year) / span, 0.0, 1.0)

    if implementation_rate == "s-curve":
        mid_year = (base_year + target_year) / 2

        def logistic(y):
            return 1.0 / (1.0 + np.exp(-steepness * (y - mid_year)))

        s0, s1 = logistic(base_year), logistic(target_year)
        return np.clip((logistic(years) - s0) / (s1 - s0), 0.0, 1.0)

    raise ValueError(f"Unknown implementation method: '{implementation_rate}'. "
                     "Supported methods are 'immediate', 'linear', and 's-curve'.")


def apply_ce_absolute_targets(arr: xr.DataArray,
                              base_year: int,
                              target_year: int,
                              targets: dict,
                              implementation_rate: str,
                              steepness: float = 0.5,
                              material_dim: Optional[str] = "material",
                              quantify: Optional[Callable[[float], object]] = None,
                              fixed_selection: Optional[dict] = None,
                              ) -> xr.DataArray:
    r"""Move values towards absolute target values over time.

    For every selected slice the value of each cohort is a blend of the baseline
    trajectory and the target value::

        result(y) = (1 - progress(y)) * baseline(y) + progress(y) * target

    so the result equals the baseline up to base_year and equals the target exactly
    from target_year onward (held flat afterwards). Because it is a blend and not a
    percentage change, it also works when the baseline is 0.

    Two target layouts are supported:

    * ``material_dim`` given (default 'material'): ``targets = {material: {type: value}}``
      (e.g. material intensities in kg/MW).
    * ``material_dim=None``: ``targets = {type: value}`` (e.g. lifetimes in years).
      Use ``fixed_selection`` to pin any remaining dimension, e.g.
      ``{"DistributionParams": "mean"}`` for lifetime arrays.

    Parameters
    ----------
    arr : xr.DataArray
        Array with a time dimension ('time' or 'Cohort') and a type dimension
        ('Type' or 'SuperType'), plus a material dimension if ``material_dim`` is set.
    base_year, target_year : int
        Start of the transition and year in which the target is fully reached.
    targets : dict
        See above. Types must be full names as in the type coordinate; there is
        deliberately no parent-to-subtype expansion.
    implementation_rate : str
        One of {'immediate', 'linear', 's-curve'}.
    steepness : float, default 0.5
        Steepness of the logistic function for 's-curve'.
    material_dim : str or None, default 'material'
        Name of the material dimension, or None if the array has none.
    quantify : callable, optional
        Converts a plain float target into the same kind of object as the values in
        ``arr`` (e.g. ``lambda v: prism.Q_(v, "kg/MW")``). Leave None for plain arrays.
    fixed_selection : dict, optional
        {dim: coordinate value} selected in addition to type (and material), e.g.
        ``{"DistributionParams": "mean"}``.

    Returns
    -------
    xr.DataArray
        New DataArray; the input is not modified.

    Raises
    ------
    ValueError
        If dimensions are missing, years are inconsistent, the implementation rate is unknown, or 
        any material/type/selection in ``targets`` is not found.

    """
    if "Cohort" in arr.dims:
        time_dim = "Cohort"
    elif "time" in arr.dims:
        time_dim = "time"
    else:
        raise ValueError("Input DataArray must have either 'time' or 'Cohort' dimension.")

    if "Type" in arr.dims:
        type_dim = "Type"
    elif "SuperType" in arr.dims:
        type_dim = "SuperType"
    else:
        raise ValueError("Input DataArray must have either 'Type' or 'SuperType' dimension.")

    if material_dim is not None and material_dim not in arr.dims:
        raise ValueError(f"Input DataArray must have a '{material_dim}' dimension.")

    if target_year <= base_year:
        raise ValueError(f"target_year ({target_year}) must be later than base_year ({base_year}).")

    # `fixed_selection` pins dimensions that are NOT type or material, so that every target only 
    # touches one slice of the array. Example for lifetime arrays:
    #   fixed_selection = {"DistributionParams": "mean"}
    # means "only change the 'mean' entry of the lifetime distribution and leave the other 
    # distribution parameters (e.g. shape/scale) untouched".
    # For material intensities nothing needs pinning, so it stays an empty dict.
    fixed_selection = dict(fixed_selection or {})

    # Validation to cathc typos etc.
    problems = []
    # Check the pinned dimensions: the dimension must exist, and the value must be one
    # of its coordinates (e.g. "DistributionParams" must exist and contain "mean")
    for dim, value in fixed_selection.items():
        if dim not in arr.dims:
            problems.append(f"fixed_selection dimension '{dim}' not found in array")
        elif value not in arr[dim].values.tolist():
            problems.append(f"fixed_selection value '{value}' not found in '{dim}'")

    available_types = set(arr[type_dim].values.tolist())
    available_materials = set(arr[material_dim].values.tolist()) if material_dim is not None else set()

    # Flatten both target layouts into one list of (selection, target) pairs, so the
    # blending loop further down does not care which layout was used.
    # A "selection" is a dict {dimension: coordinate value} that picks out ONE slice
    # of the array, which still runs over time (and any other unpinned dims, e.g. region).
    entries = []
    if material_dim is None:
        # Flat layout: targets = {type: value}
        #   e.g. {"electrolysis_AEL": 20}
        #   -> selection {"Type": "electrolysis_AEL"}
        for type_name, target in targets.items():
            if isinstance(target, dict):
                problems.append(f"type '{type_name}': expected a number, got a dict "
                                f"(nested targets need material_dim to be set)")
            elif type_name not in available_types:
                problems.append(f"type '{type_name}' not found in '{type_dim}'")
            else:
                entries.append(({type_dim: type_name}, target))
    else:
        # Nested layout: targets = {material: {type: value}}
        #   e.g. {"silver": {"SPV_c-Si": 2.0}}
        #   -> selection {"material": "silver", "Type": "SPV_c-Si"}
        for material, per_type in targets.items():
            if material not in available_materials:
                problems.append(f"material '{material}' not found in '{material_dim}'")
                continue
            for type_name, target in per_type.items():
                if type_name not in available_types:
                    problems.append(f"type '{type_name}' (material '{material}') not found in '{type_dim}'")
                else:
                    entries.append(({material_dim: material, type_dim: type_name}, target))

    if problems:
        raise ValueError("Invalid absolute targets:\n  - " + "\n  - ".join(problems))

    years = arr[time_dim].values
    progress = xr.DataArray(
        _implementation_progress(years, base_year, target_year, implementation_rate, steepness),
        coords={time_dim: years},
        dims=[time_dim],
    )

    result = arr.copy()
    for selection, target in entries:
        # Combine the per-target selection (type, and material if used) with the pinned
        # dims. Final selection for the hydrogen lifetime case, for example:
        #   {"DistributionParams": "mean", "Type": "electrolysis_AEL"}
        # i.e. "the mean lifetime of AEL electrolysers, for all cohorts".
        selection = {**fixed_selection, **selection}

        # Baseline trajectory of just that slice (still has the time dimension)
        baseline = arr.loc[selection]
        target_value = quantify(target) if quantify is not None else target

        # Overwrite only that slice in the copy; everything outside the selection
        # (other types, other distribution parameters, ...) keeps its original values.
        result.loc[selection] = baseline * (1.0 - progress) + target_value * progress

    return result

def expand_change_dict_for_subtech(change: dict, 
                                   available_types: np.ndarray, 
                                   subtech_to_tech: dict | None = None, 
                                   data_sector: str|None = None
                                   ) -> dict:
    """Map parent-technology changes onto the subtechnologies present in a DataArray.

    Circular-economy measures (e.g. lifetime extensions) are specified at the
    parent-technology level (e.g. ``"WON"``), but the DataArray may contain only
    subtechnologies (e.g. ``"WON_GB-DFIG"``). This expands the ``change`` dict so a
    parent's value is copied onto each of its subtechs that actually appears in the
    DataArray. Per key:

    - key is already a coordinate in the DataArray -> keep it as-is
    - key is a known parent technology            -> copy its value to each of its
                                                     subtechs found in the DataArray
    - otherwise                                   -> keep it; the caller's membership
                                                     check skips it harmlessly

    Parameters
    ----------
    change : dict
        Mapping of (parent) technology -> percentage change, e.g. ``{"WON": 20}``.
    available_types : np.ndarray
        The coordinate labels present in the DataArray's type dimension
        (typically ``result[type_dim].values``).
    subtech_to_tech : dict, optional
        Mapping of subtech -> list of parent tech(s). If None, it is resolved from
        ``data_sector`` (falling back to ``EPG_SUBTECH_TO_TECH``).
    data_sector : str, optional
        Sector key used to look up the appropriate subtech mapping when
        ``subtech_to_tech`` is not supplied.

    Returns
    -------
    dict
        A new change dict keyed by the technology/subtechnology labels to modify.

    """
    # Registry of per-sector subtech->parent mappings. Extend as new sectors are added.
    sector_subtech = {
        "electricity generation": EPG_SUBTECH_TO_TECH,
        "vehicles": VEHICLES_SUBTYPES_TO_TYPES,
        # expand if relevant
    }

    # Resolve the mapping to use: explicit arg wins, else look up by sector, else default.
    if subtech_to_tech is None:
        if data_sector in sector_subtech:
            subtech_to_tech = sector_subtech[data_sector]
        else:
            subtech_to_tech = EPG_SUBTECH_TO_TECH

    # Invert subtech->parent into parent->[subtechs] so we can expand a parent's value.
    tech_to_subtech = {}
    for sub, parents in subtech_to_tech.items():
        for p in parents:
            tech_to_subtech.setdefault(p, []).append(sub)

    available = set(available_types)
    expanded = {}
    for key, value in change.items():
        if key in available:
            # Already a concrete coordinate; pass through unchanged.
            expanded[key] = value
        elif key in tech_to_subtech:
            # Key is not a coordinate, but a parent tech: copy its value onto each subtech present 
            # in the DataArray.
            for sub in tech_to_subtech[key]:
                if sub in available:
                    expanded[sub] = value
        else:
            # Unknown key: keep it.
            expanded[key] = value
    return expanded


def overwrite_future_rates(arr: xr.DataArray, target_year: int, supertypes: list, new_val: dict) -> xr.DataArray:
    """Overwrite values in an Xarray at a specific target year.

    For each material in each Sector.
    Currently works for collection, reuse, and recycling rates that are not region-specific.

    Parameters
    ----------
    arr : xr.DataArray
        A DataArray with dimensions including 'time', 'material', and 'Type'.
    target_year : int
        The year for which values should be overwritten.
    supertypes: list
        List of supertypes considered in a given sector Sector.
    new_val : dict
        Dictionary of form {material: new_value}.

    Returns
    -------
    xr.DataArray
        Updated DataArray with overwritten values for target_year.

    """
    result = arr.copy()
    for material, new_value in new_val.items():
        if material not in result.material.values:
            raise ValueError(f"'{material}' not found in DataArray.")
        result.loc[{"time": target_year,"Type": supertypes, "material": material}] = new_value
    return result


def reindex_material(sector, materials):
    """Reindex the 'material' coordinate of a sector's data to match a given list of materials.

    Parameters
    ----------
    sector : xr.DataArray or xr.Dataset (e.g., electricity sector)
        The sector data to be reindexed.
    materials : list
        The list of materials to reindex to.

    Returns
    -------
        The reindexed sector data.

    """
    if isinstance(sector, xr.DataArray):                                    # check if it's a DataArray
        if "material" in sector.coords:                                     # only reindex if material coord exists
            return sector.reindex(material=materials, fill_value=0)         # reindex and fill missing materials with 0
        return sector

    if isinstance(sector, xr.Dataset):                                      # check if it's a Dataset
        return sector.map(                                                  # apply reindexing to each DataArray in the Dataset
            lambda da: da.reindex(material=materials, fill_value=0)         # only if material coord exists
            if "material" in da.coords else da
        )

    return sector


def normalize_key(key):
    """Convert dict keys to JSON-safe, stable strings."""
    if isinstance(key, tuple):
        # ("EU", "Solar") -> "EU|Solar"
        return "|".join(str(k) for k in key)

    return str(key)


def normalize_dict(d):
    new = {}

    for k in sorted(d.keys(), key=lambda x: str(x)):
        v = d[k]
        nk = normalize_key(k)

        if isinstance(v, dict):
            v = normalize_dict(v)

        new[nk] = v

    return new
