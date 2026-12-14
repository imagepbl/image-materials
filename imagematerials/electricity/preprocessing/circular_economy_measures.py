import prism
import xarray as xr

from imagematerials.util import (
    apply_ce_absolute_targets,
    flag_enabled,
    apply_relative_change_per_type
)
from imagematerials.electricity.utils import expand_change_dict_for_grid_items


def apply_ce_measures_to_elc_generation(materials_array: xr.DataArray,
                                        lifetime_array: xr.DataArray,
                                        circular_economy_config: dict,
                                        resource_efficiency_flags: dict = None):
    """Implement circular economy measures for electricity generation.

    Parameters
    ----------
    materials_array:
        material intensities for electricity generation.
    lifetime_array:
        lifetimes for electricity generation.
    circular_economy_config:
        Configuration of the circular economy.

    Returns
    -------
    materials_array:
        Updated material intensities for electricity generation.
    lifetime_array:
        Updated lifetimes for electricity generation.

    """

    if flag_enabled(resource_efficiency_flags, "electricity", "FlagLightweightingRelativeChangeGeneration"):
        flag_config          = circular_economy_config['electricity']['FlagLightweightingRelativeChangeGeneration']
        target_year          = flag_config['target_year']
        base_year            = flag_config['base_year']
        implementation_rate  = flag_config['implementation_rate']
        weight_change_pc     = flag_config['weight_change_pc']

        materials_array = apply_relative_change_per_type(
            materials_array,
            base_year           = base_year,
            target_year         = target_year,
            change              = weight_change_pc,
            implementation_rate = implementation_rate
        )
        print("FlagLightweightingRelativeChangeGeneration applied to ", materials_array.name)

    # Fix material intensities of specific materials/types to absolute values (kg/MW).
    # Must run AFTER FlagLightweighting so the target values are not scaled afterwards.
    if flag_enabled(resource_efficiency_flags, "electricity", "FlagLightweightingAbsoluteTargetGeneration"):
        config = circular_economy_config['electricity']['FlagLightweightingAbsoluteTargetGeneration']

        for key in ('base_year', 'target_year', 'implementation_rate', 'target_mi_kg_per_MW'):
            if key not in config:
                raise ValueError(f"'{key}' must be defined in electricity.FlagLightweightingAbsoluteTargetGeneration")

        materials_array = apply_ce_absolute_targets(
            materials_array,
            base_year           = config['base_year'],
            target_year         = config['target_year'],
            targets             = config['target_mi_kg_per_MW'],  # {material: {type: kg/MW}}
            implementation_rate = config['implementation_rate'],
            quantify            = lambda v: prism.Q_(v, "kg/MW"),
        )
        print("FlagLightweightingAbsoluteTargetGeneration applied to ", materials_array.name, " (electricity (absolute CRM targets) - MI)")

    if flag_enabled(resource_efficiency_flags, "electricity", "FlagLifetimeExtensionGeneration"):
        flag_config          = circular_economy_config['electricity']['FlagLifetimeExtensionGeneration']
        target_year          = flag_config['target_year']
        base_year            = flag_config['base_year']
        implementation_rate  = flag_config['implementation_rate']
        lifetime_change_pc   = flag_config['lifetime_increase_percent']

        lifetime_array = apply_relative_change_per_type(
            lifetime_array,
            base_year           = base_year,
            target_year         = target_year,
            change              = lifetime_change_pc,
            implementation_rate = implementation_rate,
            data_type           = "lifetime"
        )
        print("FlagLifetimeExtensionGeneration applied to ", lifetime_array.name)

    return materials_array, lifetime_array



def apply_ce_measures_to_elc_grid(materials_additions_array: xr.DataArray,
                                lifetime_array: xr.DataArray,
                                circular_economy_config: dict,
                                resource_efficiency_flags: dict = None):
    """Implement circular economy measures for electricity generation.

    Parameters
    ----------
    materials_additions_array:
        material intensities for electricity grid additions (transformer, substations).
    lifetime_array:
        lifetimes for electricity grids.
    circular_economy_config:
        Configuration of the circular economy.

    Returns
    -------
    materials_additions_array:
        Updated material intensities for electricity grid additions.
    lifetime_array:
        Updated lifetimes for electricity grids.

    """
    if flag_enabled(resource_efficiency_flags, "electricity", "FlagLightweightingGrid"):
        flag_config          = circular_economy_config['electricity']['FlagLightweightingGrid']
        target_year          = flag_config['target_year']
        base_year            = flag_config['base_year']
        implementation_rate  = flag_config['implementation_rate']
        weight_change_pc     = flag_config['weight_change_pc']

        weight_change_pc = expand_change_dict_for_grid_items(weight_change_pc)

        materials_additions_array = apply_relative_change_per_type(
            materials_additions_array,
            base_year=base_year,
            target_year=target_year,
            change=weight_change_pc,
            implementation_rate=implementation_rate,
            data_sector = "electricity grid"
        )
        print("FlagLightweightingGrid applied to ", materials_additions_array.name)


    if flag_enabled(resource_efficiency_flags, "electricity", "FlagLifetimeExtensionGrid"):
        flag_config          = circular_economy_config['electricity']['FlagLifetimeExtensionGrid']
        target_year          = flag_config['target_year']
        base_year            = flag_config['base_year']
        implementation_rate  = flag_config['implementation_rate']
        lifetime_change_pc   = flag_config['lifetime_increase_percent']

        lifetime_change_pc = expand_change_dict_for_grid_items(lifetime_change_pc)

        lifetime_array = apply_relative_change_per_type(
            lifetime_array,
            base_year           = base_year,
            target_year         = target_year,
            change              = lifetime_change_pc,
            implementation_rate = implementation_rate,
            data_sector         = "electricity grid",
            data_type           = "lifetime"
        )
        print("FlagLifetimeExtensionGrid applied to ", lifetime_array.name)

    return materials_additions_array, lifetime_array