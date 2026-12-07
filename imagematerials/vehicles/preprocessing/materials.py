import xarray as xr
import pandas as pd

import prism

from imagematerials.util import flag_enabled
from imagematerials.util import dataset_to_array
from imagematerials.vehicles.constants import (
    maintenance_lifetime_per_mode,
    FIRST_YEAR,
    END_YEAR
)
from imagematerials.vehicles.modelling_functions import interpolate
from imagematerials.vehicles.preprocessing.util import xarray_conversion
from imagematerials.electricity.utils import interpolate_xr, apply_ce_measures_to_elc

def get_maintenance_materials(standard_data_path):
    maintenance_material_pd : pd.DataFrame = pd.read_csv(
        standard_data_path.joinpath("all_vehicle_maintenance_image.csv"),
        index_col=0
    )

    # Calculate maintenace material need in kg material per kg vehicle
    maintenance_material_pd['lithium'] = 0
    maintenance_material_pd['manganese'] = 0
    maintenance_material_pd['nickel'] = 0
    maintenance_material_pd['titanium'] = 0

    stacked_maintenance_material = maintenance_material_pd.set_index("Type").stack().rename_axis(
        index=["Type", "material"]
    ).reset_index(name="value")

    stacked_maintenance_material = stacked_maintenance_material.set_index(["Type", "material"])

    stacked_maintenance_material_xr = stacked_maintenance_material.to_xarray()
    maintenance_material = dataset_to_array(stacked_maintenance_material_xr, ["Type", "material"], [])

    modes = list(maintenance_material.coords['Type'].values)
    expected_lifetimes = xr.DataArray(
        data=[maintenance_lifetime_per_mode[mode] for mode in modes],
        dims=["Type"],
        coords={"Type": modes},
        name="vehicle_lifetime"
    )
    maintenance_material_fractions = (maintenance_material / expected_lifetimes)

    xr_default_maintenance = xr.DataArray(
        0.0,
        dims=("Type", "material"),
        coords={
            "Type": ["Vehicles"],
            "material": maintenance_material_fractions.coords["material"]
        }
    )
    return xr.concat((maintenance_material_fractions, xr_default_maintenance), dim="Type")


def get_material_fractions(data_path):
    # Material fractions in percentages
    material_fractions: pd.DataFrame = pd.read_csv(
        data_path.joinpath("material_fractions_simple.csv"),
        index_col=[0, 1])

    # Material fractions in percentages, by vehicle sub-type
    material_fractions_type: pd.DataFrame = pd.read_csv(
        data_path.joinpath("material_fractions_typical.csv"),
        index_col=[0, 1],
        header=[0, 1]
    )

    # For dynamic variables, apply interpolation and extend over the
    # whole timeframe
    # complete & interpolate the vehicle composition data (simple first)
    material_fractions_simple = material_fractions.rename_axis(
        "mode", axis=1
    ).rename_axis(
        ["year", "material"], axis=0
    ).stack().unstack(["mode", "material"])
    material_fractions_simple = interpolate(pd.DataFrame(material_fractions_simple))

    # complete & interpolate the vehicle composition data (by vehicle
    # sub-type second)
    material_fractions_typical = material_fractions_type.rename_axis(
        ["mode", "type"], axis=1
    ).rename_axis(
        ["year", "material"], axis=0
    ).stack().stack().unstack(["mode", "type", "material"])
    material_fractions_typical = interpolate(pd.DataFrame(material_fractions_typical))

    material_fractions_simple = xarray_conversion(
        material_fractions_simple,
        (["Cohort"], ["Type", "material"],)
    )
    material_fractions_typical = xarray_conversion(
        material_fractions_typical,
        (["Cohort"], ["Type", "SubType", "material"], {"Type": ["Type", "SubType"]})
    )
    return xr.concat(
        (material_fractions_simple, material_fractions_typical), dim="Type"
    )

def get_material_intensities(data_path, circular_economy_config: dict,
                            resource_efficiency_flags: dict = None):
    # Material intensities in kg/vehicle: road vehicles/air/rail/bicycle + ships (separate file)
    material_intensities: pd.DataFrame = pd.read_csv(
        data_path.joinpath("vehicles_material_intensities_long.csv")
    )
    material_intensities_ships: pd.DataFrame = pd.read_csv(
        data_path.joinpath("ships_material_intensities_long.csv")
    )

    # "cars" + "BEV" -> "cars - BEV"; no sub_technology -> just the technology
    sub = material_intensities["sub_technology"].fillna("")
    material_intensities["Type"] = material_intensities["technology"].where(
        sub == "", material_intensities["technology"] + " - " + sub
    )
    sub = material_intensities_ships["sub_technology"].fillna("")
    material_intensities_ships["Type"] = material_intensities_ships["technology"].where(
        sub == "", material_intensities_ships["technology"] + " - " + sub
    )

    material_intensities = material_intensities.rename(columns={"Time": "Cohort"}).set_index(
        ["Cohort", "Type", "material"]
    )
    material_intensities_ships = material_intensities_ships.rename(columns={"Time": "Cohort"}).set_index(
        ["Cohort", "Type", "material"]
    )

    material_intensities_xr: xr.DataArray = material_intensities["value"].to_xarray()
    material_intensities_xr = prism.Q_(material_intensities_xr, "kg/count")
    material_intensities_xr = interpolate_xr(material_intensities_xr, FIRST_YEAR, END_YEAR)

    material_intensities_ships_xr: xr.DataArray = material_intensities_ships["value"].to_xarray()
    material_intensities_ships_xr = prism.Q_(material_intensities_ships_xr, "kg/count")
    material_intensities_ships_xr = interpolate_xr(material_intensities_ships_xr, FIRST_YEAR, END_YEAR)

    # both are on the same yearly axis now, so merging along Type adds no NaN years
    material_intensities_xr = xr.concat(
        [material_intensities_xr, material_intensities_ships_xr], dim="Type"
    )

    # Apply lightweighting if the flag is enabled
    if flag_enabled(resource_efficiency_flags, "vehicles", "FlagLightweighting"):
        print("Implementing FlagLightweighting for Vehicles (lightweighting) - MI")
        config = circular_economy_config['vehicles']['FlagLightweighting']

        # Verify both are defined, otherwise raise error
        if not ('weight_change_pc' in config.get('road', {}) and
                'weight_change_pc' in config.get('non-road', {})):
            raise ValueError("Both 'road' and 'non-road' weight_change_pc must be defined "
                                "in vehicles.FlagLightweighting")

        target_year = config['target_year']
        base_year = config['base_year']
        non_road_weight_change_pc = config['non-road']['weight_change_pc']
        road_weight_change_pc = config['road']['weight_change_pc']
        implementation_rate = config['implementation_rate']

        combined_weight_change = {**non_road_weight_change_pc, **road_weight_change_pc}

        material_intensities_xr = apply_ce_measures_to_elc(
            material_intensities_xr,
            base_year           = base_year,
            target_year         = target_year,
            change              = combined_weight_change,
            implementation_rate = implementation_rate,
            data_sector = "vehicles"
        )

    return material_intensities_xr

def get_material_intensities_test(data_path, circular_economy_config: dict,
                            resource_efficiency_flags: dict = None):

    material_fractions: pd.DataFrame = pd.read_csv(
        data_path.joinpath("material_fractions_simple.csv"),
        index_col=[0, 1])

    # Material fractions in percentages, by vehicle sub-type
    material_fractions_type: pd.DataFrame = pd.read_csv(
        data_path.joinpath("material_fractions_typical.csv"),
        index_col=[0, 1],
        header=[0, 1]
    )

    vehicle_weights: pd.DataFrame = pd.read_csv(
        data_path.joinpath("vehicle_weights_all.csv"),
        index_col=["Cohort", "Type"],
    )
    vehicle_weights_xr: xr.DataArray = (
        vehicle_weights["value"]
        .to_xarray()          # dims: (Type, Cohort)
    )

    # For dynamic variables, apply interpolation and extend over the
    # whole timeframe
    # complete & interpolate the vehicle composition data (simple first)
    material_fractions_simple = material_fractions.rename_axis(
        "mode", axis=1
    ).rename_axis(
        ["year", "material"], axis=0
    ).stack().unstack(["mode", "material"])
    material_fractions_simple = interpolate(pd.DataFrame(material_fractions_simple))

    # complete & interpolate the vehicle composition data (by vehicle
    # sub-type second)
    material_fractions_typical = material_fractions_type.rename_axis(
        ["mode", "type"], axis=1
    ).rename_axis(
        ["year", "material"], axis=0
    ).stack().stack().unstack(["mode", "type", "material"])
    material_fractions_typical = interpolate(pd.DataFrame(material_fractions_typical))

    material_fractions_simple = xarray_conversion(
        material_fractions_simple,
        (["Cohort"], ["Type", "material"],)
    )
    material_fractions_typical = xarray_conversion(
        material_fractions_typical,
        (["Cohort"], ["Type", "SubType", "material"], {"Type": ["Type", "SubType"]})
    )

    fractions_combined = xr.concat(
        (material_fractions_simple, material_fractions_typical), dim="Type"
    )

    first_cohort = fractions_combined["Cohort"].values[0]
    last_cohort = fractions_combined["Cohort"].values[-1]
    vehicle_weights_xr = interpolate_xr(vehicle_weights_xr, first_cohort, last_cohort)

    material_intensities = fractions_combined * vehicle_weights_xr
    material_intensities = prism.Q_(material_intensities, "kg/count")

    # Apply lightweighting if the flag is enabled
    if flag_enabled(resource_efficiency_flags, "vehicles", "FlagLightweighting"):
        print("Implementing FlagLightweighting for Vehicles (lightweighting) - MI")
        config = circular_economy_config['vehicles']['FlagLightweighting']

        # Verify both are defined, otherwise raise error
        if not ('weight_change_pc' in config.get('road', {}) and
                'weight_change_pc' in config.get('non-road', {})):
            raise ValueError("Both 'road' and 'non-road' weight_change_pc must be defined "
                                "in vehicles.FlagLightweighting")

        target_year = config['target_year']
        base_year = config['base_year']
        non_road_weight_change_pc = config['non-road']['weight_change_pc']
        road_weight_change_pc = config['road']['weight_change_pc']
        implementation_rate = config['implementation_rate']

        combined_weight_change = {**non_road_weight_change_pc, **road_weight_change_pc}

        material_intensities = apply_ce_measures_to_elc(
            material_intensities,
            base_year           = base_year,
            target_year         = target_year,
            change              = combined_weight_change,
            implementation_rate = implementation_rate,
            data_sector = "vehicles"
        )

    return material_intensities
