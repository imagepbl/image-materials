import logging
import warnings
from pathlib import Path

import xarray as xr
import numpy as np
import pandas as pd

from imagematerials.vehicles.constants import (
    FOLDER
)
from imagematerials.concepts import create_vehicle_graph
from imagematerials.vehicles.preprocessing.materials import (
    get_maintenance_materials,
    get_material_fractions,
    get_material_intensities
)
from imagematerials.vehicles.preprocessing.stocks import get_vehicle_stocks
from imagematerials.vehicles.preprocessing.util import get_lifetimes
from imagematerials.vehicles.preprocessing.weights import get_weights

def vehicles_preprocessing(base_directory: str, climate_policy_config: dict,
                           circular_economy_config: dict, resource_efficiency_flags: dict = None,
                           image_scenario: str = FOLDER):
    """Preprocess vehicle sector data to run the material stock model.

    Notes
    -----
    - works now with both:
        1. material fractions plus weights
        2. material intensities (kg per vehicle)

    """
    # Preparing directory shorthands
    base_directory = Path(base_directory)
    general_data_directory = base_directory.joinpath("vehicles", "standard_data")
    scenario_data_directory = base_directory.joinpath("vehicles", image_scenario)
    climate_policy_data_directory = Path(climate_policy_config["config_file_path"])

    # Sanity check
    assert general_data_directory.is_dir(), general_data_directory
    assert scenario_data_directory.is_dir(), scenario_data_directory
    assert climate_policy_data_directory.is_dir(), climate_policy_data_directory

    # Create vehicle knowledge graph
    knowledge_graph_vehicle = create_vehicle_graph()
    resource_efficiency_flags = resource_efficiency_flags or {}

    # Collect results
    return {
        "knowledge_graph": knowledge_graph_vehicle,
        "lifetimes": get_lifetimes(scenario_data_directory, circular_economy_config,
                                   resource_efficiency_flags),
        # "maintenance_material_fractions": get_maintenance_materials(general_data_directory),
        # "material_fractions": get_material_fractions(scenario_data_directory),
        "material_intensities": get_material_intensities(general_data_directory, circular_economy_config,
                                   resource_efficiency_flags),
        "stocks": get_vehicle_stocks(scenario_data_directory, general_data_directory,
                                     climate_policy_data_directory, climate_policy_config,
                                     circular_economy_config, knowledge_graph_vehicle,
                                     resource_efficiency_flags),
        # "weights": get_weights(scenario_data_directory, general_data_directory,
        #                        circular_economy_config, resource_efficiency_flags),
        "set_unit_flexible": "count"
    }
