## Introduction
**IMAGE-Materials** is a standalone stock and material model that converts service demand data (e.g., kilometers traveled, goods transported, or square meters of built space) into product stock, such as vehicles, buildings, and roads. The model includes a detailed age structure of the product stock based on lifetime distributions and historical assumptions. It is designed for researchers analyzing material use patterns.

## Installation
### Environment
**Note:** At this point in time, while our code is public, we still depend on packages from the IMAGE framework that are not public yet.

> [!TIP]
> **For IMAGE users:**  
> Please refer to the guide on the [default setup of Python and your development environment within IMAGE](https://github.com/imagepbl/template-repository/blob/main/docs/PYTHON_HOWTO.md).
> In general, **Conda environments are recommended**. You can use the [standard IMAGE Conda environments](https://github.com/imagepbl/conda-envs) as a starting point.
> Please note that **IMAGE-Materials is not pre-installed** in these environments. After setting up the standard environment, follow the additional installation steps below to add IMAGE-Materials.

### Prerequisites
General dependencies are listed in the `pyproject.toml` file and will be installed automatically when you install the `image-materials` package.

### Additional Requirements
#### If you are using the standard IMAGE conda environment
If you are working in a **cloned standard IMAGE conda environment**, no additional steps are required. All necessary dependencies, including `pym` and `prism`, are already available.

#### If you are NOT using the standard IMAGE conda environment
If you are **not building on the standard IMAGE conda environment**, you must manually install two IMAGE Framework packages that are not published:

- `pym`
- `prism`

> **Note:** Installation requires access to the IMAGEPBL GitHub repository.

Install them using:

```bash
pip install git+https://github.com/imagepbl/pym
pip install git+https://github.com/imagepbl/prism
```

#### Additional packages for Developers
If you are developing or contributing to image-materials, also install all packages used in image-materials in editable mode:

```bash
pip install -e ".[all]"
```

#### Installing image-materials (for Developers)
Install the package locally in the parent directory of image-materials with:

```bash
pip install -e image-materials
```
Using `-e` ensures automatic updates when modifying the package.

#### Installing image-materials (for Users)
Install the package locally in the parent directory of image-materials with:

```bash
pip install image-materials
```

This will also install all core dependencies defined for image-materials. 

## Usage

The [examples](examples) include single-sector runs and a [combined scenario notebook](examples/combined_scenarios.ipynb). To run transport infrastructure with the bundled baseline from the repository root, use

```bash
python -m imagematerials.infrastructure.infrastructure --image data/raw/image/SSP2_baseline --ce base --out data/output/infrastructure
```

### Key Features

- **Stock Model**: Defined in `model.py` to track stock dynamics.
- **Material Calculations**: Estimates material demand based on product lifetimes and historical trends.

## Model Structure & Components

### Key Modules & Classes

- `GenericStocks`: Calculates stock dynamics using a **SurvivalMatrix**.
- `GenericMaterials`: Computes material demand based on cohort-specific stock levels.
- `SurvivalMatrix`: Generates a survival matrix using lifetime distributions.
- `ScipySurvival`: Uses SciPy statistical distributions to compute the survival matrix.

### Class Diagram

```mermaid
classDiagram
    class GenericStocks {
        +compute_initial_values(time)
        +compute_values(time)
        +simulate (inherited from prism.model)
    }
    
    class GenericMaterials {
        +compute_materials()
    }
    
    class SurvivalMatrix {
        +compute_survival(cohort)
    }
    
    class ScipySurvival {
        +new_matrix()
        +compute_survival(cohort)
    }

    GenericMainModel --> GenericStocks : "Creates instance"
    GenericMainModel --> GenericMaterials : "Creates instance if compute_materials"
    GenericStocks --> SurvivalMatrix : "Uses"
    SurvivalMatrix --> ScipySurvival : "Depends on"
    GenericMaterials --> GenericStocks : "Depends on stock data"
```


### Interaction with Other Models

The standalone version does not require **IMAGE**, but it can use **IMAGE outputs** (e.g., person-kilometers, floorspace demand) as inputs. In the long run, `imagematerials` is intended to be integrated as a submodule within **IMAGE**.

## Customization & Extensions

### Resource Efficiency and Circular Economy flags

Resource efficiency and circular economy (CE) measures (e.g. floorspace reduction, lifetime extension, lightweighting, recycling) are controlled by a flag-based system under `data/raw/circular_economy_scenarios/`. Each scenario is a folder containing two files that must be used together:

- `resource_efficiency_flags.toml` — booleans that switch each measure on or off, grouped by sector (`[buildings]`, `[vehicles]`, `[electricity]`, `[infrastructure]`, `[end_of_life]`, `[rest_of]`).
- `circular_economy_data.toml` — the parameters for every measure (target years, regional percentage changes, material intensity changes, etc.), keyed as `[sector.FlagName]` so a flag's data is always self-contained.

Use the same scenario folder for both files. The `base` preset includes building floorspace calibration. Passing `None` for both files leaves optional measures off.

The `narrow_product` and `narrow_activity` presets change material intensity and activity respectively. The `narrow` preset combines them. The `slow` preset extends lifetimes and increases reuse, while `close` increases recycling. The `full_ce` preset combines these strategies.

The [transport infrastructure sector](docs/source/sectors/infrastructure.rst) is based on [TRIPI](https://github.com/MvEngelenburg/TRIPI/tree/main). The [combined scenario notebook](examples/combined_scenarios.ipynb) uses a separate rest-of fit that accounts for infrastructure.

Note that `FlagFloorSpaceReductionResidential`/`Commercial` can only be enabled together with `FlagFloorSpaceCalibrationResidential`/`Commercial` — reduction is applied on top of the calibrated floorspace trajectory, so its calibration flag must also be `true`. This is enforced automatically when flags are loaded.

See the [Resource Efficiency and Circular Economy](docs/source/resource_efficiency_and_circular_economy.rst) documentation page for the full details, including how to add a new measure.

## Testing & Validation

### Running Tests
- Unit tests are located in the `tests/` directory and organized into multiple `test_*.py` files.
- Tests are **automatically executed** when a pull request is initialized.

### Example Runs
Example test cases are included in the `examples` folder.

### Sensitivity Analysis
A sensitivity analysis can be carried out using actions defined in `sensitivity_analysis/changedata.py`. Also a Monte Carlo analysis can be run using the code in `sensitivity_analysis/monte_carlo.py`, this is currently implemented for electricity and road vehicles. For how to use, see the examples in `examples/vary_model_input.ipynb` and `examples/sensitivity_analysis.ipynb`.

## Development & Collaboration
### Contributing

Please refer to our [Collaboration Guidelines](CONTRIBUTING.md) 

### Coding Standards

Coding standards should comply with the **IMAGE-prism coding standards**. These can be found in the [README](https://github.com/imagepbl/prism) of prism 

#### Formatting 

Code quality can be checked by running pylint: 

```bash
pylint imagematerials
```
in the root of your working copy.

## Licence
Please refer to our [licence statement](LICENCE.md)

## Contact & Support

### Questions & Issues
Submit questions via **GitHub Issues**.
