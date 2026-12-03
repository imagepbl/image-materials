==============
Infrastructure
==============

The infrastructure sector models the in-use stock of **transport infrastructure** and the
materials in it: roads (urban and rural, eight road types, paved and unpaved), parking,
road bridges and tunnels, rail, high-speed rail and urban rail. This sector is based on
`TRIPI <https://github.com/MvEngelenburg/TRIPI/tree/main>`_, where updates to the
transport infrastructure model are published.

It lives in :mod:`imagematerials.infrastructure`:

- ``physical.py``: from IMAGE drivers to the physical stock of every element
- ``dsm.py``: survival tables for construction cohorts
- ``model.py``: the prism models :class:`InfrastructureStocks` and
  :class:`InfrastructureEndOfLife`
- ``ce.py``: the end-of-life cascade and its rates
- ``preprocessing.py``: reads the data and the scenario configs
- ``infrastructure.py``: stand-alone run and report

Scope
-----

- **Roads**: area (km²) per region, urban or rural, road type (motorway, primary,
  secondary, tertiary, local, cycle, pedestrian, informal) and paved or unpaved.
  Unpaved motorways are not modelled.
- **Parking**: urban and rural, paved and unpaved (km²).
- **Road bridges and tunnels**: per road type, urban and rural (km).
- **Rail**: rail network, rail bridges and tunnels, high-speed rail (a share of the rail
  network) and urban rail (km).
- **Obsolete (hibernating) stock**: when the modelled demand for an element falls, the
  element is not demolished but transferred to an obsolete counterpart
  (``obsolete_<element>``) with a very long lifetime.
- Not included: signs, barriers, earthworks, stations and other auxiliary infrastructure.

Materials: aggregate, asphalt, concrete, stone, wood, steel, copper, zinc, plastics,
brick, aluminium, bronze.

Method
------

**Drivers.** Passenger-km and tonne-km from IMAGE are converted to road vehicle-km
(cars, buses, trucks) and rail vehicle-km. GDP is split over urban and rural residents
(with a floor of 75 % of the earlier peak per capita), and road vehicle-km over urban and
rural areas with the GDP-based regressions of TRIPI. Population density comes from the
urban and rural population and the urban share of land (functional urban areas, smoothed).

**Road area** per person follows regressions on population density, vehicle-km and GDP per
capita, calibrated per region to the 2024 road area. Area is not removed when demand
falls; the difference becomes obsolete stock. Road area is split over road types by HDI
and over paved and unpaved by GDP per capita (the paved share never falls back), and
smoothed over five years.

**Parking** follows a regression on road area per person, calibrated to 2024. **Bridges
and tunnels** are fixed 2024 ratios to road area, split over road types by regional
shares. **Rail** length follows rail vehicle-km with a growth-dependent elasticity, a
build backlog and a sticky decline; high-speed rail is a share of it (from vehicle-km,
back-cast for Japan, Western Europe, Korea and China); urban rail follows HDI and urban
density.

**Stock model.** Each element has a lifetime distribution: Weibull road and bridge classes,
and a folded normal for rail (standard deviation 0.2 × mean). Inflow and outflow follow
from the stock with the stock-driven model. When the stock falls faster than retirements,
every cohort loses the same share (negative-inflow correction). The history starts in
1911.

**Materials.** Material intensities per element, region and construction year:
- roads come from the paving material shares and the intensities per road class;
- parking uses the intensities of local roads;
- bridges, tunnels and rail use their own tables.

Of the road aggregate, 80 % is permanent base: it enters inflow and stock but never
leaves, and it stays when a road is upgraded or abandoned. Like the other stocks it has a
historic tail from 1911. Material flows are reported as a trailing five-year moving
average.

**End of life.** Per region and year, the end-of-life material of the in-service
infrastructure goes through these steps:
1. It is collected (99 %).
2. The collected material is reused, recycled into the same material, downcycled or
   leaves the system. These rates are applied in this order, each on what is left.
3. Concrete, brick, stone and asphalt rubble is downcycled into road-base aggregate.
4. Secondary material is used against the region's own demand first.
5. Surplus metal goes to a world pool; other surplus material is stockpiled.
6. Virgin material is the demand that remains.

Circular-economy scenarios
--------------------------

As for the other sectors, a scenario is a folder in ``data/raw/circular_economy_scenarios``:
``resource_efficiency_flags.toml`` switches measures on and ``circular_economy_data.toml``
holds their values. Infrastructure uses these flags and blocks:

.. list-table::
   :header-rows: 1

   * - Flag
     - Data block and effect
   * - (always)
     - ``[infrastructure.General]``: ``history_anchor_scenarios`` names the IMAGE folder(s),
       next to the run's IMAGE folder, whose history up to ``history_anchor_year`` (2024)
       every scenario keeps, so that all strategies start in 2025. The block also holds
       ``material_flow_smoothing`` (5), ``permanent_agg_share`` (0.8),
       ``eol_collection_rate`` (0.99), ``eol_first_year`` (1972) and the reuse and
       recycling ramp ``eol_base_year`` / ``eol_target_year`` (2025–2060).
   * - ``[infrastructure] FlagUrbanDensity``
     - ``[infrastructure.FlagUrbanDensity]`` ``urban_area_file``: denser cities from 2025,
       so less urban road, parking, bridge and tunnel area per person. Lower transport
       activity comes from the IMAGE run.
   * - ``[infrastructure] FlagLifetimeExtension``
     - ``[infrastructure.FlagLifetimeExtension]``: longer lifetimes between ``base_year`` and
       ``target_year`` (2025–2060):

       - rail lifetimes come from ``slow_rail_file``;
       - road and bridge Weibull classes shift down by ``slowing_class_shift``;
       - with ``slowing_existing``, also for infrastructure built before 2025.
   * - ``[end_of_life] FlagLifetimeExtension``
     - Reuse rises to ``[end_of_life.FlagLifetimeExtension.infrastructure.eol_reuse_rate_2060]``
       (the shared reuse flag of all sectors).
   * - ``[end_of_life] FlagRecycling``
     - The high-grade recycling share rises to
       ``[end_of_life.FlagRecycling.infrastructure.eol_recycling_rate_2060]``; the rest is
       downcycled (the shared recycling flag of all sectors).

Which folders switch infrastructure levers on:
- ``narrow_activity`` and ``narrow``: denser cities;
- ``slow``: longer lifetimes and reuse;
- ``close``: recycling;
- ``full_ce``: all of these.

``base``, ``narrow_product`` and ``no_base`` switch none on. TRIPI has no product-narrowing
lever for infrastructure.

The baseline end-of-life rates are in
``data/raw/infrastructure/standard_data/ce_rates.csv``. They are the IMAGE buildings rates
for steel, copper, aluminium, concrete and wood, and TRIPI values for the other materials.

Data
----

``data/raw/infrastructure/standard_data`` holds the infrastructure inputs:
- 2024 calibration data;
- HDI (Kedi et al. 2024);
- urban area (base and dense);
- road type and paving distributions;
- material intensities and paving shares;
- historic rail length;
- lifetimes;
- the end-of-life rates.

From IMAGE the sector reads ``trp_trvl_pkm.out``, ``trp_frgt_Tkm.out``, ``gdp_pc.scn``,
``URBPOPTOT.out`` and ``RURPOPTOT.out``, from the IMAGE scenario folder of the run, like
the other sectors.
- The repository contains ``data/raw/image/SSP2_baseline``.
- The circular-economy IMAGE runs are not public. As in ``combined_scenarios.ipynb``, they
  are read from a ``data/IMAGE_CircoMod`` folder next to the repository; place or link
  your copy there.

Running
-------

.. code-block:: python

    ce_dir = base_dir / "circular_economy_scenarios" / "full_ce"
    sector = get_preprocessing_data("infrastructure", base_dir, climate_policy_scenario_dir,
                                    circular_economy_data_file=ce_dir,
                                    resource_efficiency_flags_file=ce_dir)
    model = (ModelFactory([sector], prism.Timeline(1971, 2100, 1))
             .add(InfrastructureStocks, "infrastructure")
             .add(InfrastructureEndOfLife, "infrastructure")
             .finish())
    model.simulate(prism.Timeline(1971, 2100, 1))

Other ways to run it:
- ``examples/infrastructure.ipynb`` runs one scenario;
- ``examples/run_infrastructure_circularity.py`` runs the full set of strategies;
- ``examples/combined_scenarios.ipynb`` runs it together with the other sectors;
- ``python -m imagematerials.infrastructure.infrastructure`` runs and exports one scenario.

Output
------

``model.infrastructure`` (the sector's data):

.. list-table::
   :header-rows: 1

   * - Variable
     - Dimensions
     - Content
   * - ``stock``, ``inflow``, ``outflow``, ``to_obsolete``
     - time, Region, Type
     - Products, km² (roads, parking) or km. ``outflow`` excludes the transfer to the
       obsolete stock, which is ``to_obsolete``.
   * - ``inflow_materials``, ``outflow_by_cohort_materials``
     - TimeVariable [Region, Type, material]
     - Material flows (kg). The inflow of obsolete types is 0: a transfer, not demand.
   * - ``inflow_materials_all``, ``outflow_materials_all``, ``stock_by_cohort_materials``,
       ``to_obsolete_materials``
     - time, Region, Type, material
     - The same over the full period (kg).
   * - ``ce_flows``
     - flow, time, Region, material
     - The end-of-life cascade (kg): demand, eol_supply, collected, reuse, recycled_local,
       downcycled_in, imported, virgin, stockpile_addition and stockpile_cumulative.
   * - ``sum_inflow``, ``sum_outflow``, ``reusable_materials``, ``recyclable_materials``,
       ``losses_materials``, ``virgin_materials``
     - TimeVariable [Region, material]
     - The same results under the names of the shared end-of-life model.

Combined scenarios
------------------

The combined scenario notebook uses the rest-of fit in
``data/raw/rest-of/gompertz_values/with_infrastructure``. Runs without infrastructure
use the original fit. To rebuild the combined fit from the repository root, run
``python -m examples.fit_rest_with_infrastructure``.

The fit adds baseline infrastructure inflows to the existing bottom-up CSVs in a
temporary directory before subtracting them from historical consumption. Steel,
aluminium and copper enter directly. Concrete contributes 12% cement and 2.04%
sand by mass. Road aggregate enters the sand, gravel and crushed rock category
one for one. Clay and limestone retain their existing treatment. The efficiency
scenario retains the original relative change in the Gompertz saturation parameter
where available. All scenarios use the same historical fit so reductions in
infrastructure demand remain visible in the combined results.

The fitting routines exclude negative historical residuals. With the bundled
baseline, adding infrastructure excludes 120 more observations for sand, gravel
and crushed rock, 19 for steel, 16 for cement and 4 for copper. These gaps
indicate where modelled demand exceeds the historical consumption estimate.

The plots sum material quantities in megatonnes after aggregating each sector's
types and income groups. Only inflows include rest-of demand. Physical lengths
and areas remain separate. TIMER deducts the reuse actually used by infrastructure.

Infrastructure has its own end-of-life calculation. The combined report adds its
outputs once, after applying the sector-specific recovery rates. Cross-sector use
of surplus materials is a future modelling option and is currently disabled.
The flow ``available_other_sectors`` reports potential supply. It does not reduce
virgin demand in any other sector.

References
----------

- van Engelenburg, M., Deetman, S., Fishman, T., Behrens, P., & van der Voet, E. (2024).
  TRIPI: A global dataset and codebase of the total resources in physical infrastructure
  encompassing road, rail, and parking. *Data in Brief*, 54, 110387.
- Girod, B., van Vuuren, D. P., & de Vries, B. (2013). Influence of travel behavior on global
  CO₂ emissions. *Transportation Research Part A*, 50, 183–197.
