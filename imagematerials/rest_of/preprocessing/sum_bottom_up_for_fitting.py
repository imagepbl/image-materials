def export_material_inflows(model, output_dir="data/raw/rest-of", include_maintenance=True):
    """Aggregate sector material inflows and export one CSV per material."""
    from pathlib import Path

    from imagematerials.constants import IMAGE_REGIONS

    cement_in_concrete_factor = 0.12
    sand_in_concrete = cement_in_concrete_factor * 0.17
    sand_in_glass_conversion = 0.7
    materials = ["steel", "aluminium", "copper", "cement", "sand_gravel_crushed_rock"]
    # Material categorization for output directory structure
    material_categories = {
        "steel": "metals",
        "aluminium": "metals",
        "copper": "metals",
        "cement": "nmm",
        "sand_gravel_crushed_rock": "nmm",
    }
    sector_names = [
        "buildings", "elc_gen", "elc_grid_lines", "elc_grid_add",
        "elc_stor_phs", "elc_stor_other", "vehicles", "infrastructure",
    ]
    class_order = [f"class_ {i}" for i in range(1, len(IMAGE_REGIONS) + 1)]
    region_classes = dict(zip(IMAGE_REGIONS, class_order))
    output_base = Path(output_dir)
    if hasattr(model, "infrastructure") and output_base.resolve() == (
        Path(__file__).resolve().parents[3] / "data/raw/rest-of"
    ):
        output_base = output_base / "with_infrastructure"
    output_base.mkdir(parents=True, exist_ok=True)

    def get_material_total(data, material_name):
        dims_to_sum = [
            dimension for dimension in ["Type", "Quintile", "Quintiles"]
            if dimension in data.dims
        ]
        return data.sum(dims_to_sum).pint.to("Mt").sel(material=material_name)

    def get_derived_sand_total(data):
        derived_total = None
        for source_material, conversion_factor in [
            ("concrete", sand_in_concrete),
            ("glass", sand_in_glass_conversion),
            ("aggregate", 1.0),
        ]:
            if source_material in data.material.values:
                converted_total = get_material_total(data, source_material) * conversion_factor
                derived_total = converted_total if derived_total is None else derived_total + converted_total
        return derived_total

    sources = []
    for sector_name in sector_names:
        sector = getattr(model, sector_name, None)
        if sector is not None:
            sources.append((sector_name, sector["inflow_materials"].to_array()))

    if include_maintenance:
        try:
            sources.append(("vehicle maintenance", model.vehicles.get("inflow_maintenance").to_array()))
        except (AttributeError, KeyError, ValueError):
            pass

    aggregated = {}
    for material in materials:
        source_material = "concrete" if material == "cement" else material
        totals = []
        for source_name, data in sources:
            if material == "sand_gravel_crushed_rock":
                total = get_derived_sand_total(data)
            elif source_material in data.material.values:
                total = get_material_total(data, source_material)
            else:
                continue
            if total is not None:
                totals.append(total)

        if not totals:
            continue

        total = sum(totals)
        if material == "cement":
            total = (total * cement_in_concrete_factor).assign_coords(material="cement")
        elif material == "sand_gravel_crushed_rock":
            total = total.assign_coords(material=material)
        aggregated[material] = total

        export_total = total.pint.to("t").rename({"Region": "class_"})
        export_total = export_total.assign_coords(
            class_=[region_classes.get(region, str(region)) for region in export_total.class_.values]
        )
        dataframe = export_total.pint.dequantify().to_dataframe(name=material).reset_index()
        pivot = dataframe.pivot(index="time", columns="class_", values=material)
        pivot = pivot.reindex(columns=[column for column in class_order if column in pivot.columns])
        pivot.index.name = "time"
        
        # Determine output subdirectory based on material category
        material_category = material_categories.get(material, "other")
        output_dir = output_base / material_category
        output_dir.mkdir(parents=True, exist_ok=True)
        
        pivot.to_csv(output_dir / f"image_materials_{material}.csv")

    return aggregated