"""Subpackage of image-materials containing functions specific to the vehicles sector."""

__all__ = ["preprocessing", "preprocess"]

# NOTE on lazy loading (circular import fix)
# ------------------------------------------
# Problem: Python runs a package's __init__.py whenever ANY of its submodules is
# imported. This file used to import the whole preprocessing pipeline eagerly:
#     from imagematerials.vehicles.preprocessing.main import vehicles_preprocessing as preprocess
# So a harmless import such as `from imagematerials.vehicles.constants import ...`
# in imagematerials/util.py or imagematerials/electricity/utils.py silently pulled in
# preprocessing.main -> preprocessing.materials, which itself imports from util and
# electricity.utils. Those modules were still half-loaded at that point, which raised
# "ImportError: cannot import name ... from partially initialized module".
#
# Solution: do not import the pipeline when the package loads. The module-level
# __getattr__ below (PEP 562) is only called when someone asks for an attribute that
# does not exist yet, here `imagematerials.vehicles.preprocess`. The import happens at
# that moment, when util and electricity.utils are already fully loaded.
#
# Consequences:
# - `from imagematerials.vehicles import preprocess` still works, as before.
# - Importing the module path directly also works and does not use __getattr__:
#       from imagematerials.vehicles.preprocessing.main import vehicles_preprocessing
# - Keep this file free of eager imports from other imagematerials modules,
#   otherwise the cycle can come back.

def __getattr__(name):
    """Load ``preprocess`` (= ``vehicles_preprocessing``) on first access."""
    if name == "preprocess":
        from imagematerials.vehicles.preprocessing.main import vehicles_preprocessing
        return vehicles_preprocessing
    raise AttributeError(name)  # any other unknown attribute fails as usual
