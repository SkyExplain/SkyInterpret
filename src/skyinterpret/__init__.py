# src/skyinterpret/__init__.py

#1. version
__version__ = "0.1.0"

#2. specific functions/classes to the top level
"""
SkyInterpret public API.
"""

from .shap_maps import image_to_map

__all__ = [
    "image_to_map",
]
