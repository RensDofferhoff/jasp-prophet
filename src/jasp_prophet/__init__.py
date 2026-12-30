"""NEO JASP Python Prophet module (`jaspProphetNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .prophet_analysis import (
    AssignedCovariateItem,
    CovariatePlotItem,
    ProphetOptions,
    SeasonalityItem,
    prophet_analysis,
)

_UI_DIR = Path(str(files("jasp_prophet") / "jaspProphetNeo"))

MODULE = jasp.JaspModule(
    name="jaspProphetNeo",
    version="0.1.0",
    analyses={"Prophet": prophet_analysis},
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "AssignedCovariateItem",
    "CovariatePlotItem",
    "ProphetOptions",
    "SeasonalityItem",
    "prophet_analysis",
]
