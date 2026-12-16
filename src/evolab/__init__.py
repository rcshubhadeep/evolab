"""EvoLab artificial life simulator."""

from .apex import ApexBrain, ApexConfig, ApexRewardConfig
from .brains import (
    AdaptiveConfig,
    CustomBrain,
    CustomConfig,
    HybridBrain,
    HybridConfig,
    InstinctConfig,
    MLPBrain,
    PredictiveConfig,
    decode_array,
    encode_array,
    load_plugin,
    register_brain,
    unregister_brain,
)
from .presets import (
    MODES,
    Preset,
    PresetCatalog,
    get_preset,
    list_presets,
    load_catalog,
    preset_settings,
)
from .world import Settings, World

__all__ = [
    "MODES",
    "AdaptiveConfig",
    "ApexBrain",
    "ApexConfig",
    "ApexRewardConfig",
    "CustomBrain",
    "CustomConfig",
    "HybridBrain",
    "HybridConfig",
    "InstinctConfig",
    "MLPBrain",
    "PredictiveConfig",
    "Preset",
    "PresetCatalog",
    "Settings",
    "World",
    "decode_array",
    "encode_array",
    "get_preset",
    "list_presets",
    "load_catalog",
    "load_plugin",
    "preset_settings",
    "register_brain",
    "unregister_brain",
]
