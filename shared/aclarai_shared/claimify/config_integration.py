"""
Configuration integration for Claimify pipeline.
This module extracts and applies configuration options for the Claimify pipeline
from the main aclarai configuration file.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from aclarai_claimify.config import claimify_options

from .data_models import ClaimifyConfig

logger = logging.getLogger(__name__)


def load_claimify_config_from_yaml(config_data: Dict[str, Any]) -> ClaimifyConfig:
    """
    Load ClaimifyConfig from YAML configuration data.
    Args:
        config_data: Dictionary containing parsed YAML configuration
    Returns:
        ClaimifyConfig instance with settings from YAML
    """
    options = claimify_options(config_data)
    if not options.get("default_model"):
        options["default_model"] = config_data.get("model", {}).get(
            "fallback_plugin", ClaimifyConfig.default_model
        )
    return ClaimifyConfig(**options)


def load_claimify_config_from_file(config_file: Optional[str] = None) -> ClaimifyConfig:
    """
    Load ClaimifyConfig from YAML configuration file.
    Args:
        config_file: Path to YAML config file (optional, will search for default)
    Returns:
        ClaimifyConfig instance
    """
    try:
        import yaml
    except ImportError:
        logger.warning(
            "[config_integration.load_claimify_config_from_file] PyYAML not available, using default Claimify configuration"
        )
        return ClaimifyConfig()
    if config_file is None:
        # Look for default config file
        current_path = Path.cwd()
        search_paths = []
        # Priority 1: settings directory
        for path in [current_path] + list(current_path.parents):
            search_paths.append(path / "settings" / "aclarai.config.yaml")
        # Priority 2: root level in current and parent directories
        for path in [current_path] + list(current_path.parents):
            search_paths.append(path / "aclarai.config.yaml")
        for config_path in search_paths:
            if config_path.exists():
                config_file = str(config_path)
                break
    if config_file and Path(config_file).exists():
        logger.info(
            f"[config_integration.load_claimify_config_from_file] Loading Claimify configuration from {config_file}"
        )
        try:
            with open(config_file, "r") as f:
                config_data = yaml.safe_load(f) or {}
            return load_claimify_config_from_yaml(config_data)
        except Exception as e:
            logger.error(
                f"[config_integration.load_claimify_config_from_file] Failed to load Claimify config from {config_file}: {e}"
            )
            return ClaimifyConfig()
    else:
        logger.info(
            "[config_integration.load_claimify_config_from_file] No configuration file found, using default Claimify configuration"
        )
        return ClaimifyConfig()


def get_model_config_for_stage(config_data: Dict[str, Any], stage: str) -> str:
    """
    Get the configured model for a specific Claimify stage.
    Args:
        config_data: Configuration dictionary
        stage: Stage name ("selection", "disambiguation", "decomposition")
    Returns:
        Model name for the stage
    """
    model_config = config_data.get("model", {})
    claimify_models = model_config.get("claimify", {})

    stage_model = claimify_models.get(stage)
    if isinstance(stage_model, str):
        return stage_model

    claimify_default = claimify_models.get("default")
    if isinstance(claimify_default, str):
        return claimify_default

    fallback_plugin = model_config.get("fallback_plugin")
    if isinstance(fallback_plugin, str):
        return fallback_plugin

    raise ValueError(f"No valid model configuration found for stage '{stage}'")
