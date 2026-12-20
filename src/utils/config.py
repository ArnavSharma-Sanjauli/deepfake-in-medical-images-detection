"""
config.py - load settings and resolve project paths for MediScan-RAG.

WHY THIS FILE EXISTS:
Every script needs the same settings (seed, image size, dataset folders ...).
Instead of repeating paths in every file, they all call load_config() which
reads config.yaml once. This file also hides the differences between running
locally (Windows/Linux) and on Google Colab (data stored on Google Drive).

HOW TO USE (inside other scripts):

    from src.utils.config import load_config, get_path, get_data_root

    cfg = load_config()                       # dict with all settings
    metrics_dir = get_path(cfg, "paths.metrics")   # -> <project>/outputs/metrics
    raw_dir = get_data_root(cfg)              # -> data/raw or Drive folder
"""

from pathlib import Path
import os

import yaml

# The project root is the "mediscan-rag/" folder. Because this file lives in
# mediscan-rag/src/utils/config.py, going up three parents lands on mediscan-rag.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Name of the environment variable that can override the raw-data folder.
# Example (Colab):  os.environ["MEDISCAN_DATA_ROOT"] = "/content/drive/..."
DATA_ROOT_ENV_VAR = "MEDISCAN_DATA_ROOT"


def get_project_root() -> Path:
    """Return the absolute path of the project root (the mediscan-rag/ folder)."""
    return PROJECT_ROOT


def load_config(config_path=None) -> dict:
    """Read config.yaml and return it as a Python dictionary.

    Parameters
    ----------
    config_path : str or Path, optional
        Custom path to a YAML config file. Defaults to <project>/config.yaml.

    Returns
    -------
    dict
        The parsed settings plus two helper keys:
        "_project_root" (string path) and "_config_path" (string path).
    """
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    # yaml.safe_load converts the YAML text into normal Python dicts/lists.
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config file is empty or malformed: {path}")

    # Keep track of where the settings came from (useful for debugging/printing).
    cfg["_project_root"] = str(PROJECT_ROOT)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def resolve_path(cfg: dict, path_value) -> Path:
    """Turn a path value from the config into an absolute Path.

    Relative paths are joined with the project root; absolute paths are kept.
    Example: resolve_path(cfg, cfg["data"]["audit"]["report_path"])
    """
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_path(cfg: dict, dotted_key: str) -> Path:
    """Return an absolute path for a path stored in the config.

    Example: get_path(cfg, "paths.metrics") reads cfg["paths"]["metrics"].
    Relative paths are resolved against the project root; absolute paths
    (like "/content/drive/...") are returned unchanged.
    """
    value = cfg
    for part in dotted_key.split("."):
        # If a key is missing we raise a clear error instead of a cryptic one.
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"Missing key '{dotted_key}' in config.yaml")
        value = value[part]

    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def get_data_root(cfg: dict) -> Path:
    """Return the folder where raw datasets are stored.

    Priority order (first match wins):
      1. Environment variable MEDISCAN_DATA_ROOT (handy on Colab or in tests).
      2. The Google Drive folder, but only if paths.use_drive_data is true AND
         the Drive folder actually exists (so a wrong path never breaks a run).
      3. The normal local folder: <project>/data/raw.
    """
    env_value = os.environ.get(DATA_ROOT_ENV_VAR)
    if env_value:
        return Path(env_value)

    paths_cfg = cfg.get("paths", {})
    if paths_cfg.get("use_drive_data", False):
        drive_path = Path(paths_cfg["drive_raw_data"])
        if drive_path.exists():
            return drive_path
        # Do not crash on Colab if Drive is not mounted - just fall back.
        print(f"[config] Drive data folder not found ({drive_path}); using local data/raw.")

    return get_path(cfg, "paths.raw_data")


def get_dataset_dir(cfg: dict, dataset_key: str) -> Path:
    """Return the raw folder of one dataset, e.g. get_dataset_dir(cfg, "medforge").

    The folder name comes from cfg["data"][dataset_key]["local_dir"] and is
    placed inside the raw-data folder returned by get_data_root().
    """
    local_dir = cfg["data"][dataset_key]["local_dir"]
    return get_data_root(cfg) / local_dir
