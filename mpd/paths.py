# Store all the paths for the project
import os
from pathlib import Path

# All paths are relative to the root of the repository
REPO_PATH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

DATA_GENERATION_CFGS_PATH = os.path.join(REPO_PATH, "data_generation_cfgs")

DATASET_BASE_DIR = os.path.join(REPO_PATH, "data_trajectories")

SCRIPTS_PATH = os.path.join(REPO_PATH, "scripts")


def resolve_model_directory(value):
    """Resolve shared model paths from the checkout or this machine's model root."""
    path = Path(os.path.expanduser(os.path.expandvars(str(value))))
    if path.parts[:1] == ("data_trained_models",):
        configured_root = os.getenv("MPD_MODEL_ROOT") or "data_trained_models"
        model_root = Path(os.path.expanduser(os.path.expandvars(configured_root)))
        path = Path(REPO_PATH) / model_root / path.relative_to("data_trained_models")
    return path.resolve()
