import os
import json
import time
import subprocess
import numpy as np


def get_git_commit() -> str:
    """Safely obtain git commit hash if in git repo, otherwise return placeholder."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
        return commit
    except Exception:
        return "uncommitted"


def get_environment_versions() -> dict:
    """Capture library versions for reproducibility."""
    versions = {}
    try:
        import numpy
        versions["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import scipy
        versions["scipy"] = scipy.__version__
    except Exception:
        pass
    try:
        import torch
        versions["torch"] = torch.__version__
    except Exception:
        pass
    try:
        import sklearn
        versions["sklearn"] = sklearn.__version__
    except Exception:
        pass
    return versions


def save_run_json(
    optimizer_name: str,
    part: str,
    hparams: dict,
    problem_name: str,
    seed: int,
    n_steps: int,
    history: dict,
    extra_meta: dict = None,
    results_dir: str = "results"
) -> str:
    """
    Save raw experiment run to a standardized JSON file conforming to Section 11.5.
    
    Structure:
    {
      "optimizer": "adam",
      "part": "N",
      "hparams": {"lr": 0.001, "beta1": 0.9, ...},
      "problem": "logistic_rcv1",
      "seed": 0,
      "n_steps": 500,
      "history": {"step": [...], "loss": [...], "grad_norm": [...]},
      "commit": "...",
      "versions": {...}
    }
    """
    os.makedirs(results_dir, exist_ok=True)
    timestamp = int(time.time() * 1000)

    # Convert any numpy types inside history and hparams to native python types
    clean_history = {}
    for k, v in history.items():
        if isinstance(v, (np.ndarray, list)):
            clean_history[k] = [float(x) if isinstance(x, (np.floating, float)) else int(x) if isinstance(x, (np.integer, int)) else x for x in v]
        else:
            clean_history[k] = v

    clean_hparams = {}
    for k, v in hparams.items():
        if isinstance(v, (np.floating, float)):
            clean_hparams[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            clean_hparams[k] = int(v)
        else:
            clean_hparams[k] = v

    payload = {
        "optimizer": optimizer_name.lower(),
        "part": part,
        "hparams": clean_hparams,
        "problem": problem_name,
        "seed": seed,
        "n_steps": n_steps,
        "history": clean_history,
        "commit": get_git_commit(),
        "versions": get_environment_versions(),
        "timestamp": timestamp
    }
    if extra_meta:
        payload["meta"] = extra_meta

    filename = f"{problem_name}_{optimizer_name.lower()}_seed{seed}_{timestamp}.json"
    filepath = os.path.join(results_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return filepath

