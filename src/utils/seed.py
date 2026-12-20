"""
seed.py - make random results reproducible.

WHY THIS FILE EXISTS:
Deep learning uses random numbers (weight initialisation, data shuffling,
train/test splitting, sampling a subset of images). If we set the same seed
everywhere, we get the same result each time we run the code, which makes
experiments fair and bugs repeatable.

PyTorch is optional here: on a machine where torch is not installed yet
(for example while only doing Phase 1 data work) the seed still works for
Python's random module and NumPy.
"""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if installed) PyTorch random number generators.

    Parameters
    ----------
    seed : int
        The random seed to use everywhere. Default is 42.
    """
    # 1. Python's built-in random module (used by our sampling code).
    random.seed(seed)

    # 2. NumPy's random generator.
    np.random.seed(seed)

    # 3. Python's hash function for strings (keeps dict/set order predictable).
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 4. PyTorch: seed CPU and (if available) GPU random generators.
    #    Importing torch is wrapped in try/except so this file also works
    #    without PyTorch installed.
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # safe even when no GPU is present
    except ImportError:
        # PyTorch is not installed in this environment - that is fine for now.
        pass
