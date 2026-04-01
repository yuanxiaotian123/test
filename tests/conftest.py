import os
import random

import numpy as np
import pytest
import torch


def _get_default_seed() -> int:
    return int(os.environ.get("TEST_SEED", "1337"))


@pytest.fixture(scope="session")
def device():
    # For single-card tests: prefer CUDA if available; otherwise CPU.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="function")
def seeded():
    # Fix randomness to reduce flaky failures.
    seed = _get_default_seed()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed

