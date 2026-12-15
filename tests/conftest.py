import numpy as np
import pytest

from deepsquat.config import load_config


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def blank_frame():
    return np.zeros((720, 960, 3), dtype=np.uint8)
