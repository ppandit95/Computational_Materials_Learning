import pytest

from python.elastic_memory import estimate_elasticity_memory


def test_single_grid_point():

    memory = estimate_elasticity_memory((1, 1))

    assert memory["stiffness"] == 648

    assert memory["total"] == 1232


def test_memory_scaling_2d():

    small = estimate_elasticity_memory((16, 16))

    large = estimate_elasticity_memory((32, 32))

    assert large["total"] == (4 * small["total"])


def test_memory_scaling_3d():

    small = estimate_elasticity_memory((16, 16, 16))

    large = estimate_elasticity_memory((32, 32, 32))

    assert large["total"] == (8 * small["total"])


@pytest.mark.parametrize("shape", [(0, 16), (-1, 16), (16,)])
def test_invalid_grid(shape):

    with pytest.raises(ValueError):

        estimate_elasticity_memory(shape)
