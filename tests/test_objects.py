import pytest

from model.objects import Cylinder


@pytest.mark.parametrize(("scale", "expected"), [(1.0, 0.075), (2.0, 0.15)])
def test_cylinder_half_height_uses_urdf_height_and_scale(scale, expected):
    cylinder = Cylinder(scale=scale)

    assert cylinder.half_height == pytest.approx(expected)


def test_cylinder_default_position_places_it_on_the_ground():
    cylinder = Cylinder()

    assert cylinder.position[2] == pytest.approx(cylinder.half_height)
