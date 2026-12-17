from model.objects import Cylinder
from run_simulation import main


def test_cylinder_simulation_demo_succeeds():
    result = main(gui=False, object_type=Cylinder)

    assert result.object_name == "cylinder"
    assert result.success
