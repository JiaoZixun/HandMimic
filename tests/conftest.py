from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import trimesh
from handmimic.robot import build_scene_xml


@pytest.fixture
def scene(tmp_path):
    mesh = tmp_path / "cube.obj"
    trimesh.creation.box((0.04, 0.04, 0.04)).export(mesh)
    return build_scene_xml(mesh, output=tmp_path / "scene.xml")
