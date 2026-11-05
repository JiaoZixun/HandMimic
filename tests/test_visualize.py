"""Regression for a frozen MANO mesh when another panel's GL context is current."""

import numpy as np
import mujoco
from handmimic.visualize import upload_mano_mesh


def test_mesh_upload_uses_own_renderer_context():
    vertices = np.array(
        [[x, y, z] for x in (-0.04, 0.04) for y in (-0.04, 0.04) for z in (-0.04, 0.04)]
    )
    model = mujoco.MjModel.from_xml_string(f'''
        <mujoco><visual><global offwidth="128" offheight="128"/></visual>
        <asset><mesh name="mano" vertex="{" ".join(map(str, vertices.reshape(-1)))}"/></asset>
        <worldbody><geom name="mano" type="mesh" mesh="mano" rgba="1 .5 .3 1"/></worldbody>
        </mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = 0
    camera.distance, camera.azimuth, camera.elevation = 0.8, 90, -20
    first = mujoco.Renderer(model, 128, 128)
    second = mujoco.Renderer(model, 128, 128)
    try:
        first.enable_segmentation_rendering()
        first.update_scene(data, camera)
        before = first.render().copy()
        second.update_scene(data, camera)
        second.render()  # Deliberately leave the other panel's context current.
        upload_mano_mesh(
            first, data, vertices + [0.15, 0, 0], model.mesh("mano").id, model.geom("mano").id
        )
        first.update_scene(data, camera)
        after = first.render().copy()
        first_center = np.argwhere(before[..., 0] == model.geom("mano").id).mean(0)
        next_center = np.argwhere(after[..., 0] == model.geom("mano").id).mean(0)
        assert np.isfinite(first_center).all() and np.isfinite(next_center).all()
        assert np.linalg.norm(next_center - first_center) > 10
    finally:
        first.close()
        second.close()
