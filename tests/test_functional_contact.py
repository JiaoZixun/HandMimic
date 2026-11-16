import numpy as np

from handmimic.data.functional_contact import (
    SurfaceDistanceGrid, conditional_regions, finger_partition, gaussian,
    mano_partition, object_contact_field, palm_partition, soft_iou, taxonomy,
    surface_sides, surface_partition, surface_taxonomy, facing_weight,
)


def test_shared_finger_coordinates_are_rigid_and_scale_invariant():
    chain = np.array([[0, 0, 0], [0, .03, 0], [0, .09, 0]])
    points = np.array([[0, .008, 0], [.002, .045, 0], [0, .082, 0]])
    weights = finger_partition(points, chain)
    np.testing.assert_allclose(weights.sum(-1), 1)
    assert weights.argmax(-1).tolist() == [2, 1, 0]  # root, middle, tip
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(weights, finger_partition(points @ rotation * 1.7 + .4,
                                                       chain @ rotation * 1.7 + .4), atol=1e-6)


def test_palm_support_orientation_uses_corresponding_mcp_anchors():
    wrist = np.zeros(3)
    bases = np.array([[-.04, .08, 0], [0, .09, 0], [.04, .08, 0]])
    weights = palm_partition(.6*bases, wrist, bases)
    assert weights.argmax(-1).tolist() == [0, 1, 2]
    np.testing.assert_allclose(weights.sum(-1), 1)


def test_palm_center_is_symmetric_and_independent_of_intermediate_digit_count():
    wrist = np.zeros(3)
    bases = np.array([[-.04, .08, 0], [-.015, .08, 0], [.015, .08, 0], [.04, .08, 0]])
    points = np.array([[-.01, .04, 0], [.01, .04, 0], [0, .048, 0]])
    weights = palm_partition(points, wrist, bases)
    np.testing.assert_allclose(weights[0], weights[1, ::-1])
    assert weights[2].argmax() == 1
    np.testing.assert_allclose(weights, palm_partition(points, wrist, bases[[0, 1, 3]]))


def test_gaussian_and_multiregion_object_labels_keep_background_and_missing_ids():
    sigma = .008
    np.testing.assert_allclose(gaussian([0, sigma, sigma*4], sigma), [1, np.exp(-.5), 0])
    hand = np.array([[0, 0, 0], [.001, 0, 0]])
    partition = np.zeros((2, 18), np.float32)
    partition[0, 0], partition[1, 3] = 1, 1
    labels = object_contact_field(np.array([[0, 0, 0], [1, 0, 0]]), hand, partition, sigma)
    assert labels[0, :4].sum() > 1.9  # independent channels, not forced sum-to-one
    assert labels[1].sum() == 0
    assert labels[:, 12:15].sum() == 0  # absent little digit stays absent
    probabilities = conditional_regions(labels)
    np.testing.assert_allclose(probabilities[0].sum(), 1)
    assert probabilities[1].sum() == 0
    assert soft_iou(labels, labels) == 1


def test_mano_skinning_assigns_each_digit_to_the_correct_id_group():
    joints = np.zeros((21, 3))
    for f in range(5):
        joints[1+f*4:5+f*4] = [[f*.02, .02, 0], [f*.02, .04, 0],
                                              [f*.02, .06, 0], [f*.02, .08, 0]]
    vertices = joints[[4, 8, 12, 16, 20]]
    skin = np.zeros((5, 16))
    skin[np.arange(5), [15, 3, 6, 12, 9]] = 1
    partition = mano_partition(vertices, joints, skin)
    assert partition.argmax(-1).tolist() == [0, 3, 6, 9, 12]
    np.testing.assert_allclose(partition.sum(-1), 1)
    assert [r["id"] for r in taxonomy()] == list(range(1, 19))


def test_distance_grid_preserves_truncated_contact_support():
    # Dense planar patch, queried away from patch edges.
    x, y = np.meshgrid(np.arange(-.03, .031, .001), np.arange(-.03, .031, .001))
    surface = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    grid = SurfaceDistanceGrid(surface, .024)
    points = np.array([[0, 0, 0], [.0002, -.0003, .008], [0, 0, -.012], [0, 0, .2]])
    distance, nearest = grid.query(points)
    np.testing.assert_allclose(distance[:3], [0, .008, .012], atol=1e-6)
    np.testing.assert_allclose(nearest[:3, 2], 0, atol=1e-6)
    assert np.isnan(nearest[3]).all()
    assert np.isinf(distance[3])
    assert gaussian(distance, .008)[-1] == 0


def test_palmar_lateral_dorsal_surface_identity_survives_rigid_motion():
    points = np.array([[0, .04, .01], [0, .04, -.01], [.01, .04, 0]])
    normals = np.array([[0., 0, 1], [0, 0, -1], [1, 0, 0]])
    wrist = np.zeros(3)
    bases = np.array([[-.04, .08, 0], [.04, .08, 0]])
    partition = np.zeros((3, 18), np.float32)
    partition[:, 16] = 1
    sides = surface_sides(points, normals, wrist, bases, [None]*5, partition)
    np.testing.assert_array_equal(sides, [[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    rotation = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    moved = surface_sides(points @ rotation+.3, normals @ rotation, wrist @ rotation+.3,
                          bases @ rotation+.3, [None]*5, partition)
    np.testing.assert_allclose(sides, moved)
    full = surface_partition(partition, sides)
    assert full.shape == (3, 54)
    np.testing.assert_allclose(full.sum(-1), 1)
    assert full.reshape(3, 18, 3)[1, :, 0].sum() == 0
    assert len(surface_taxonomy()) == 54
    assert sum(r["grasp_eligible"] for r in surface_taxonomy()) == 18


def test_dorsal_contact_cannot_match_palmar_contact_through_thin_finger():
    # Both sides have exactly the same anatomical region and equal distance to
    # their own object point. The opposite pad is also within the 24 mm kernel.
    points = np.array([[0., 0, .005], [0, 0, -.005]])
    normals = np.array([[0., 0, 1], [0, 0, -1]])
    region = np.zeros((2, 18), np.float32)
    region[:, 0] = 1
    sides = np.array([[1, 0, 0], [0, 0, 1]])
    objects = np.array([[0., 0, .006], [0, 0, -.006]])
    labels = object_contact_field(objects, points, surface_partition(region, sides), .008,
                                  hand_normals=normals).reshape(2, 18, 3)
    assert labels[0, 0, 0] > .99
    assert labels[1, 0, 2] > .99  # record genuine dorsal evidence independently
    assert labels[1, :, 0].sum() == 0  # never turn it into a grasp target
    assert labels[0, :, 2].sum() == 0


def test_surface_facing_gate_rejects_away_facing_and_invalid_targets():
    points = np.zeros((4, 3))
    normals = np.tile([0., 0, 1], (4, 1))
    targets = np.array([[0, 0, .001], [0, 0, -.001], [0, 0, 0], [np.nan]*3])
    np.testing.assert_array_equal(facing_weight(points, normals, targets), [1, 0, 1, 0])


def test_curved_reference_finger_uses_local_pad_direction():
    wrist = np.zeros(3)
    bases = np.array([[-.04, .08, 0], [.04, .08, 0]])
    chain = np.array([[0., 0, 0], [0, .04, 0], [0, .08, .04]])
    pad = np.array([0., -1, 1])/np.sqrt(2)
    points = np.array([0., .06, .02]) + np.array([1, -1])[:, None]*.005*pad
    normals = np.array([pad, -pad])
    partition = np.zeros((2, 18), np.float32)
    partition[:, 3] = 1
    sides = surface_sides(points, normals, wrist, bases, [None, chain, None, None, None], partition)
    np.testing.assert_allclose(sides, [[1, 0, 0], [0, 0, 1]], atol=1e-6)
