from types import SimpleNamespace

import numpy as np
import pytest
from anndata import AnnData

from spateo.alignment.methods.backend import NumpyBackend, TorchBackend
from spateo.alignment.methods.morpho_class import Morpho_pairwise


@pytest.fixture(params=[NumpyBackend, TorchBackend])
def state(request):
    nx = request.param()
    source = nx.from_numpy(np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -2.0], [0.0, 2.0]]))
    pairs = nx.from_numpy(np.eye(len(source)))
    return SimpleNamespace(
        nx=nx,
        coordsA=source,
        coordsB=source + nx.from_numpy(np.array([2.0, -4.0])),
        VnA=source * 0,
        P=pairs,
        K_NA=pairs.sum(1),
        K_NB=pairs.sum(0),
        Sp=pairs.sum(),
        sigma2=1.0,
        nn_init=False,
        nn_init_weight=1.0,
        guidance=False,
        guidance_effect=False,
        guidance_weight=1.0,
        SVI_mode=False,
        update_R=True,
        R=nx.from_numpy(np.eye(2)),
        C=nx.from_numpy(np.eye(2)),
        t=source[:1] * 0,
    )


def test_translation_counts_nearest_neighbors_once(state):
    state.nn_init = True
    state.inlier_A = state.coordsA
    state.inlier_B = state.coordsB
    state.inlier_P = state.K_NA[:, None]

    Morpho_pairwise._update_rigid(state)

    np.testing.assert_allclose(state.t, [[2, -4]])
    np.testing.assert_allclose(state.RnA, state.coordsB, atol=1e-12)


@pytest.mark.parametrize("use_neighbors", [False, True])
def test_minibatch_uses_current_mass_for_both_rigid_fits(state, use_neighbors):
    state.SVI_mode = True
    state.batch_idx = np.arange(4)
    state.step_size = 0.5
    state.Sp = state.Sp * 0.75  # Running average of a previous mass of 2 and a current mass of 4.
    state.nn_init = use_neighbors
    if use_neighbors:
        # The neighbors favor zero translation with weight 3, while the data have weight 4.
        state.inlier_A = state.inlier_B = state.coordsA
        state.inlier_P = state.K_NA[:, None]

    Morpho_pairwise._update_rigid(state)
    Morpho_pairwise._get_optimal_R(state)

    expected = np.array([[1, -2]]) * (4 / 7 if use_neighbors else 1)
    np.testing.assert_allclose(state.t, expected)
    np.testing.assert_allclose(state.optimal_t, [2, -4])
    np.testing.assert_allclose(state.Sp, 3)


def test_empty_minibatch_cannot_use_weight_from_previous_batches(state):
    state.SVI_mode = True
    state.batch_idx = np.arange(4)
    state.step_size = 0.5
    state.P = state.P * 0
    state.K_NA = state.P.sum(1)
    state.K_NB = state.P.sum(0)

    with pytest.raises(ValueError, match="positive total weight"):
        Morpho_pairwise._update_rigid(state)
    with pytest.raises(ValueError, match="positive correspondence mass"):
        Morpho_pairwise._get_optimal_R(state)


def test_nearest_neighbors_have_no_deformation(state):
    state.VnA[0, 1] = 1
    state.coordsB = state.coordsA + state.VnA
    state.nn_init = True
    state.inlier_A = state.inlier_B = state.coordsA[1:2]
    state.inlier_P = state.K_NA[:1, None]

    Morpho_pairwise._update_rigid(state)

    np.testing.assert_allclose(state.R, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(state.t, 0, atol=1e-12)


def test_empty_inliers_only_matter_when_guidance_has_weight(state):
    state.nn_init = True
    state.inlier_A = state.inlier_B = state.coordsA[:0]
    state.inlier_P = state.K_NA[:0, None]
    with pytest.raises(ValueError, match="positive inlier weight"):
        Morpho_pairwise._update_rigid(state)

    state.nn_init_weight = 0.0
    Morpho_pairwise._update_rigid(state)
    np.testing.assert_allclose(state.t, [[2, -4]])


def test_landmark_centroids_keep_each_coordinate(state):
    rotation = state.nx.from_numpy(np.array([[0.0, -1.0], [1.0, 0.0]]))
    state.coordsB = state.coordsA @ rotation.T
    state.guidance = True
    state.guidance_effect = "rigid"
    state.X_AI = state.R_AI = state.coordsA[[0, 2]]
    state.X_BI = state.X_AI @ rotation.T
    state.V_AI = state.X_AI * 0

    Morpho_pairwise._update_rigid(state)

    np.testing.assert_allclose(state.R, rotation, atol=1e-12)
    np.testing.assert_allclose(state.t, 0, atol=1e-12)


def test_rigid_landmarks_are_transformed_from_source_each_time(state):
    state.guidance = True
    state.guidance_effect = "nonrigid"
    state.X_AI = state.R_AI = state.coordsA[:2]

    for _ in range(2):
        Morpho_pairwise._update_rigid(state)
        np.testing.assert_allclose(state.R_AI, state.coordsB[:2], atol=1e-12)


def test_nonrigid_guidance_does_not_accumulate_in_the_running_average(state):
    state.guidance = True
    state.guidance_effect = "nonrigid"
    state.SVI_mode = True
    state.batch_idx = np.arange(4)
    state.step_size = 0.5
    state.lambdaVF = 1.0
    state.U = state.U_I = state.GammaSparse = state.P
    state.RnA = state.R_AI = state.coordsB
    state.X_BI = state.R_AI + 3
    state.SigmaInv = 2 * state.P
    state.PXB_term = state.coordsA * 0

    # With identity kernels each solve is (2I + I) C = 3, with only 2I carried forward.
    for _ in range(2):
        Morpho_pairwise._update_nonrigid(state)
        np.testing.assert_allclose(state.Coff, 1)
        np.testing.assert_allclose(state.SigmaInv, 2 * state.P)


@pytest.fixture
def sample():
    adata = AnnData(X=np.eye(4) + 0.001)
    adata.obsm["spatial"] = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -2.0], [0.0, 2.0]])
    return adata


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_matching_landmarks_preserve_identical_slices(sample, weight):
    points = sample.obsm["spatial"]
    model = Morpho_pairwise(
        sample,
        sample.copy(),
        nn_init=False,
        normalize_c=False,
        SVI_mode=False,
        guidance_pair=[points.copy(), points.copy()],
        guidance_effect="both",
        guidance_weight=weight,
        max_iter=2,
        nonrigid_start_iter=0,
        dtype="float64",
        verbose=False,
    )

    model.run()

    np.testing.assert_allclose(model.XAHat, points, atol=1e-10)


def test_coarse_alignment_moves_source_landmarks_with_the_slice(sample, monkeypatch):
    points = sample.obsm["spatial"]
    shift = np.array([[0.5, -0.25]])
    model = Morpho_pairwise(
        sample,
        sample.copy(),
        normalize_c=False,
        guidance_pair=[points + shift, points.copy()],
        guidance_effect="both",
        dtype="float64",
        verbose=False,
    )

    def fixed_alignment(source, target, distances):
        return np.ones((len(source), 1)), np.eye(2), shift, 1.0, 1.0, 1.0

    monkeypatch.setattr("spateo.alignment.methods.morpho_class.inlier_from_NN", fixed_alignment)
    model._coarse_rigid_alignment()
    model._initialize_variational_variables()

    np.testing.assert_allclose(model.X_AI, points + shift)
    np.testing.assert_allclose(model.R_AI, points + shift)
