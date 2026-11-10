from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from ellipse_recog.synthetic.benchmark import (
    BenchmarkConfig, calibrate_threshold, make_queries, nested_map,
    operating_metrics, precision_recall, run_benchmark,
)
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import HashingError, compute_astrometry_quad_hash
from ellipse_recog.synthetic.qpi import (
    GaussianFeatureKernel, PoseVotes, QuadIndex, VotingConfig,
    canonical_quad_batch, quad_query_variants, query_votes,
    hash_ball_feasible, sample_query_quads,
    local_quad_pool,
)
from ellipse_recog.synthetic.verification import GeometryVerifier, VerificationConfig


def test_vectorized_quad_matches_existing_hash_and_correspondence() -> None:
    points = np.random.default_rng(8).normal(size=(250, 4, 2))
    hashes, orders, valid = canonical_quad_batch(points)
    for i, quad in enumerate(points):
        try:
            reference = compute_astrometry_quad_hash(quad)
        except HashingError:
            assert not valid[i]
        else:
            assert valid[i]
            np.testing.assert_allclose(hashes[i], reference.normalized_hash, atol=5e-8)
            np.testing.assert_array_equal(orders[i], reference.ordered_indices)


def test_quad_permutations_preserve_color_correspondences_under_se2() -> None:
    points = np.array([[0., 0.], [3., 0.], [0.6, .4], [2.1, -.5]])
    reference = compute_astrometry_quad_hash(points)
    theta = 1.7
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    for permutation in permutations(range(4)):
        p = np.array(permutation)
        result = compute_astrometry_quad_hash(points[p] @ rotation.T + [5, 2])
        np.testing.assert_allclose(result.normalized_hash, reference.normalized_hash, atol=1e-7)
        np.testing.assert_array_equal(p[result.ordered_indices], reference.ordered_indices)


def test_variants_recover_noisy_canonical_boundary_flip() -> None:
    # A symmetric square has tied diagonals and no unique geometric labeling.
    points = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
    reference = compute_astrometry_quad_hash(points)
    noisy = points + np.random.default_rng(7).normal(0, 0.005, points.shape)
    hashes, orders = quad_query_variants(noisy, 0.01)
    same_correspondence = np.all(orders == reference.ordered_indices, axis=1)
    assert same_correspondence.any()
    assert np.linalg.norm(hashes[same_correspondence][0] - reference.raw_hash) < 0.02


def test_feature_kernel_supports_arbitrary_dimensions_and_uint8() -> None:
    kernel = GaussianFeatureKernel(0.2)
    q = np.ones((4, 17))
    weights = kernel(q, np.array([q, q + 0.2, q + 1]))
    np.testing.assert_allclose(weights[:2], [1, np.exp(-0.5)])
    assert weights[2] < weights[1]
    assert GaussianFeatureKernel(10)(np.zeros((4, 3), np.uint8), np.full((1, 4, 3), 255, np.uint8))[0] < 1e-10


def test_votes_wrap_angles_cross_cells_and_deduplicate_samples() -> None:
    votes = PoseVotes(VotingConfig())
    votes.add(np.array([.299, 0., np.pi - .01]), 0, .7, .01)
    votes.add(np.array([.301, 0., -np.pi + .01]), 0, .8, .02)
    votes.add(np.array([.3, 0., -np.pi]), 1, .9, .01)
    assert len(votes.clusters) == 1
    assert votes.best("plain_qpi")["score"] == 2
    assert votes.best("color_qpi")["score"] == pytest.approx(1.7)
    assert votes.best("color_qpi")["support"] == 2
    assert abs(votes.best("color_qpi")["pose"][2]) > 3
    assert "stop_ready" not in votes.best("plain_qpi")


def test_ball_search_has_no_topk_cap_and_color_disambiguates() -> None:
    shape = np.array([[0., 0.], [3., 0.], [.6, .4], [2.1, -.5]])
    # Many exact geometric collisions, with only one appearance match.
    xy = np.concatenate([shape + [i * 10, 0] for i in range(40)])
    rng = np.random.default_rng(1)
    features = rng.random((len(xy), 3))
    config = VotingConfig(neighbors=3, hash_radius=0.01, position_noise_std_m=0)
    index = QuadIndex.build(xy, features, config)
    target = 31
    result = query_votes(index, shape, features[4 * target:4 * target + 4], (1,), config)[1]
    assert result["ball_candidates"] == 40
    assert result["methods"]["color_qpi"]["vote_best"]["pose"][0] == pytest.approx(target * 10)
    # With only four observations there is no additional-point evidence.
    assert result["methods"]["color_qpi"]["best"] is None
    assert result["methods"]["color_qpi"]["early_stop"] is None


def test_neutral_features_make_both_voting_methods_identical() -> None:
    rng = np.random.default_rng(12)
    xy = rng.uniform(-5, 5, (100, 2))
    features = np.zeros((100, 8))
    config = VotingConfig()
    index = QuadIndex.build(xy, features, config)
    results = query_votes(index, xy[:20], features[:20], (1, 4, 10), config)
    for snapshot in results.values():
        for key in ("best", "vote_best", "early_stop", "verification_count"):
            assert snapshot["methods"]["plain_qpi"][key] == snapshot["methods"]["color_qpi"][key]


def test_pr_counts_misses_wrong_poses_negatives_and_ties() -> None:
    rows = [dict(positive=True, predicted=True, correct=True, confidence=.9),
            dict(positive=True, predicted=True, correct=False, confidence=.8),
            dict(positive=False, predicted=True, correct=False, confidence=.9),
            dict(positive=True, predicted=False, correct=False, confidence=None)]
    curve = precision_recall(rows)
    assert len(curve) == 3
    assert curve[1]["accepted"] == 2
    assert curve[1]["precision"] == .5
    assert curve[-1]["recall"] == pytest.approx(1 / 3)
    config = BenchmarkConfig(calibration_min_accepts=1)
    assert calibrate_threshold(rows, config) is None
    assert operating_metrics(rows, None)["recall"] == 0
    assert operating_metrics(rows, .9)["negative_false_accept_rate"] == 1


def test_nested_maps_and_query_noise_preserve_separate_truth() -> None:
    config = BenchmarkConfig(map_sizes=(400, 800), sample_budgets=(1,), map_plot_samples=1,
                             seeds=(3,), positive_queries=3, negative_queries=1)
    xy, rgb = nested_map(config, 3)
    assert len(xy) == 800
    assert np.max(np.abs(xy[:400])) <= 10
    assert np.all(np.max(np.abs(xy[400:]), axis=1) >= 10)
    clean = replace(config, dropout=0, color_noise_std=0,
                    voting=replace(config.voting, position_noise_std_m=0))
    queries = make_queries(xy, rgb, clean, 3, calibration=False)
    for query in queries[:-1]:
        x, y, theta = query.truth
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        np.testing.assert_allclose(query.xy @ rotation.T + [x, y], xy[query.source_ids], atol=1e-12)
        np.testing.assert_array_equal(query.features, rgb[query.source_ids])
    assert queries[-1].truth is None
    assert np.all(queries[-1].source_ids == -1)
    assert not np.array_equal(queries[0].xy, make_queries(xy, rgb, clean, 3, calibration=True)[0].xy)
    shuffled = make_queries(xy, rgb, replace(clean, color_mode="shuffled"), 3, calibration=False)
    for before, after in zip(queries, shuffled, strict=True):
        np.testing.assert_array_equal(before.xy, after.xy)


def test_end_to_end_static_artifacts(tmp_path) -> None:
    config = BenchmarkConfig(map_sizes=(400, 500), sample_budgets=(1, 2), map_plot_samples=2,
                             seeds=(5,), positive_queries=2, negative_queries=1,
                             calibration_positive_queries=2, calibration_negative_queries=1,
                             calibration_min_accepts=100, include_geometry_verifier=True,
                             voting=VotingConfig(index_quads_per_point=2))
    summary = run_benchmark(tmp_path / "benchmark", config, progress=None)
    assert len(summary["groups"]) == 12
    assert all(g["test_operating_point"]["precision"] is None for g in summary["groups"])
    for name in ("map_size.png", "sample_budget.pdf", "precision_recall.png", "results.csv",
                 "summary.json", "report.md", "seed_5/index_500.npz"):
        assert (tmp_path / "benchmark" / name).stat().st_size > 0
    with np.load(tmp_path / "benchmark/seed_5/index_400.npz") as small, np.load(tmp_path / "benchmark/seed_5/index_500.npz") as large:
        assert len(large["tuples"]) == 1000
        assert {tuple(t) for t in small["tuples"]} <= {tuple(t) for t in large["tuples"]}


def test_feasibility_bound_never_rejects_a_ball_with_a_valid_hash() -> None:
    rng = np.random.default_rng(61)
    hashes, _, valid = canonical_quad_batch(rng.normal(size=(1000, 4, 2)))
    hashes = hashes[valid]
    delta = rng.normal(size=hashes.shape)
    delta *= rng.uniform(0, .08, (len(delta), 1)) / np.linalg.norm(delta, axis=1)[:, None]
    assert hash_ball_feasible(hashes + delta, .08).all()
    assert not hash_ball_feasible(np.array([[4., 4., 5., 5.]]), .08)[0]


def test_conditional_symmetry_preserves_all_ball_hits() -> None:
    rng = np.random.default_rng(62)
    xy = rng.uniform(-5, 5, (120, 2))
    config = VotingConfig()
    index = QuadIndex.build(xy, rng.random((len(xy), 3)), config)
    query = xy + rng.normal(0, .04, xy.shape)
    pool, _ = sample_query_quads(query, config, 80, 5)
    total_all, total_kept = 0, 0
    for quad in pool:
        all_hashes, all_orders = quad_query_variants(query[quad], .04)
        kept_hashes, kept_orders = quad_query_variants(query[quad], .04, radius=.08)
        def hits(hashes, orders):
            return {(tuple(order), row) for order, rows in zip(orders, index.tree.query_ball_point(hashes, .08), strict=True) for row in rows}
        assert hits(all_hashes, all_orders) == hits(kept_hashes, kept_orders)
        total_all += len(all_hashes)
        total_kept += len(kept_hashes)
    assert total_kept < total_all / 2


def test_feasible_sampler_uses_reproducible_prefixes() -> None:
    xy = np.random.default_rng(63).normal(size=(80, 2)) * 3
    config = VotingConfig(query_sampling="feasible", symmetry_mode="feasible")
    short, size = sample_query_quads(xy, config, 8, 7)
    long, same_size = sample_query_quads(xy, config, 16, 7)
    assert size == same_size
    np.testing.assert_array_equal(short, long[:8])
    for quad in long:
        assert len(quad_query_variants(xy[quad], .04, radius=.08)[0]) > 0


def test_query_neighbor_override_does_not_change_the_map_index() -> None:
    xy = np.random.default_rng(65).uniform(-5, 5, (120, 2))
    base = VotingConfig(query_neighbors=None)
    compact = replace(base, query_neighbors=3)
    np.testing.assert_array_equal(local_quad_pool(xy, base), local_quad_pool(xy, compact))
    assert len(local_quad_pool(xy, compact, query=True)) < len(local_quad_pool(xy, base, query=True))


def test_geometric_verifier_can_accept_one_quad_using_nonseed_points() -> None:
    xy = np.random.default_rng(64).uniform(-4, 4, (24, 2))
    map_xy = np.concatenate([xy[:4] + [-100, 0], xy + [100, 0]])
    verifier = GeometryVerifier(map_xy, xy, 1)
    verifier.update(np.array([[-100., 0, 0], [100., 0, 0]]),
                    np.array([[0, 1, 2, 3]] * 2), np.array([[0, 1, 2, 3], [4, 5, 6, 7]]))
    best = verifier.best()
    np.testing.assert_allclose(best["pose"], [100, 0, 0], atol=1e-10)
    assert best["support"] == 20
    assert best["verification_points"] == 20
    assert verifier.first_accepted["stop_ready"]


def test_verifier_excludes_seed_evidence_and_duplicate_map_assignments() -> None:
    map_xy = np.array([[0., 0.], [10, 0], [0, 10], [10, 10], [20, 20]])
    xy = np.concatenate([map_xy, [[20.01, 20], [20, 20.01], [.01, 0]]])
    verifier = GeometryVerifier(map_xy, xy, 1, VerificationConfig(refine=False))
    verifier.update(np.zeros((1, 3)), np.array([[0, 1, 2, 3]]), np.array([[0, 1, 2, 3]]))
    assert verifier.best()["support"] == 1
    assert verifier.first_accepted is None


def test_feature_selection_is_rigid_invariant_in_arbitrary_dimensions() -> None:
    rng = np.random.default_rng(901)
    xy, features = rng.normal(size=(70, 2)), rng.normal(size=(70, 64))
    config = VotingConfig(selection="joint_distance", min_span_m=.01)
    pool = local_quad_pool(xy, config, features=features)
    theta = .7
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transformed = local_quad_pool(xy @ rotation.T + [20, 30], config, features=features)
    np.testing.assert_array_equal(pool, transformed)
    order = rng.permutation(len(xy))
    permuted = local_quad_pool(xy[order], config, features=features[order])
    assert {tuple(row) for row in pool} == {tuple(sorted(order[row])) for row in permuted}
    a, _ = sample_query_quads(xy, config, 4, 7, features)
    b, _ = sample_query_quads(xy, config, 8, 7, features)
    np.testing.assert_array_equal(a, b[:4])


def test_feature_selector_radius_and_constant_high_dimensional_features() -> None:
    rng = np.random.default_rng(905)
    xy = rng.uniform(-4, 4, (100, 2))
    config = VotingConfig(selection="joint_distance", neighbors=12, selection_radius_m=1.5,
                          min_span_m=.01, max_span_m=20)
    # Constant features must remain well defined and reproducible.
    features = np.ones((len(xy), 64))
    pool = local_quad_pool(xy, config, features=features)
    assert len(pool) > 0
    for quad in pool:
        distance = np.linalg.norm(xy[quad, None] - xy[quad][None], axis=2)
        assert (distance.max(axis=1) <= 1.5 + 1e-12).any()
    order = rng.permutation(len(xy))
    other = local_quad_pool(xy[order], config, features=features[order])
    assert {tuple(row) for row in pool} == {tuple(sorted(order[row])) for row in other}


def test_joint_selector_can_choose_beyond_geometric_nearest_neighbors() -> None:
    rng = np.random.default_rng(906)
    xy, features = rng.uniform(-2, 2, (30, 2)), rng.random((30, 7))
    config = VotingConfig(selection="joint_distance", neighbors=12, selection_radius_m=2,
                          selection_feature_scale_m=4, min_span_m=.01)
    pool = local_quad_pool(xy, config, query=True, features=features)
    basis, _ = np.linalg.qr(rng.normal(size=(features.shape[1], features.shape[1])))
    rotated_features = local_quad_pool(xy, config, query=True, features=features @ basis)
    np.testing.assert_array_equal(pool, rotated_features)
    geometric = local_quad_pool(xy, replace(config, selection="geometry", neighbors=5), query=True)
    assert {tuple(row) for row in pool} - {tuple(row) for row in geometric}
    # Constant features reduce exactly to spatial ordering within the same radius.
    neutral = local_quad_pool(xy, config, query=True, features=np.ones_like(features))
    np.testing.assert_array_equal(neutral, geometric)


def test_verification_stops_after_one_quad_with_additional_evidence() -> None:
    rng = np.random.default_rng(902)
    xy, features = rng.uniform(-4, 4, (60, 2)), rng.random((60, 9))
    config = VotingConfig(position_noise_std_m=0, hash_radius=.001)
    index = QuadIndex.build(xy, features, config)
    complete = query_votes(index, xy + [2, 1], features, (1, 8), config)
    assert complete[1]["methods"]["color_qpi"]["early_stop"]["samples_used"] == 1
    for method in ("plain_qpi", "color_qpi"):
        online = query_votes(index, xy + [2, 1], features, (8,), config, only_method=method, early_exit=True)[8]
        assert online["samples_used"] == 1
        assert online["methods"][method]["early_stop"] == complete[1]["methods"][method]["early_stop"]
        np.testing.assert_allclose(online["methods"][method]["best"]["pose"], [-2, -1, 0], atol=1e-10)


def test_stored_quad_budget_is_enforced_without_changing_hashes() -> None:
    rng = np.random.default_rng(903)
    xy, features = rng.uniform(-5, 5, (120, 2)), rng.random((120, 3))
    full = QuadIndex.build(xy, features, VotingConfig())
    small = QuadIndex.build(xy, features, VotingConfig(index_quads_per_point=1))
    assert len(small.tuples) == len(xy)
    lookup = {tuple(t): h for t, h in zip(full.tuples, full.hashes, strict=True)}
    for t, h in zip(small.tuples, small.hashes, strict=True):
        np.testing.assert_array_equal(h, lookup[tuple(t)])


def test_batched_verifier_early_exit_preserves_first_decision() -> None:
    rng = np.random.default_rng(904)
    xy = rng.uniform(-4, 4, (40, 2))
    poses = np.tile([100., 100., 0.], (700, 1))
    poses[523] = 0
    vertices = np.tile(np.arange(4), (len(poses), 1))
    complete, online = GeometryVerifier(xy, xy, 1), GeometryVerifier(xy, xy, 1)
    complete.update(poses, vertices, vertices)
    online.update(poses, vertices, vertices, stop_on_accept=True)
    assert online.checked == 524
    assert complete.checked == 700
    assert online.first_accepted == complete.first_accepted
