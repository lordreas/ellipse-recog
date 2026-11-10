import json
from pathlib import Path
import inspect

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('pyboreas')
pytest.importorskip('cv2')

from ellipse_recog import api  # noqa: E402
from ellipse_recog.boreas import splits  # noqa: E402
from ellipse_recog.boreas.paths import MAP_SEQUENCE, OFF_ROUTE, SAME_SEASON  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence  # noqa: E402
from ellipse_recog.eval.runner import RunConfig, Runner, load_results  # noqa: E402

from boreas_fixture import make  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_work_root(tmp_path, monkeypatch):
    # landmark caches follow WORK_ROOT; keep tests out of the real one, but reuse downloaded model weights
    from ellipse_recog.boreas.paths import work_root
    models = work_root() / 'models'
    monkeypatch.setenv('TORCH_HOME', str(models / 'torch'))
    monkeypatch.setenv('HF_HOME', str(models / 'hf'))
    monkeypatch.setenv('WORK_ROOT', str(tmp_path / 'work_env'))


@pytest.fixture(scope='module')
def fixture_root(tmp_path_factory):
    root = tmp_path_factory.mktemp('boreas')
    make(root)
    out = tmp_path_factory.mktemp('splits')
    splits.build(root, out, sequences=(MAP_SEQUENCE, SAME_SEASON, OFF_ROUTE))
    return root, out


def config(fixture_root, tmp_path, methods, **kw):
    root, sdir = fixture_root
    return RunConfig(name='t', sets=['A', 'B', 'B2', 'E'], budget_s=1.0, refine=False, methods=methods,
                     splits_dir=str(sdir), boreas_root=str(root), work_root=str(tmp_path / 'work'), **kw)


def test_fixture_frames_and_splits(fixture_root):
    root, sdir = fixture_root
    q = splits.load_queries('outbound', sdir)
    counts = q['set'].value_counts()
    assert counts.get('A', 0) >= 8 and counts.get('B', 0) >= 8 and counts.get('B2', 0) >= 8 and counts.get('E', 0) >= 8
    seq = Sequence(MAP_SEQUENCE, root)
    rec = seq.record(int(seq.lidar.stamps[3]))
    # ground truth places the scan on the world: scan points of the walls end at |y| = 20
    pts = rec.frame.points @ rec.T_map_lidar[:3, :3].T + rec.T_map_lidar[:3, 3]
    wall = np.abs(np.abs(pts[:, 1]) - 20) < 0.05
    assert wall.sum() > 100
    assert rec.frame.image.shape == (48, 64, 3)


def test_oracle_abstain_keyframe_oracle(fixture_root, tmp_path):
    cfg = config(fixture_root, tmp_path, {'oracle': {}, 'abstain': {}, 'keyframe_oracle': {}})
    run_dir = Runner(cfg, tmp_path / 'run', log=lambda *_: None).run()
    df = load_results(run_dir)
    inmap = df['label'].isin(['same', 'opposite'])
    o = df[(df['method'] == 'oracle')]
    assert (o[inmap]['te'] < 1e-9).all() and (o[~inmap]['status'] == 'none').all()
    assert (df[df['method'] == 'abstain']['status'] == 'none').all()
    k = df[(df['method'] == 'keyframe_oracle') & inmap]
    assert (k['te'] < 6).all() and (k['re'] < 1e-6).all()
    assert (run_dir / 'results.parquet').exists() and (run_dir / 'report.md').exists()
    summary = json.loads((run_dir / 'summary.json').read_text())
    rec = pd.DataFrame(summary['recall'])
    assert (rec[rec['method'] == 'oracle']['0.25m2d'] == 1).all()
    assert (rec[rec['method'] == 'abstain']['place'] == 0).all()


def test_resume_does_not_repeat(fixture_root, tmp_path):
    cfg = config(fixture_root, tmp_path, {'abstain': {}}, limit=3)
    run_dir = tmp_path / 'run'
    Runner(cfg, run_dir, log=lambda *_: None).run()
    n = len((run_dir / 'results' / 'abstain.jsonl').read_text().splitlines())
    Runner(cfg, run_dir, log=lambda *_: None).run()
    assert len((run_dir / 'results' / 'abstain.jsonl').read_text().splitlines()) == n


def test_localize_never_sees_ground_truth():
    fields = {f.name for f in api.Frame.__dataclass_fields__.values()}
    assert fields == {'uid', 'points', 'intensity', 'ring', 'image', 'K', 'T_cam_lidar'}
    params = list(inspect.signature(api.PlaceRecognizer.localize).parameters)
    assert params == ['self', 'frame', 'budget_s']


class _Recorder(api.PlaceRecognizer):
    """Returns a pose computed from the frame only; used to check GT independence."""

    def build_map(self, frames, workdir):
        workdir.mkdir(parents=True, exist_ok=True)
        np.save(workdir / 'm.npy', np.stack([f.T_map_lidar for f in frames]))

    def load_map(self, workdir):
        self.m = np.load(workdir / 'm.npy')

    def localize(self, frame, budget_s=None):
        i = int(np.abs(frame.points).sum()) % len(self.m)
        return api.Estimate(self.m[i], float(i))

    def needs_images_for_map(self):
        return False


def test_results_unchanged_when_query_ground_truth_is_permuted(fixture_root, tmp_path, monkeypatch):
    api._REGISTRY['_recorder'] = _Recorder
    cfg = config(fixture_root, tmp_path, {'r': {'method': '_recorder'}}, limit=4)
    a = load_results(Runner(cfg, tmp_path / 'a', log=lambda *_: None).run())
    original = Sequence.gt_T_map_lidar
    rng = np.random.default_rng(0)

    def permuted(self, stamp):
        T = original(self, stamp).copy()
        T[:3, 3] += rng.normal(0, 50, 3)
        return T

    monkeypatch.setattr(Sequence, 'gt_T_map_lidar', permuted)
    b = load_results(Runner(cfg, tmp_path / 'b', log=lambda *_: None).run())
    assert a['est'].tolist() == b['est'].tolist()
    assert not np.allclose(a['te'].astype(float), b['te'].astype(float))


def test_ours_localizes_on_fixture(fixture_root, tmp_path):
    methods = {'ours': {'method': 'ours', 'landmarks': 'lidar_corners', 'feature': 'eig',
                        'landmark_params': {'n_max': 200, 'nms_radius': 1.0},
                        'spatial': {'min_span': 1.0, 'max_span': 12.0, 'min_fraction': 0.1},
                        'record_bytes_per_point': 4000}}
    cfg = config(fixture_root, tmp_path, methods, limit=6)
    cfg.sets = ['A', 'B2', 'E']
    df = load_results(Runner(cfg, tmp_path / 'run', log=lambda *_: None).run())
    inmap = df[df['label'] != 'absent']
    hits = (inmap['te'].astype(float) < 0.5).mean()
    assert hits >= 0.5, inmap[['set', 'status', 'te', 're']]
    assert (df[df['label'] == 'absent']['status'] != 'ok').mean() >= 0.5


L1 = {'landmarks': 'lidar_corners', 'feature': 'eig', 'landmark_params': {'n_max': 200, 'nms_radius': 1.0},
      'spatial': {'min_span': 1.0, 'max_span': 12.0, 'min_fraction': 0.1}}


@pytest.mark.parametrize('name,params', [
    ('scan_context', {}),
    ('feature_first', {**L1, 'top_k': 20}),
    ('association', {**L1, 'tile_step_m': 20.0, 'tile_radius_m': 50.0, 'top_k': 10}),
])
def test_baselines_run_on_fixture(fixture_root, tmp_path, name, params):
    cfg = config(fixture_root, tmp_path, {name: {'method': name, **params}}, limit=6)
    cfg.sets = ['A', 'B2']
    cfg.budget_s = 3.0
    df = load_results(Runner(cfg, tmp_path / 'run', log=lambda *_: None).run())
    assert (df['status'] != 'error').all(), df['error'].tolist()
    assert (df['te'].astype(float) < 15).mean() >= 0.5, df[['set', 'status', 'te', 're']]


@pytest.mark.skipif(not (Path(__file__).parents[1] / 'external/standalone/build/btc_forest').exists(),
                    reason='native BTC/STD not built')
@pytest.mark.parametrize('name', ['btc', 'std'])
def test_native_runs_on_fixture(fixture_root, tmp_path, name):
    cfg = config(fixture_root, tmp_path, {name: {'method': name}}, limit=4)
    cfg.sets = ['A']
    df = load_results(Runner(cfg, tmp_path / 'run', log=lambda *_: None).run())
    assert (df['status'] != 'error').all(), df['error'].tolist()


def test_player_writes_rrd(fixture_root, tmp_path):
    pytest.importorskip('rerun')
    from ellipse_recog.viz import play
    cfg = config(fixture_root, tmp_path, {'ours': {'method': 'ours', **L1}}, limit=3)
    cfg.sets = ['A']
    run_dir = Runner(cfg, tmp_path / 'run', log=lambda *_: None).run()
    out = tmp_path / 'clip.rrd'
    play.main([str(run_dir), '--method', 'ours', '--save', str(out)])
    assert out.exists() and out.stat().st_size > 10000


def test_audit_on_fixture(fixture_root, tmp_path):
    from ellipse_recog.eval.audit import run_audit
    cfg = config(fixture_root, tmp_path, {'ours': {'method': 'ours', **L1}}, limit=4)
    cfg.sets = ['A', 'B2']
    s = run_audit(cfg, 'ours', tmp_path / 'audit', log=lambda *_: None)
    assert set(s.index) == {'A', 'B2'}
    assert (s['rep_q_0.5'] > 0.3).all() and (s['n'] > 10).all()
    assert 'tuple_survival' in s and 'feat_rank_med' in s


def test_visual_runs_on_fixture(fixture_root, tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('lightglue')
    cfg = config(fixture_root, tmp_path, {'visual': {'method': 'visual'}}, limit=3)
    cfg.sets = ['A']
    df = load_results(Runner(cfg, tmp_path / 'run', log=lambda *_: None).run())
    assert (df['status'] != 'error').all(), df['error'].tolist()


def test_ours_keyframe_tuples_on_fixture(fixture_root, tmp_path):
    cfg = config(fixture_root, tmp_path, {'ours': {'method': 'ours', **L1, 'map_tuples': 'keyframe',
                                                   'record_bytes_per_point': 4000}}, limit=6)
    cfg.sets = ['A', 'B2']
    df = load_results(Runner(cfg, tmp_path / 'run', log=lambda *_: None).run())
    assert (df['te'].astype(float) < 0.5).mean() >= 0.5, df[['set', 'status', 'te']]


def test_ours_map_rule_query_pool_on_fixture(fixture_root, tmp_path):
    cfg = config(fixture_root, tmp_path, {'ours': {'method': 'ours', **L1, 'map_tuples': 'keyframe',
                                                   'query_pool': 'map_rule', 'record_bytes_per_point': 4000}}, limit=6)
    cfg.sets = ['A', 'B2']
    df = load_results(Runner(cfg, tmp_path / 'run', log=lambda *_: None).run())
    assert (df['te'].astype(float) < 0.5).mean() >= 0.5, df[['set', 'status', 'te']]
