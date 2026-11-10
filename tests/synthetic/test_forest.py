import numpy as np
from ellipse_recog.synthetic.forest import Forest, forest_queries
from ellipse_recog.synthetic.donut_selection import donut_pool
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.index import SpatialConfig


def test_surface_geometry_and_persistence():
    w = Forest.create(4, 52); c = w.sample(100)
    assert np.allclose(Forest.create(8, 52).trees[:4], w.trees)
    assert np.array_equal(c['x'], w.sample(100)['x'])
    assert np.array_equal(c['f'], w.sample(100)['f'])
    assert not np.array_equal(c['x'], w.sample(100, 1)['x'])
    for i, (cx, cy, r, h, crown) in enumerate(w.trees):
        p = c['x'][c['tree']==i]-[cx, cy, 0]
        on_cylinder = np.isclose(np.linalg.norm(p[:, :2], axis=1), r)
        on_sphere = np.isclose(np.linalg.norm(p-[0, 0, h], axis=1), crown)
        assert np.all(on_cylinder|on_sphere)
    assert np.allclose(np.linalg.norm(c['normals'], axis=1), 1)


def test_query_pose_and_absent_world():
    w = Forest.create(4, 52); c = w.sample(100)
    q = forest_queries(w, c, count=2, absent=1, noise=0, feature_noise=0)
    for v in q[:2]:
        assert np.allclose(v['x']@v['rotation'].T+v['translation'], c['x'][v['ids']])
        assert np.array_equal(v['f'], c['f'][v['ids']])
    assert not q[-1]['positive']
    assert np.all(q[-1]['ids']==-1)


def test_donut_rigid_invariance():
    rng = np.random.default_rng(54); x = rng.uniform(-3, 3, (100, 3)); f = rng.random((100, 3))
    r = np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    desc = Descriptor('edges', 3, 4); cfg = SpatialConfig()
    a = donut_pool(x, f, desc, cfg); b = donut_pool(x@r.T+[10,2,3], f, desc, cfg)
    assert len(a)>0
    assert np.array_equal(a, b)


def test_surface_verifier_rejects_wrong_color_copy_and_excludes_seeds():
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from ellipse_recog.synthetic.forest_matching import SurfaceVerifier
    from ellipse_recog.tuplehash.budget import ComputeBudget
    rng=np.random.default_rng(55);x=rng.uniform(0,2,(20,3));f=rng.random((20,3))
    m=np.r_[x,x+[20,0,0]];colors=np.r_[f,1-f]
    idx=SimpleNamespace(xy=m,features=colors,map_tree=cKDTree(m))
    verifier=SurfaceVerifier(idx,x,f,SpatialConfig(),feature_radius=.01)
    q=np.array([[0,1,2,3]])
    verifier.check(np.eye(3)[None],np.array([[20.,0,0]]),q,q+20,ComputeBudget(1))
    assert verifier.best is None
    verifier.check(np.eye(3)[None],np.zeros((1,3)),q,q,ComputeBudget(1))
    assert verifier.best['inliers']==16
    assert verifier.best['score']==1


def test_prerejective_feature_baseline_handles_both_dimensions():
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from ellipse_recog.synthetic.forest_matching import SurfaceVerifier, query_prerejective
    rng=np.random.default_rng(902)
    for dimension in (2,3):
        x=rng.uniform(-2,2,(24,dimension));f=rng.random((24,12));shift=np.arange(dimension)+10
        idx=SimpleNamespace(xy=x+shift,features=f,map_tree=cKDTree(x+shift),feature_tree=cKDTree(f))
        cfg=SpatialConfig(noise=.01);verifier=SurfaceVerifier(idx,x,f,cfg,feature_radius=.001)
        result=query_prerejective(idx,x,f,cfg,.2,verifier,feature_radius=.001)
        assert result['prediction'] is not None
        assert np.allclose(result['prediction']['translation'],shift)


def test_lazy_feature_queries_are_scalar_and_cached():
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from ellipse_recog.synthetic.forest_matching import SurfaceVerifier
    from ellipse_recog.synthetic.forest_feature_first import query_feature_first
    class TrackedTree:
        def __init__(self,f):self.tree=cKDTree(f);self.calls=0
        def query_ball_point(self,f,r):
            assert f.ndim==1
            self.calls+=1
            return self.tree.query_ball_point(f,r)
    rng=np.random.default_rng(601);x=rng.uniform(-2,2,(24,3));f=rng.random((24,12))
    tree=TrackedTree(f);idx=SimpleNamespace(xy=x+10,features=f,map_tree=cKDTree(x+10),feature_tree=tree)
    cfg=SpatialConfig(noise=.01);verifier=SurfaceVerifier(idx,x,f,cfg,.001)
    result=query_feature_first(idx,x,f,cfg,.2,verifier,feature_radius=.001)
    assert result['prediction'] is not None
    assert np.allclose(result['prediction']['translation'],[10,10,10])
    assert tree.calls==result['feature_probes']<=len(x)
    verifier=SurfaceVerifier(idx,x,f,cfg,.001);tree.calls=0
    result=query_feature_first(idx,x,f,cfg,0,verifier,feature_radius=.001)
    assert tree.calls==0 and result['prediction'] is None
