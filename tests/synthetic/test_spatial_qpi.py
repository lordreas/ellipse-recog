import math
from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from ellipse_recog.tuplehash.budget import ComputeBudget
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.index import (SpatialConfig, SpatialIndex, ExtraVerifier,
                                     fit_rigid, query, rotation_error, query_feature_ransac)


def transform(d):
    if d==3: return Rotation.from_rotvec([.4,-.5,1.]).as_matrix()
    a=.7;return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])


@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('n',[3,4,5])
@pytest.mark.parametrize('kind',['edges','frame'])
@pytest.mark.parametrize('scaled',[False,True])
def test_descriptor_invariance_correspondence_and_query(d,n,kind,scaled):
    rng=np.random.default_rng(123);p=rng.normal(size=(12,n,d));desc=Descriptor(kind,d,n,scaled)
    h,order,valid=desc.canonical(p);assert valid.all();assert h.shape==(12,desc.width)
    permutation=rng.permutation(n);q=p[:,permutation] @ transform(d).T+3
    h2,o2,v2=desc.canonical(q)
    np.testing.assert_allclose(h,h2,atol=1e-12)
    np.testing.assert_array_equal(order,permutation[o2])
    if scaled:
        h3,_,_=desc.canonical(q*2);np.testing.assert_allclose(h,h3,atol=1e-12)
    for i in range(len(q)):
        variants,orders=desc.variants(q[i],.01)
        match=np.linalg.norm(variants-h[i],axis=1)<1e-10
        assert match.any()
        assert any(np.array_equal(permutation[o],order[i]) for o in orders[match])


@pytest.mark.parametrize('d',[2,3])
def test_rigid_fit_and_reflection(d):
    x=np.random.default_rng(2).normal(size=(8,d));r=transform(d);t=np.arange(d)+3
    rr,tt,error=fit_rigid(x,x@r.T+t)
    np.testing.assert_allclose(rr,r,atol=1e-12);np.testing.assert_allclose(tt,t,atol=1e-12)
    assert error<1e-12 and float(rotation_error(rr,r))<1e-7
    reflected=x.copy();reflected[:,0]*=-1
    rr,_,err=fit_rigid(x,reflected)
    assert np.linalg.det(rr)>0 and err>.01


def fixture(d=3,n=4):
    rng=np.random.default_rng(8);x=rng.uniform(-3,3,(100,d));f=rng.random((100,7))
    cfg=SpatialConfig(noise=.001,hash_radius=.03,verification_radius=.05,fit_radius=.05,log_threshold=10)
    index=SpatialIndex.build(x,f,Descriptor('frame',d,n),cfg,record_bytes_per_point=10000)
    r=transform(d);t=np.arange(d)*.1
    q=(x-t)@r
    return index,q,f,cfg,r,t


@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('n',[4,5])
@pytest.mark.parametrize('method',['exhaustive','feature_rank','geometry_vote','feature_vote','feature_gate'])
def test_shared_pipeline_localizes(d,n,method):
    index,x,f,cfg,r,t=fixture(d,n)
    out=query(index,x,f,cfg,method,seconds=2)
    assert out['prediction'] is not None
    np.testing.assert_allclose(out['prediction']['translation'],t,atol=1e-10)
    np.testing.assert_allclose(out['prediction']['rotation'],r,atol=1e-10)


def test_deadline_and_seed_exclusion():
    index,x,f,cfg,r,t=fixture()
    out=query(index,x,f,cfg,seconds=0)
    assert out['prediction'] is None and out['timed_out'] and out['checks']==0
    verifier=ExtraVerifier(index,x[:4],replace(cfg,min_extra=1,log_threshold=1))
    result=verifier.check(r[None],t[None],np.arange(4)[None],np.arange(4)[None],ComputeBudget(1))
    assert result is None


def test_native_call_finishing_after_deadline_cannot_accept():
    index,x,f,cfg,r,t=fixture()
    class ManualClock:
        elapsed=0.
        @property
        def expired(self): return self.elapsed>=1
    clock=ManualClock()
    tree=index.map_tree
    class SlowTree:
        def query(self,points):
            answer=tree.query(points)
            clock.elapsed=2.
            return answer
    index.map_tree=SlowTree()
    verifier=ExtraVerifier(index,x,cfg)
    result=verifier.check(r[None],t[None],np.arange(4)[None],np.arange(4)[None],clock)
    assert result is None and verifier.checked==1


def test_feature_control_and_empty_descriptor():
    index,x,f,cfg,r,t=fixture();index.feature_tree=cKDTree(index.features)
    out=query_feature_ransac(index,x,f,cfg,seconds=1,feature_radius=.001)
    assert out['prediction'] is not None
    d=Descriptor('frame',3,5)
    h,o,v=d.canonical(np.empty((0,5,3)))
    assert h.shape==(0,9) and o.shape==(0,5) and v.shape==(0,)


def test_symmetry_variants_and_planar_frame():
    desc=Descriptor('frame',3,4)
    p=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])
    h,order,valid=desc.canonical(p[None]);assert valid[0]
    noisy=p+np.random.default_rng(4).normal(0,.001,p.shape)
    hs,os=desc.variants(noisy,.01)
    assert any(np.array_equal(o,order[0]) for o in os)
    assert np.min(np.linalg.norm(hs-h,axis=1))<.02


@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('colored',[False,True])
def test_best_first_localizes_and_obeys_deadline(d,colored):
    from ellipse_recog.tuplehash.scheduling import query_best_first
    index,x,f,cfg,r,t=fixture(d)
    out=query_best_first(index,x,f,cfg,seconds=1,colored=colored,quantum=4)
    assert out['prediction'] is not None
    np.testing.assert_allclose(out['prediction']['rotation'],r,atol=1e-10)
    out=query_best_first(index,x,f,cfg,seconds=0,colored=colored,quantum=4)
    assert out['prediction'] is None and out['timed_out']


def test_best_first_drains_candidates_after_sampling():
    from ellipse_recog.tuplehash.scheduling import query_best_first
    from ellipse_recog.tuplehash.index import tuple_pool
    index,x,f,cfg,r,t=fixture()
    cfg=replace(cfg,max_samples=1)
    quad=tuple_pool(x,f,index.descriptor,cfg,query=True)[0]
    hashes,order,valid=index.descriptor.canonical(index.xy[quad][None])
    vertices=quad[order[0]]
    # A perfect-feature but geometrically unsupported copy is visited first.
    # The real tuple has poor features and must survive in the queue after the
    # one-sample pool is exhausted.
    xy=np.concatenate([index.xy,index.xy[vertices]+100])
    features=np.ones((len(xy),f.shape[1]));features[-4:]=0
    tuples=np.stack([vertices,np.arange(len(index.xy),len(xy))])
    hs=np.repeat(hashes,2,axis=0)
    small=SpatialIndex(xy,features,index.descriptor,'geometry',tuples,hs,cKDTree(hs),cKDTree(xy))
    out=query_best_first(small,x,np.zeros_like(f),cfg,seconds=2,colored=True,quantum=1)
    assert out['prediction'] is not None and out['samples']==1 and out['fits']>=2
    np.testing.assert_allclose(out['prediction']['translation'],t,atol=1e-10)
