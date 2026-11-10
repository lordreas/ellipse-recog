"""C2O Algorithm 1 tetrahedron construction with exact spatial searches.

Uses the published sphere/donut/virtual-fourth-point construction. Retrieval
uses our canonical edge descriptor, ball index and common scheduler; this is
NOT the complete C2O query algorithm or its RMS-distance completeness guarantee.
"""
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.tuplehash.index import SpatialIndex


def donut_pool(x, features, desc, cfg, selection='donut', query=False, budget=None):
    if x.shape[1] != 3 or desc.points != 4:
        raise ValueError('Donut construction needs four 3D points')
    tree = cKDTree(x); result = []
    size = min(1.5, cfg.max_span/2)
    extent = np.linalg.norm(np.ptp(x, axis=0))
    anchors = np.linspace(0, len(x)-1, min(len(x), cfg.max_samples), dtype=int) if query else range(len(x))
    for anchor in anchors:
        if budget is not None and budget.expired: break
        a = x[anchor]; radius = size*1.1; b_id = None
        while radius <= max(extent*2, size*2):
            hits = np.asarray(tree.query_ball_point(a, radius), int)
            distances = np.linalg.norm(x[hits]-a, axis=1)
            eligible = np.flatnonzero(distances >= size)
            if len(eligible):
                b_id = hits[eligible[np.argmin(distances[eligible])]]; break
            radius *= 2
        if b_id is None: continue
        b = x[b_id]; length = np.linalg.norm(b-a); axis = (b-a)/length
        center = (a+b)/2; circle_radius = np.sqrt(3)/2*length
        basis = np.eye(3)[np.argmin(np.abs(axis))]
        u = np.cross(axis, basis); u /= np.linalg.norm(u); v = np.cross(axis, u)
        theta = np.arange(16)*2*np.pi/16
        virtual = center+circle_radius*(np.cos(theta)[:, None]*u+np.sin(theta)[:, None]*v)
        upper = float(tree.query(virtual)[0].min())
        # Every point nearer to the circle lies inside this enclosing ball.
        ids = np.asarray(tree.query_ball_point(center, circle_radius+upper+1e-10), int)
        rel = x[ids]-center; axial = rel@axis
        radial = rel-axial[:, None]*axis
        distance = np.hypot(axial, np.linalg.norm(radial, axis=1)-circle_radius)
        c_id = ids[np.argmin(distance)]
        radial = x[c_id]-center; radial -= (radial@axis)*axis
        norm = np.linalg.norm(radial)
        if norm < 1e-10: continue
        radial /= norm
        # Fixed handedness around AB; cos(angle)=1/3 in a regular tetrahedron.
        fourth = center+circle_radius*(radial/3+np.sqrt(8)/3*np.cross(axis, radial))
        d_id = int(tree.query(fourth)[1])
        ids = np.array([anchor, b_id, c_id, d_id])
        if len(np.unique(ids)) != 4: continue
        span = np.linalg.norm(x[ids, None]-x[None, ids], axis=-1).max()
        if cfg.min_span <= span <= cfg.max_span: result.append(ids)
    if not result: return np.empty((0, 4), int)
    result = np.unique(np.sort(result, axis=1), axis=0)
    if query:
        pts = x[result]
        span = np.linalg.norm(pts[:, :, None]-pts[:, None, :], axis=-1).max(axis=(1, 2))
        result = result[np.argsort(-span, kind='stable')][:cfg.max_samples]
    return result


def build_donut_index(x, features, desc, cfg, record_bytes_per_point=192):
    pool = donut_pool(x, features, desc, cfg)
    h, order, valid = desc.canonical(x[pool])
    tuples = np.take_along_axis(pool, order, axis=1)[valid]; h = h[valid]
    limit = int(len(x)*record_bytes_per_point/(8*(desc.width+desc.points)))
    if len(h)>limit:
        chosen = np.sort(np.random.default_rng(2718).choice(len(h), limit, replace=False))
        h, tuples = h[chosen], tuples[chosen]
    return SpatialIndex(x, features, desc, 'donut', tuples, h, cKDTree(h), cKDTree(x))
