"""Reading of the files every demo writes (agent rules, section "Files every demo writes").

A demo folder holds ``map_<name>.npz``, ``results/<variant>.csv`` and ``debug/<variant>/<query>.npz``.
Poses map query to map: ``p_map = s * R @ p_query + t``. Every field of a debug file may be missing;
the readers return ``None`` for a missing field or one that is all NaN. Ground truth is read here only
to draw it; no method reads these files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]


# ---- small geometry ---------------------------------------------------------------------------------
@dataclass
class Pose:
    R: np.ndarray
    t: np.ndarray
    s: float = 1.0

    def apply(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return self.s * x @ self.R.T + self.t

    def cov(self, c: np.ndarray) -> np.ndarray:
        """Covariances (N, d, d) of the query frame in the map frame."""
        return self.s ** 2 * np.einsum('ij,njk,lk->nil', self.R, c, self.R)

    @property
    def heading(self) -> float:
        return float(math.atan2(self.R[1, 0], self.R[0, 0]))

    @property
    def forward(self) -> np.ndarray:
        """Unit x axis of the query frame in the map frame."""
        return self.R[:, 0] / max(np.linalg.norm(self.R[:, 0]), 1e-12)


def ellipse_polygon(mean, cov, k=2.0, n=40) -> np.ndarray:
    """Closed polygon (n+1, 2) of the k-sigma ellipse of a 2D covariance."""
    w, V = np.linalg.eigh(np.asarray(cov, float)[:2, :2])
    a = np.linspace(0, 2 * np.pi, n + 1)
    circ = np.stack([np.cos(a), np.sin(a)], 1) * (k * np.sqrt(np.maximum(w, 0)))
    return np.asarray(mean, float)[:2] + circ @ V.T


def ellipsoid_axes(cov, k=2.0):
    """Half sizes (3,) and rotation quaternion xyzw of the k-sigma ellipsoid of a 3D covariance."""
    from scipy.spatial.transform import Rotation
    w, V = np.linalg.eigh(np.asarray(cov, float))
    if np.linalg.det(V) < 0:
        V[:, 0] = -V[:, 0]
    return k * np.sqrt(np.maximum(w, 0)), Rotation.from_matrix(V).as_quat()


def pose_error(a: Pose, b: Pose) -> tuple[float, float]:
    """Translation (map units) and rotation (deg) difference of two poses."""
    te = float(np.linalg.norm(a.t - b.t))
    Rd = a.R.T @ b.R
    if Rd.shape == (2, 2):
        return te, abs(math.degrees(math.atan2(Rd[1, 0], Rd[0, 0])))
    return te, math.degrees(math.acos(np.clip((np.trace(Rd) - 1) / 2, -1, 1)))


def cov_subset(cov, n_max: int, limit: float, order=None) -> np.ndarray:
    """Indices of at most ``n_max`` covariances whose 2-sigma ellipse/ellipsoid is smaller than ``limit``
    (half axis), in ``order`` (default: as given). Badly constrained landmarks (huge ellipsoids) would
    cover the view and are left out."""
    cov = np.asarray(cov, float)
    if not len(cov):
        return np.zeros(0, int)
    big = 2 * np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0))
    idx = np.arange(len(cov)) if order is None else np.asarray(order)
    return idx[big[idx] <= limit][:n_max]


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


# ---- the map ----------------------------------------------------------------------------------------
@dataclass
class DemoMap:
    name: str
    x: np.ndarray
    cov: np.ndarray | None = None
    kind: np.ndarray | None = None
    bg_image: Path | None = None
    bg_extent: np.ndarray | None = None       # xmin, xmax, ymin, ymax
    extra: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return self.x.shape[1]

    def extent(self, margin=0.04) -> np.ndarray:
        """xmin, xmax, ymin, ymax: the background extent, else the landmark box with a margin."""
        if self.bg_extent is not None:
            return np.asarray(self.bg_extent, float)
        lo, hi = self.box()
        lo, hi = lo[:2], hi[:2]
        pad = margin * max(hi - lo) + 1e-6
        return np.array([lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad])

    def box(self, q=0.5):
        """Robust bounding box (low, high per axis): percentiles q and 100 - q, so that a few far
        landmarks (badly constrained points of a visual map) do not set the view."""
        if len(self.x) < 50:
            return self.x.min(0), self.x.max(0)
        return np.percentile(self.x, q, axis=0), np.percentile(self.x, 100 - q, axis=0)

    @property
    def size(self) -> float:
        e = self.extent()
        return float(max(e[1] - e[0], e[3] - e[2]))


def resolve(path, base: Path) -> Path | None:
    """A path written by a demo: absolute, relative to the demo folder or relative to the repository."""
    if path is None:
        return None
    p = Path(str(path))
    for c in (p, base / p, REPO / p):
        if c.exists():
            return c
    return None


def _field(z, key):
    if key not in z.files:
        return None
    v = z[key]
    if v.dtype == object and v.shape == ():
        v = v.item()
        return v
    if v.dtype.kind == 'f' and v.size and np.all(np.isnan(v)):
        return None
    return v


def load_map(path: Path) -> DemoMap:
    z = np.load(path, allow_pickle=True)
    name = path.stem[4:] if path.stem.startswith('map_') else path.stem
    bg = _field(z, 'bg_image')
    bg = resolve(str(bg), path.parent) if bg is not None and str(bg) else None
    ext = _field(z, 'bg_extent')
    cov = _field(z, 'cov')
    return DemoMap(name, np.asarray(z['x'], float), None if cov is None else np.asarray(cov, float),
                   _field(z, 'kind'), bg, None if bg is None or ext is None else np.asarray(ext, float),
                   {k: z[k] for k in z.files if k not in ('x', 'cov', 'kind', 'bg_image', 'bg_extent')})


def query_map(q: 'Query', demo_dir: Path) -> Path | None:
    """The map named in the debug file (field ``map``: path or name), if any."""
    v = q.extra.get('map')
    if v is None or not str(v):
        return None
    v = str(v)
    for c in (resolve(v, demo_dir), resolve(f'map_{v}.npz', demo_dir)):
        if c is not None and c.suffix == '.npz':
            return c
    return None


def map_of_query(q: 'Query', demo_dir: Path, cache: dict | None = None) -> DemoMap | None:
    """The map of one query when the debug file carries it (``map_x``, optional ``map_cov``; queries of one
    variant against different maps, as in EuRoC) or names a map file (field ``map``); else None."""
    if q.extra.get('map_x') is not None:
        name = str(q.extra.get('map') or 'map')
        if cache is not None and name in cache:
            return cache[name]
        mc = q.extra.get('map_cov')
        m = DemoMap(name, np.asarray(q.extra['map_x'], float), None if mc is None else np.asarray(mc, float))
        if cache is not None:
            cache[name] = m
        return m
    p = query_map(q, demo_dir)
    if p is None:
        return None
    if cache is not None and str(p) in cache:
        return cache[str(p)]
    m = load_map(p)
    if cache is not None:
        cache[str(p)] = m
    return m


def find_map(demo_dir: Path, variant: str | None = None, name: str | None = None) -> Path | None:
    maps = sorted(demo_dir.glob('map_*.npz'))
    if name:
        p = demo_dir / f'map_{name}.npz'
        if not p.exists():
            raise SystemExit(f'{p} does not exist; maps: {[m.name for m in maps]}')
        return p
    if not maps:
        return None
    if len(maps) > 1 and variant:
        hit = [m for m in maps if m.stem[4:] in variant]
        if hit:
            return max(hit, key=lambda m: len(m.stem))
    return maps[0]


def demo_info(demo_dir: Path, variant: str | None = None) -> dict:
    """``demo.json`` of a demo folder (empty dict if missing or unreadable). With ``variant``: the entry of
    ``prefixes`` whose key starts the variant name replaces the folder fields (second dataset or front-end in
    one folder)."""
    import json
    j = Path(demo_dir) / 'demo.json'
    try:
        info = json.loads(j.read_text()) if j.exists() else {}
    except ValueError:
        return {}
    if variant:
        for pre, sub in (info.get('prefixes') or {}).items():
            if variant.startswith(pre) and isinstance(sub, dict):
                return sub
    return info


def demo_title(demo_dir: Path, name: str | None = None, short: bool = True, variant: str | None = None) -> str:
    """Display title of a demo, one pattern for all ("<modality> · <dataset>"): ``short_title`` of
    ``demo.json`` (or of its ``prefixes`` entry whose key starts the variant name, for a second dataset in
    one folder), else ``modality`` and ``dataset_short``/``dataset`` there or in a map file, else the
    modality alone (no dataset name)."""
    from .style import MODALITY
    name = name or Path(demo_dir).name
    info = demo_info(demo_dir)
    if variant:
        for pre, sub in (info.get('prefixes') or {}).items():
            if variant.startswith(pre) and isinstance(sub, dict):
                info = sub
                break
    if info.get('short_title'):
        return str(info['short_title'])
    if not info:
        for mp in sorted(Path(demo_dir).glob('map_*.npz')):
            z = np.load(mp, allow_pickle=True)
            if 'dataset' in z.files:
                info = {'dataset': str(z['dataset']), 'modality': str(z['modality']) if 'modality' in z.files else None}
                break
    mod = info.get('modality') or MODALITY.get(name, name)
    ds = info.get('dataset_short') or info.get('dataset')
    return f"{mod} · {ds}" if ds else mod


def idle_time(row: dict | None) -> float | None:
    """``time_ms`` of a results row only when the row marks it as measured on the idle machine
    (column ``time_idle`` true, or ``timing`` = 'idle'); times under load are not shown."""
    if row is None or row.get('time_ms') is None:
        return None
    idle = row.get('time_idle')
    idle = str(idle).lower() in ('true', '1', '1.0', 'yes') or str(row.get('timing', '')).lower() == 'idle'
    v = float(row['time_ms'])
    return v if idle and np.isfinite(v) else None


# ---- one query --------------------------------------------------------------------------------------
@dataclass
class Query:
    name: str
    q_x: np.ndarray
    q_cov: np.ndarray | None
    est: Pose | None
    accepted: bool
    truth: Pose | None
    matches: np.ndarray                       # (K, 2) int: query index, map index
    vote_t: np.ndarray | None                 # (H, d)
    vote_w: np.ndarray | None                 # (H,)
    vote_group: np.ndarray | None             # (H,) -1 = none
    vote_yaw: np.ndarray | None               # (H,) radians, optional
    count: int
    n: int
    text: str
    images: list[Path]
    landmark_uv: np.ndarray | None            # (N, 2) pixels in the image, NaN where not visible
    landmark_cam: np.ndarray | None           # (N,) index of the image of each landmark, optional
    extra: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return self.q_x.shape[1]

    @property
    def matched(self) -> np.ndarray:
        """Query landmarks matched by the answer; none when the query got no answer (the matches of a
        rejected best group are not shown as matched)."""
        m = np.zeros(len(self.q_x), bool)
        if self.accepted and len(self.matches):
            m[self.matches[:, 0]] = True
        return m

    def answer_group(self) -> int | None:
        """Group of the answer: the field ``best_group`` if written, else the group whose centre is
        nearest to the estimate (accepted answers only)."""
        if not self.accepted or self.est is None or self.vote_group is None:
            return None
        g = self.extra.get('best_group')
        if g is not None and int(g) >= 0:
            return int(g)
        gs = groups_of(self)
        if not gs:
            return None
        d = np.array([np.linalg.norm(g_['t'][:2] - self.est.t[:2]) for g_ in gs])
        c = self.extra.get('vote_cell')
        near = d <= d.min() + (float(c) if c is not None else 0.0) + 1e-9   # adjacent bins: the heaviest one
        return int(max((g_ for g_, k in zip(gs, near) if k), key=lambda g_: g_['weight'])['id'])

    def best_group(self) -> int | None:
        """The answer group, else the field ``best_group`` (the best try of a rejected query), else the
        group with the most vote weight."""
        g = self.answer_group()
        if g is not None:
            return g
        g = self.extra.get('best_group')
        if g is not None and int(g) >= 0 and self.vote_group is not None and (self.vote_group == int(g)).any():
            return int(g)
        gs = groups_of(self)
        return int(gs[0]['id']) if gs else None


def _cm(z, key):
    """A position field, from its centimetre integer copy ``<key>_cm`` when present (debug files that store
    floats in half precision keep exact positions there)."""
    v = _field(z, f'{key}_cm')
    if v is not None:
        return np.asarray(v, np.float64) / 100.0
    v = _field(z, key)
    return None if v is None else np.asarray(v, np.float64)


def _pose(z, p):
    R, t = _field(z, f'{p}_R'), _cm(z, f'{p}_t')
    if R is None or t is None:
        return None
    s = _field(z, f'{p}_s')
    s = 1.0 if s is None or not np.isfinite(float(s)) else float(s)
    return Pose(np.asarray(R, float), np.asarray(t, float).reshape(-1), s)


def _vote_yaw(z, H, per_vote):
    """Heading of every vote: the field ``vote_yaw``, else from ``vote_R`` (H, d, d) as the engine's
    ``Result.votes['R']``."""
    if _field(z, 'vote_yaw') is not None:
        return per_vote('vote_yaw', None)
    R = _field(z, 'vote_R')
    if R is not None and np.ndim(R) == 3 and len(R) == H:
        return np.arctan2(R[:, 1, 0], R[:, 0, 0]).astype(float)
    return None


def load_query(path: Path) -> Query:
    z = np.load(path, allow_pickle=True)
    q_x = np.asarray(_field(z, 'q_x'), float)
    d = q_x.shape[1]
    acc = _field(z, 'accepted')
    est = _pose(z, 'est')
    accepted = bool(acc) if acc is not None else est is not None
    m = _field(z, 'matches')
    m = np.zeros((0, 2), int) if m is None or not np.size(m) else np.asarray(m, int).reshape(-1, 2)
    img = _field(z, 'image')
    if img is None:
        imgs = []
    elif isinstance(img, (str, np.str_)) or (isinstance(img, np.ndarray) and img.shape == ()):
        imgs = [str(img)] if str(img) else []
    else:
        imgs = [str(p) for p in np.asarray(img).ravel() if str(p)]
    imgs = [r for r in (resolve(p, path.parent.parent.parent) for p in imgs) if r is not None]
    text = _field(z, 'text')
    known = {'q_x', 'q_cov', 'est_R', 'est_t', 'est_s', 'accepted', 'true_R', 'true_t', 'true_s', 'matches', 'vote_t',
             'vote_w', 'vote_group', 'vote_yaw', 'vote_R', 'best_R', 'best_t', 'best_s', 'count', 'n', 'text', 'image', 'landmark_uv', 'landmark_cam'}
    extra = {k: _field(z, k) for k in z.files if k not in known}
    best = _pose(z, 'best')                     # pose of the best group of a rejected query, if written
    if best is not None and np.all(np.isfinite(best.t)):
        extra['best_pose'] = best
    if extra.get('group_t') is None and extra.get('group_t_cm') is not None:
        extra['group_t'] = np.asarray(extra['group_t_cm'], float) / 100.0
    vt = _cm(z, 'vote_t')
    vt = None if vt is None or not len(vt) else np.asarray(vt, float).reshape(-1, d)
    H = 0 if vt is None else len(vt)

    def per_vote(key, default):
        v = _field(z, key)
        return default if v is None or len(np.ravel(v)) != H else np.asarray(v).ravel()

    cnt, n = _field(z, 'count'), _field(z, 'n')
    return limit_groups(Query(
        name=path.stem, q_x=q_x, q_cov=_field(z, 'q_cov'), est=est if accepted else est, accepted=accepted,
        truth=_pose(z, 'true'), matches=m, vote_t=vt,
        vote_w=None if vt is None else per_vote('vote_w', np.ones(H)).astype(float),
        vote_group=None if vt is None else per_vote('vote_group', -np.ones(H, int)).astype(int),
        vote_yaw=None if vt is None else _vote_yaw(z, H, per_vote),
        count=int(cnt) if cnt is not None else int(len(m)), n=int(n) if n is not None else len(q_x),
        text='' if text is None else str(text), images=imgs, landmark_uv=_field(z, 'landmark_uv'),
        landmark_cam=_field(z, 'landmark_cam'), extra=extra))


def limit_groups(q: Query, k: int = 8) -> Query:
    """For display only: with many groups (some demos keep hundreds), keep the ``k`` best (by
    ``group_count``, else by votes; the field ``best_group`` always kept) as groups 0..k-1 in that order;
    the votes of the others count as outside every group. Per-group fields ``group_*`` are reordered."""
    if q.vote_group is None:
        return q
    g = q.vote_group
    ids = np.unique(g[g >= 0])
    if len(ids) <= k + 4:
        return q
    G0 = int(ids.max()) + 1
    gc = q.extra.get('group_count')
    gc = np.asarray(gc).ravel() if gc is not None else None
    w = np.bincount(g[g >= 0], q.vote_w[g >= 0], minlength=G0)
    score = {int(i): (float(gc[i]) if gc is not None and i < len(gc) else float(w[i])) for i in ids}
    keep = sorted(score, key=lambda i: -score[i])[:k]
    b = q.extra.get('best_group')
    b = int(b) if b is not None and int(b) >= 0 else None
    if b is not None and b in score and b not in keep:
        keep = keep[:k - 1] + [b]
    remap = -np.ones(G0, int)
    remap[keep] = np.arange(len(keep))
    q.vote_group = np.where(g >= 0, remap[np.maximum(g, 0)], -1)
    for key, v in list(q.extra.items()):
        if key.startswith('group_') and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) >= G0:
            q.extra[key] = v[keep]
    if b is not None:
        q.extra['best_group'] = int(remap[b]) if b < G0 else -1
    q.extra['groups_total'] = len(ids)
    return q


def groups_of(q: Query) -> list[dict]:
    """Selected vote groups: id, members, summed weight, weighted centre (position, heading), largest first."""
    if q.vote_t is None or q.vote_group is None:
        return []
    out = []
    for g in np.unique(q.vote_group[q.vote_group >= 0]):
        sel = q.vote_group == g
        w = q.vote_w[sel]
        ws = w / max(w.sum(), 1e-12)
        c = dict(id=int(g), members=int(sel.sum()), weight=float(w.sum()), t=(q.vote_t[sel] * ws[:, None]).sum(0))
        if q.vote_yaw is not None:
            c['yaw'] = float(np.arctan2((np.sin(q.vote_yaw[sel]) * ws).sum(), (np.cos(q.vote_yaw[sel]) * ws).sum()))
        out.append(c)
    gc = q.extra.get('group_count')
    if gc is not None:
        for c in out:
            if c['id'] < len(np.ravel(gc)):
                c['count'] = int(np.ravel(gc)[c['id']])
    return sorted(out, key=lambda c: -c['weight'])


def vote_bins(q: Query, cell: float, angle_deg: float = 10.0):
    """Votes summed in pose bins (the picture of the method): centre (B, d or 3), weight (B,), group (B,).

    With headings: bins in (x, y, heading), centre (x, y, heading). Without: bins in position.
    The group of a bin is the group of most of its members (-1 = none)."""
    if q.vote_t is None:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    if q.vote_yaw is not None:
        a = math.radians(angle_deg)
        key = np.c_[np.floor(q.vote_t[:, :2] / cell), np.floor(wrap(q.vote_yaw) / a)].astype(np.int64)
        coord = np.c_[q.vote_t[:, :2], wrap(q.vote_yaw)]
    else:
        key = np.floor(q.vote_t / cell).astype(np.int64)
        coord = q.vote_t
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    B = int(inv.max()) + 1
    w = np.bincount(inv, q.vote_w, B)
    cen = np.stack([np.bincount(inv, coord[:, j] * q.vote_w, B) / np.maximum(w, 1e-12)
                    for j in range(coord.shape[1])], 1)
    grp = np.full(B, -1)
    g = q.vote_group
    if (g >= 0).any():
        sel = g >= 0
        gw = pd.DataFrame(dict(b=inv[sel], g=g[sel], w=q.vote_w[sel])).groupby(['b', 'g'])['w'].sum().reset_index()
        gw = gw.sort_values('w').drop_duplicates('b', keep='last')
        grp[gw['b'].to_numpy()] = gw['g'].to_numpy()
    return cen, w, grp


def default_cell(q: Query, m: DemoMap | None) -> float:
    c = q.extra.get('vote_cell')
    if c is not None and np.isfinite(float(c)) and float(c) > 0:
        return float(c)
    if m is not None:          # a round number near 1/150 of the map size
        raw = m.size / 150
        p = 10 ** math.floor(math.log10(raw))
        return float(min((v * p for v in (1, 2, 2.5, 5, 10)), key=lambda v: abs(math.log(v / raw))))
    return 1.0


# ---- results and selection --------------------------------------------------------------------------
def load_results(demo_dir: Path, variant: str) -> pd.DataFrame | None:
    p = demo_dir / 'results' / f'{variant}.csv'
    if p.exists():
        df = pd.read_csv(p, dtype={'query': str})
    else:                       # one file per part: <variant>__tune.csv, <variant>__report.csv
        parts = sorted((demo_dir / 'results').glob(f'{variant}__*.csv'))
        if not parts:
            return None
        df = pd.concat([pd.read_csv(f, dtype={'query': str}) for f in parts], ignore_index=True)
    for c in ('in_map', 'answered', 'found', 'wrong'):
        if c in df:
            df[c] = df[c].astype(str).str.lower().isin(['true', '1', '1.0', 'yes'])
    return df


def outcome(row: dict | None, q: Query | None = None) -> str:
    """found | wrong | missed (in map, no answer) | rejected (not in map, no answer) | unknown."""
    if row is not None and 'found' in row:
        if row.get('found'):
            return 'found'
        if row.get('wrong'):
            return 'wrong'
        if row.get('in_map', True):
            return 'missed'
        return 'rejected'
    if q is not None:
        if not q.accepted:
            return 'missed' if q.truth is not None else 'rejected'
        if q.truth is None:
            return 'wrong'
        return 'unknown'
    return 'unknown'


def match_debug(df: pd.DataFrame, stems: list[str]) -> list:
    """Debug file stem of every results row (None if none): the stem equals ``query``, or ``query`` with
    '/' written as '__', optionally followed by '__map<map>' or '__<map>' when the results have a ``map``
    column."""
    have = set(stems)
    out = []
    for r in df.to_dict('records'):
        q = str(r['query'])
        cands = [q, q.replace('/', '__')]
        if 'map' in r and r['map'] is not None and str(r['map']) != 'nan':
            mp = str(r['map'])
            mp = mp[:-2] if mp.endswith('.0') else mp
            cands += [f'{c}__map{mp}' for c in cands[:2]] + [f'{c}__map_{mp}' for c in cands[:2]] + \
                [f'{c}__{mp}' for c in cands[:2]]
        out.append(next((c for c in cands if c in have), None))
    return out


def rows_of(df: pd.DataFrame | None) -> dict:
    """Results rows by debug file stem (``match_debug``)."""
    if df is None:
        return {}
    if 'debug' not in df:
        return {str(r['query']): r for r in df.to_dict('records')}
    return {r['debug']: r for r in df.to_dict('records') if isinstance(r['debug'], str)}


def select_queries(demo_dir: Path, variant: str, only: str = 'all', max_n: int = 0,
                   names: list[str] | None = None) -> tuple[list[Path], pd.DataFrame | None]:
    """Debug files of a variant, in the order of the results file; ``only`` = failures | successes | all.
    With ``max_n``, a spread over the outcomes: successes and failures alternate."""
    files = {p.stem: p for p in sorted((demo_dir / 'debug' / variant).glob('*.npz'))}
    df = load_results(demo_dir, variant)
    if df is not None:
        df['debug'] = match_debug(df, list(files))
    rows = rows_of(df)
    keys = list(files) if df is None else [k for k in df['debug'] if isinstance(k, str)] + [k for k in files if k not in rows]
    if names:
        keys = [k for k in names if k in files]
    out = {k: outcome(rows.get(k)) for k in keys}
    if only == 'failures':
        keys = [k for k in keys if out[k] in ('wrong', 'missed')]
    elif only == 'successes':
        keys = [k for k in keys if out[k] in ('found', 'rejected')]
    if max_n and len(keys) > max_n:
        if only == 'all':      # keep a mix: interleave the outcome classes
            by = {}
            for k in keys:
                by.setdefault(out[k], []).append(k)
            mix = []
            while len(mix) < max_n:
                for c in ('found', 'wrong', 'missed', 'rejected', 'unknown'):
                    if by.get(c) and len(mix) < max_n:
                        mix.append(by[c].pop(0))
            keys = [k for k in keys if k in set(mix)]
        else:
            keys = keys[:max_n]
    return [files[k] for k in keys], df


# ---- images -----------------------------------------------------------------------------------------
def read_image(path: Path) -> np.ndarray | None:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, 2)
    if img.shape[2] == 4:
        img = img[..., :3]
    return img[..., ::-1].copy()      # RGB


def mosaic(paths: list[Path], height: int | None = None, max_width: int = 2400):
    """Images side by side at one height. Returns the RGB mosaic and per image (x offset, scale)."""
    import cv2
    imgs = [read_image(p) for p in paths]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return None, []
    h = height or min(max(i.shape[0] for i in imgs), 900)
    parts, place, x0 = [], [], 0
    for i in imgs:
        s = h / i.shape[0]
        parts.append(cv2.resize(i, (max(1, round(i.shape[1] * s)), h), interpolation=cv2.INTER_AREA))
        place.append((x0, s))
        x0 += parts[-1].shape[1]
    out = np.concatenate(parts, 1)
    if out.shape[1] > max_width:
        f = max_width / out.shape[1]
        out = cv2.resize(out, (max_width, max(1, round(out.shape[0] * f))), interpolation=cv2.INTER_AREA)
        place = [(x * f, s * f) for x, s in place]
    return out, place


def bg_crop(img: np.ndarray, extent, win, out_w: int, out_h: int, fill=255) -> np.ndarray:
    """The window ``win`` (xmin, xmax, ymin, ymax, map units) of a background image covering ``extent``,
    resampled to out_w x out_h pixels (north up); outside the image: ``fill``."""
    import cv2
    e = np.asarray(extent, float)
    H, W = img.shape[:2]
    ku, kv = W / (e[1] - e[0]), H / (e[3] - e[2])
    u0, u1 = (win[0] - e[0]) * ku, (win[1] - e[0]) * ku
    v0, v1 = (e[3] - win[3]) * kv, (e[3] - win[2]) * kv
    M = np.array([[(u1 - u0) / out_w, 0, u0], [0, (v1 - v0) / out_h, v0]], np.float64)
    return cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(fill, fill, fill))


def landmark_pixels(q: Query, place) -> tuple[np.ndarray, np.ndarray]:
    """Pixel positions (N, 2) of the query landmarks in the mosaic and a visibility mask."""
    N = len(q.q_x)
    if q.landmark_uv is None or not place:
        return np.full((N, 2), np.nan), np.zeros(N, bool)
    uv = np.asarray(q.landmark_uv, float).reshape(N, 2)
    cam = np.zeros(N, int) if q.landmark_cam is None else np.asarray(q.landmark_cam, int).ravel()
    ok = np.isfinite(uv).all(1) & (cam >= 0) & (cam < len(place))
    out = np.full((N, 2), np.nan)
    for c, (x0, s) in enumerate(place):
        sel = ok & (cam == c)
        out[sel] = uv[sel] * s + [x0, 0]
    return out, ok
