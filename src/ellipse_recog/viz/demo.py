"""One rerun player for every demo (files of the agent rules, section "Files every demo writes").

``python -m ellipse_recog.viz.demo <demo_dir> --variant <name> [--only failures|successes] [--max N]
[--map <name>] [--queries q1 q2 ...] [--window auto|off|<half width>] [--follow auto|on|off] [--save out.rrd]``

Large maps: a 2D map much larger than a query (satellite mosaic) is shown in a window of fixed size that
moves with the query (``--window``; background crop and map landmarks logged per query); a large 3D map
(Boreas) is shifted per query so that the query sits at the origin of a fixed eye (``--follow``). The
view bounds never change between queries.

Views (one timeline step per query; colours as in the Boreas viewer ``viz/play.py``):

- map: 2D maps over their background image (plan, satellite mosaic), 3D maps in 3D. Map landmarks grey;
  query landmarks placed by the estimate, green when matched and red otherwise; the same landmarks
  placed by the truth in blue; matches as green lines; 2-sigma ellipses (2D) or ellipsoids (3D) for the
  query landmarks and their matched map landmarks; estimated pose orange, true pose blue.
- votes: every candidate pose of the query is one vote. The votes are summed in pose bins (x, y,
  heading when the debug file has ``vote_yaw``, else position); a sphere per bin, size = summed weight,
  colour = group (group of the answer orange, other selected groups in their own colours, votes outside
  every group grey). The heading is the vertical axis; pillars mark the answer (orange) and the truth
  (blue). The dense spot is the answer.
- vote zoom: the votes around the best group in coordinates relative to it (fixed window), so the
  view does not move between queries.
- sensor: the query image(s) side by side with the landmarks inside the image; without an image, the
  query landmarks in their own frame from above.
- errors, counts, time per query as scalars; votes per group as a bar chart; one status line per query.

Every 2D view has fixed bounds (image size, map extent, zoom window): nothing jumps between queries.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from . import demo_data as D
from .style import RR, group_rr, rgba

VOTE_LIGHT = (200, 200, 200)    # votes outside every group (opaque: the viewer draws alpha points dark)
LEVEL = dict(found='INFO', rejected='INFO', missed='WARN', wrong='ERROR', unknown='DEBUG')
HEADING_SHARE = 0.45       # height of the heading axis (one turn) as a share of the map size


def _jpeg(img: np.ndarray, quality=85) -> bytes:
    import cv2
    ok, buf = cv2.imencode('.jpg', np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def _image_size(paths):
    from PIL import Image
    sizes = []
    for p in paths:
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
        except OSError:
            pass
    return sizes


class View2D:
    """Map coordinates to the pixels of the map view: x to the right, y up (north up)."""

    def __init__(self, extent, width_px: float):
        self.e = np.asarray(extent, float)
        self.k = width_px / (self.e[1] - self.e[0])
        self.size = (width_px, (self.e[3] - self.e[2]) * self.k)

    def __call__(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        return np.c_[(xy[:, 0] - self.e[0]) * self.k, (self.e[3] - xy[:, 1]) * self.k]

    def vec(self, d):
        d = np.asarray(d, float).reshape(-1, 2)
        return np.c_[d[:, 0] * self.k, -d[:, 1] * self.k]


class Recorder:
    """Logs a demo folder to rerun. ``prepare`` once (static map, blueprint), then ``log_query`` per query."""

    def __init__(self, demo_dir: Path, variant: str, dmap: D.DemoMap | None, queries: list[D.Query], results=None,
                 cov_max: int = 120, zoom_cells: float = 6.0, bg_max_px: int = 4096, follow: str = 'auto',
                 window: str = 'auto', qmaps: dict | None = None):
        self.dir, self.variant, self.m, self.qs = demo_dir, variant, dmap, queries
        # queries against different maps (EuRoC: each query sequence in another sequence's map): the map is
        # logged per query, the map view is centred on the query and the vote space on the map's centre
        self.qmaps = qmaps if qmaps and len({id(m) for m in qmaps.values()}) > 1 else None
        self.vshift = np.zeros(2)
        if self.qmaps:
            follow = 'on' if (dmap is None or dmap.dim == 3) else follow
        self.rows = D.rows_of(results)
        self.cov_max, self.zoom_cells, self.bg_max_px = cov_max, zoom_cells, bg_max_px
        self.max_other = 6000            # vote bins outside every group drawn in the vote view (random subset)
        self.dim = dmap.dim if dmap is not None else (queries[0].dim if queries else 3)
        self.L = dmap.size if dmap is not None else 100.0
        if self.qmaps:
            self.L = max(m.size for m in self.qmaps.values())
        self.cell = D.default_cell(queries[0], dmap) if queries else 1.0
        self.hs = HEADING_SHARE * self.L / (2 * math.pi)
        self.has_yaw = any(q.vote_yaw is not None for q in queries)
        # 3D map much larger than a query: the map view follows the query (truth, else estimate)
        self.q_r = float(np.median([np.percentile(np.linalg.norm(q.q_x[:, :2], axis=1), 90) for q in queries
                                    if len(q.q_x)] or [1.0]))
        self.follow = self.dim == 3 and (follow == 'on' or (follow == 'auto' and self.L > 8 * self.q_r))
        # vote space: (x, y, heading) | (x, y) on the plane | 3D position
        self.vspace = 'heading' if self.has_yaw else ('plane' if self.dim == 2 else 'position')
        self.view = self.bg = self.bg_full = None
        self.window = None
        if self.dim == 2 and dmap is not None:     # 2D map much larger than a query: a window that moves with it
            s_med = float(np.median([q.truth.s for q in queries if q.truth is not None] or [1.0]))
            if window == 'auto':
                # one window for all queries: 1.2 x the 75th percentile (over queries) of the query reach
                reach = [np.percentile(np.linalg.norm(q.q_x[:, :2], axis=1), 95) for q in queries if len(q.q_x)]
                R = 1.2 * s_med * float(np.percentile(reach, 75)) if reach else self.q_r
                self.window = R if self.L > 10 * R else None
            elif window != 'off':
                self.window = float(window)
        if self.window:
            R = self.window
            self.view = View2D([-R, R, -R, R], 1600.0)
            if dmap.bg_image is not None:
                self.bg_full = D.read_image(dmap.bg_image)
        elif self.dim == 2 and dmap is not None:
            import cv2
            e = dmap.extent()
            img = D.read_image(dmap.bg_image) if dmap.bg_image is not None else None
            if img is not None:          # the view's pixels are those of the (reduced) background image
                f = min(1.0, bg_max_px / max(img.shape[:2]))
                W = max(1, round(img.shape[1] * f))
                H = max(1, round(W * (e[3] - e[2]) / (e[1] - e[0])))
                self.bg = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            else:
                W = 2000
            self.view = View2D(e, float(W))
        self.sensor_canvas = self._sensor_canvas()

    # ---- layout ---------------------------------------------------------------------------------------
    def _sensor_canvas(self):
        w = h = 0
        self.own_frame = False
        for q in self.qs:
            sizes = _image_size(q.images)
            if sizes:
                hh = min(max(s[1] for s in sizes), 900)
                ww = sum(s[0] * hh / s[1] for s in sizes)
                f = min(1.0, 2400 / ww)
                w, h = max(w, ww * f), max(h, hh * f)
        if w == 0:                   # no images: the query landmarks in their own frame
            self.own_frame = True
            r = max([np.abs(q.q_x[:, :2]).max() for q in self.qs if len(q.q_x)] or [1.0])
            self.own_r = 1.05 * r
            return (1000.0, 1000.0)
        return (float(round(w)), float(round(h)))

    def blueprint(self):
        import rerun.blueprint as rrb
        if self.dim == 2 and self.view is not None:
            W, H = self.view.size
            mapv = rrb.Spatial2DView(origin='map', name=f'map (±{self.window:.3g} around the query)' if self.window
                                     else 'map', visual_bounds=rrb.VisualBounds2D(
                x_range=[0, W], y_range=[0, H]), background=[255, 255, 255])
        else:
            lo, hi = self.m.box()
            c = (lo + hi) / 2
            if self.follow:              # around the query, following it from query to query
                # the entity `map` is moved per query so that the query centre is at the origin; the eye stays
                mapv = rrb.Spatial3DView(origin='/', contents=['+ /map/**'], name='map (centred on the query)',
                                         eye_controls=rrb.EyeControls3D(position=np.array([-0.9, -1.3, 0.9]) * self.q_r,
                                                                        look_target=[0, 0, 0], eye_up=[0, 0, 1]))
            else:
                mapv = rrb.Spatial3DView(origin='map', name='map', eye_controls=rrb.EyeControls3D(
                    position=c + np.array([-0.55, -0.8, 0.7]) * self.L, look_target=c, eye_up=[0, 0, 1]))
        votes, zoom = self.vote_views()
        W, H = self.sensor_canvas
        sensor = rrb.Spatial2DView(origin='sensor', name='query (own frame)' if self.own_frame else 'sensor',
                                   visual_bounds=rrb.VisualBounds2D(x_range=[0, W], y_range=[0, H]))
        metrics = rrb.Tabs(
            rrb.TimeSeriesView(origin='metrics/error', name='errors'),
            rrb.TimeSeriesView(origin='metrics/count', name='counts'),
            rrb.TimeSeriesView(origin='metrics/time', name='time'),
            rrb.BarChartView(origin='group_votes', name='votes per group'),
            rrb.TextDocumentView(origin='legend', name='legend'))
        return rrb.Blueprint(rrb.Horizontal(
            rrb.Vertical(mapv, sensor, row_shares=[3, 2]),
            rrb.Vertical(votes, rrb.Horizontal(zoom, metrics, column_shares=[1, 1]),
                         rrb.TextLogView(origin='status', name='status'), row_shares=[3, 2, 1]),
            column_shares=[1, 1]), collapse_panels=True)

    def vote_views(self):
        """The vote view (3D, whole map, fixed eye) and the zoom view (2D, fixed window)."""
        import rerun.blueprint as rrb
        e = self.m.extent() if self.m is not None else np.array([0, self.L, 0, self.L])
        c = np.array([(e[0] + e[1]) / 2, (e[2] + e[3]) / 2, self._vote_z_mid()])
        if self.qmaps:                   # the vote space of every query is centred on its map
            c[:2] = 0.0
        eye = np.array([-0.75, -1.05, 0.55]) if self.vspace == 'heading' else np.array([-0.25, -0.75, 1.1])
        votes = rrb.Spatial3DView(origin='votes', name='votes: one per candidate pose', eye_controls=rrb.EyeControls3D(
            position=c + eye * self.L, look_target=c, eye_up=[0, 0, 1]),
            background=[250, 250, 250])
        Z = self.zoom_cells * self.cell
        zoom = rrb.Spatial2DView(origin='zoom', name='votes near the best group',
                                 visual_bounds=rrb.VisualBounds2D(x_range=[-Z, Z], y_range=[-Z, Z]),
                                 background=[250, 250, 250])
        return votes, zoom

    @staticmethod
    def _centre(q: D.Query):
        p = q.truth if q.truth is not None else (q.est if q.accepted else None)
        return None if p is None else np.asarray(p.t, float)

    def _vote_z_mid(self):
        if self.vspace == 'heading':
            return math.pi * self.hs
        return float(np.mean(self.m.x[:, 2])) if self.vspace == 'position' and self.m is not None else 0.0

    # ---- static -------------------------------------------------------------------------------------
    def log_static(self):
        import rerun as rr
        m = self.m
        title = D.demo_title(self.dir, variant=self.variant) if self.dir is not None and Path(self.dir).is_dir() else ''
        rr.log('legend', rr.TextDocument((f'### {title} · {self.variant}\n\n' if title else '') + LEGEND,
                                         media_type=rr.MediaType.MARKDOWN), static=True)
        for path, col, name in (('metrics/error/te', RR['estimate'], 'translation error'),
                                ('metrics/error/re', (204, 121, 167), 'rotation error (deg)'),
                                ('metrics/count/count', RR['matched'], 'matched'),
                                ('metrics/count/n', RR['map'], 'query landmarks'),
                                ('metrics/time/time_ms', RR['truth'], 'time (ms; under load unless marked idle)')):
            rr.log(path, rr.SeriesPoints(colors=[col], names=[name], markers=['circle'], marker_sizes=[4]), static=True)
        if m is None:
            return
        if self.qmaps:
            self._log_votes_frame(static=True)
            return                       # the map and its floor in the vote space are logged per query
        if self.dim == 2:
            if self.window:
                pass                     # map and background are logged per query (window around the query)
            elif self.bg is not None:
                rr.log('map/background', rr.EncodedImage(contents=_jpeg(self.bg, 88), media_type='image/jpeg',
                                                         draw_order=-20), static=True)
            if not self.window:
                rr.log('map/landmarks', rr.Points2D(self.view(m.x), colors=[RR['map']], radii=rr.Radius.ui_points(2.0),
                                                    draw_order=5), static=True)
        else:
            rr.log('map/landmarks', rr.Points3D(m.x, colors=[RR['map']], radii=rr.Radius.ui_points(2.0)), static=True)
        self.log_static_votes()

    def _log_votes_frame(self, static=False):
        """Per-query maps: the map of the current query on the floor of the vote space (shifted to its centre),
        the heading axis at a fixed place."""
        import rerun as rr
        L = self.L
        if static:
            if self.vspace == 'heading':
                z = np.radians([0, 180, 360]) * self.hs
                rr.log('votes/heading_axis', rr.LineStrips3D([[[-L / 2, -L / 2, 0], [-L / 2, -L / 2, 2 * math.pi * self.hs]]],
                                                             colors=[[90, 90, 90]], radii=rr.Radius.ui_points(1.0)),
                       static=True)
                rr.log('votes/heading_ticks', rr.Points3D(np.c_[np.full(3, -L / 2), np.full(3, -L / 2), z],
                                                          labels=['heading −180°', 'heading 0°', 'heading +180°'],
                                                          show_labels=True, colors=[[90, 90, 90]],
                                                          radii=rr.Radius.ui_points(2.5)), static=True)
            return
        m = self.m
        x = m.x.copy()
        x[:, :2] -= self.vshift
        rr.log('votes/map', rr.Points3D(np.c_[x[:, :2], np.zeros(len(x))] if self.vspace != 'position' else x,
                                        colors=[(205, 205, 205)], radii=rr.Radius.ui_points(1.0)))

    def log_static_votes(self):
        """The vote space: the map on its floor, a heading axis; the zoom window's scale bar."""
        import rerun as rr
        m = self.m
        rr.log('votes/map', rr.Points3D(np.c_[m.x[:, :2], np.zeros(len(m.x))] if self.vspace != 'position' else m.x,
                                        colors=[(205, 205, 205)], radii=rr.Radius.ui_points(1.0)), static=True)
        if self.vspace == 'heading':
            e = m.extent()
            x0, y0 = e[0], e[2]
            ticks = np.array([0, 180, 360])
            z = (np.radians(ticks)) * self.hs
            rr.log('votes/heading_axis', rr.LineStrips3D([[[x0, y0, 0], [x0, y0, 2 * math.pi * self.hs]]],
                                                         colors=[[90, 90, 90]], radii=rr.Radius.ui_points(1.0)),
                   static=True)
            rr.log('votes/heading_ticks', rr.Points3D(np.c_[np.full(len(z), x0), np.full(len(z), y0), z],
                                                      labels=['heading −180°', 'heading 0°', 'heading +180°'],
                                                      show_labels=True, colors=[[90, 90, 90]],
                                                      radii=rr.Radius.ui_points(2.5)), static=True)
            rr.log('votes/floor', rr.LineStrips3D([[[e[0], e[2], 0], [e[1], e[2], 0], [e[1], e[3], 0], [e[0], e[3], 0],
                                                    [e[0], e[2], 0]]], colors=[[170, 170, 170]],
                                                  radii=rr.Radius.ui_points(1.0)), static=True)
        Z = self.zoom_cells * self.cell
        bar = 4 * self.cell
        rr.log('zoom/scale', rr.LineStrips2D([[[-0.9 * Z, -0.85 * Z], [-0.9 * Z + bar, -0.85 * Z]]], colors=[[60, 60, 60]],
                                             radii=rr.Radius.ui_points(2.0), labels=[f'{bar:g} map units'],
                                             show_labels=True), static=True)
        rr.log('zoom/cross', rr.LineStrips2D([[[-Z, 0], [Z, 0]], [[0, -Z], [0, Z]]], colors=[[215, 215, 215]],
                                             radii=rr.Radius.ui_points(0.7), draw_order=-5), static=True)

    # ---- per query ----------------------------------------------------------------------------------
    def _vote_xyz(self, t, yaw=None):
        t = np.atleast_2d(np.asarray(t, float)).copy()
        t[:, :2] -= self.vshift
        if self.vspace == 'heading':
            return np.c_[t[:, :2], (D.wrap(yaw) + math.pi) * self.hs]
        if self.vspace == 'plane':
            return np.c_[t[:, :2], np.zeros(len(t))]
        return t

    def log_query(self, i: int, q: D.Query):
        import rerun as rr
        rr.set_time('query', sequence=i)
        row = self.rows.get(q.name)
        outc = D.outcome(row, q)
        if self.qmaps:                   # this query's map: landmarks, and the vote space centred on it
            self.m = self.qmaps.get(q.name, self.m)
            lo, hi = self.m.box()
            self.vshift = (lo[:2] + hi[:2]) / 2
            if self.dim == 3:
                rr.log('map/landmarks', rr.Points3D(self.m.x, colors=[RR['map']], radii=rr.Radius.ui_points(2.0)))
            self._log_votes_frame()
        if self.follow:
            c = self._centre(q)
            if c is not None:
                rr.log('map', rr.Transform3D(translation=-c))
        if self.window:
            self._log_window(q)
        self._log_map(q)
        self._log_votes(q)
        self._log_sensor(q)
        # scalars and status
        vals = dict(te=None, re=None, count=q.count, n=q.n, time_ms=None)
        if row:
            for k in vals:
                v = row.get(k)
                if v is not None and np.isfinite(float(v)):
                    vals[k] = float(v)
        group = dict(te='error', re='error', count='count', n='count', time_ms='time')
        for k, v in vals.items():
            if v is None or (k in ('te', 're') and outc not in ('found', 'wrong')):
                continue
            rr.log(f'metrics/{group[k]}/{k}', rr.Scalars(float(v)))
        gs = D.groups_of(q)
        if gs:
            rr.log('group_votes', rr.BarChart(np.array([g['weight'] for g in gs])))
        else:
            rr.log('group_votes', rr.Clear(recursive=False))
        err = '' if vals['te'] is None or outc not in ('found', 'wrong') else f" | error {vals['te']:.2f} m {vals['re'] if vals['re'] is not None else float('nan'):.2f} deg"
        t_idle = D.idle_time(row)
        tm = '' if t_idle is None else f" | {t_idle:.1f} ms"
        part = f" [{row['part']}]" if row and 'part' in row else ''
        line = q.extra.get('accept_line')
        line = f', line {float(line):.0f}' if line is not None and np.isfinite(float(line)) and float(line) > 0 else ''
        mt = f'matched {q.count}/{q.n}{line}' if q.accepted else f'best group {q.count}/{q.n} matched{line}, rejected'
        text = f"{i + 1}/{len(self.qs)} {q.name}{part} | {outc.upper()}{err} | {mt}{tm} | {q.text}"
        rr.log('status', rr.TextLog(text, level=LEVEL.get(outc, 'INFO')))
        return text

    def _log_window(self, q: D.Query):
        """Moves the 2D map window to the query (truth, else estimate, else best group) and logs the
        background crop and the map landmarks inside it."""
        import rerun as rr
        c = self._centre(q)
        if c is None:
            b = q.best_group()
            gs = {g['id']: g for g in D.groups_of(q)}
            c = gs[b]['t'] if b is not None else (self.m.x.mean(0))
        R = self.window
        win = [c[0] - R, c[0] + R, c[1] - R, c[1] + R]
        W = self.view.size[0]
        self.view = View2D(win, W)
        if self.bg_full is not None:
            crop = D.bg_crop(self.bg_full, self.m.extent(), win, int(W), int(W))
            rr.log('map/background', rr.EncodedImage(contents=_jpeg(crop, 85), media_type='image/jpeg', draw_order=-20))
        x = self.m.x
        inside = (x[:, 0] >= win[0]) & (x[:, 0] <= win[1]) & (x[:, 1] >= win[2]) & (x[:, 1] <= win[3])
        rr.log('map/landmarks', rr.Points2D(self.view(x[inside]), colors=[RR['map']], radii=rr.Radius.ui_points(2.5),
                                            draw_order=5))

    def _clear(self, *paths):
        import rerun as rr
        for p in paths:
            rr.log(p, rr.Clear(recursive=False))

    def _log_frustum(self, q: D.Query):
        """3D maps: the query camera as a frustum with its image, placed by the estimate (else the truth),
        when the debug file has ``cam_K`` (3, 3) and ``T_q_cam`` (4, 4, camera pose in the query frame)."""
        import rerun as rr
        K, T = q.extra.get('cam_K'), q.extra.get('T_q_cam')
        place = q.est if q.accepted and q.est is not None else q.truth
        if K is None or T is None or place is None or not q.images:
            rr.log('map/camera', rr.Clear(recursive=True))
            return
        T = np.asarray(T, float)
        R = place.R @ T[:3, :3]
        t = place.s * place.R @ T[:3, 3] + place.t
        img = D.read_image(q.images[0])
        if img is None:
            rr.log('map/camera', rr.Clear(recursive=True))
            return
        f = min(1.0, 480 / img.shape[0])
        import cv2
        small = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
        Kf = np.asarray(K, float).copy()
        Kf[:2] *= f
        rr.log('map/camera', rr.Transform3D(translation=t, mat3x3=R))
        rr.log('map/camera/image', rr.Pinhole(image_from_camera=Kf, resolution=[small.shape[1], small.shape[0]],
                                              image_plane_distance=0.2 * max(self.q_r, 1e-3)
                                              ))
        rr.log('map/camera/image', rr.EncodedImage(contents=_jpeg(small, 80), media_type='image/jpeg'))

    def _log_map(self, q: D.Query):
        import rerun as rr
        m = self.m
        if self.dim == 3:
            self._log_frustum(q)
        matched = q.matched
        col = np.where(matched[:, None], [RR['matched']], [RR['unmatched']])
        pe = q.est.apply(q.q_x) if q.accepted and q.est is not None else None
        pt = q.truth.apply(q.q_x) if q.truth is not None else None
        twod = self.dim == 2
        P = rr.Points2D if twod else rr.Points3D
        view = self.view if twod else (lambda x: np.asarray(x, float))
        kw = (lambda o: dict(draw_order=o)) if twod else (lambda o: {})
        if pt is not None:
            rr.log('map/query_truth', P(view(pt), colors=[RR['truth']], radii=rr.Radius.ui_points(2.5), **kw(20)))
        else:
            self._clear('map/query_truth')
        if pe is not None:
            rr.log('map/query_estimate', P(view(pe), colors=col, radii=rr.Radius.ui_points(3.5), **kw(30)))
        else:
            self._clear('map/query_estimate')
        # matches
        L = rr.LineStrips2D if twod else rr.LineStrips3D
        if pe is not None and len(q.matches) and m is not None:
            a, b = view(pe[q.matches[:, 0]]), view(m.x[q.matches[:, 1]])
            rr.log('map/matches', L(np.stack([a, b], 1), colors=[rgba(RR['matched'], 200)], radii=rr.Radius.ui_points(1.2),
                                    **kw(15)))
        else:
            self._clear('map/matches')
        # poses: a dot and an arrow along the query x axis
        ar = 0.25 * self.window if self.window else (0.04 * self.L if twod or not self.follow else 0.25 * self.q_r)
        for name, pose in (('estimate', q.est if q.accepted else None), ('truth', q.truth)):
            path = f'map/pose/{name}'
            if pose is None:
                self._clear(path, path + '/dot')
                continue
            f = pose.forward
            if twod:
                o = view(pose.t[None])
                rr.log(path, rr.Arrows2D(origins=o, vectors=self.view.vec(f[:2] * ar), colors=[RR[name]],
                                         radii=rr.Radius.ui_points(3.0), draw_order=40))
                rr.log(path + '/dot', rr.Points2D(o, colors=[RR[name]], radii=rr.Radius.ui_points(7.0), draw_order=39))
            else:
                rr.log(path, rr.Arrows3D(origins=pose.t[None], vectors=(f * ar)[None], colors=[RR[name]],
                                         radii=0.06 * ar))
                rr.log(path + '/dot', rr.Points3D(pose.t[None], colors=[RR[name]], radii=rr.Radius.ui_points(8.0)))
        # covariances at 2 sigma: query landmarks (placed by the answer, else the truth) and their matched map landmarks
        place = q.est if q.accepted and q.est is not None else q.truth
        lim = 0.25 * self.q_r * (place.s if place is not None else 1.0)     # larger ellipsoids would hide the scene
        if q.q_cov is not None and place is not None:
            sel = D.cov_subset(q.q_cov, self.cov_max, lim / max(place.s, 1e-9),
                               np.argsort(np.linalg.norm(q.q_x, axis=1)))       # nearest landmarks first
            cq = place.cov(np.asarray(q.q_cov, float)[sel])
            xq = place.apply(q.q_x[sel])
            if twod:
                strips = [view(D.ellipse_polygon(x, c)) for x, c in zip(xq, cq)]
                rr.log('map/cov_query', rr.LineStrips2D(strips, colors=[rgba(RR['estimate'] if place is q.est else RR['truth'], 170)],
                                                        radii=rr.Radius.ui_points(0.8), draw_order=12))
            else:
                hs, qu = zip(*(D.ellipsoid_axes(c) for c in cq))
                rr.log('map/cov_query', rr.Ellipsoids3D(centers=xq, half_sizes=hs, quaternions=qu,
                                                        colors=[rgba(RR['estimate'] if place is q.est else RR['truth'], 90)],
                                                        fill_mode=rr.components.FillMode.MajorWireframe))
        else:
            self._clear('map/cov_query')
        if m is not None and m.cov is not None and len(q.matches):
            j = np.unique(q.matches[:, 1])
            j = j[D.cov_subset(m.cov[j], self.cov_max, lim)]
            if twod:
                strips = [view(D.ellipse_polygon(m.x[k], m.cov[k])) for k in j]
                rr.log('map/cov_map', rr.LineStrips2D(strips, colors=[rgba((90, 90, 90), 200)], radii=rr.Radius.ui_points(0.8),
                                                      draw_order=11))
            else:
                hs, qu = zip(*(D.ellipsoid_axes(m.cov[k]) for k in j))
                rr.log('map/cov_map', rr.Ellipsoids3D(centers=m.x[j], half_sizes=hs, quaternions=qu,
                                                      colors=[rgba((110, 110, 110), 80)], fill_mode=rr.components.FillMode.MajorWireframe))
        else:
            self._clear('map/cov_map')

    def _log_votes(self, q: D.Query):
        import rerun as rr
        if q.vote_t is None or not len(q.vote_t):
            self._clear('votes/bins', 'votes/groups', 'votes/answer', 'votes/truth', 'zoom/votes', 'zoom/answer',
                        'zoom/truth', 'zoom/group')
            return
        ans = q.answer_group()
        cen, w, grp = D.vote_bins(q, self.cell)
        if q.vote_yaw is not None:
            xyz = self._vote_xyz(cen[:, :2], cen[:, 2])
        elif self.vspace == 'heading':          # this query has no headings: mid height
            xyz = np.c_[cen[:, :2] - self.vshift, np.full(len(cen), math.pi * self.hs)]
        else:
            xyz = self._vote_xyz(cen)
        order = np.argsort(w)                      # large bins drawn last
        out = np.flatnonzero(grp[order] < 0)
        if len(out) > self.max_other:              # thin the bins outside every group (they hide the groups)
            drop = np.random.default_rng(0).choice(out, len(out) - self.max_other, replace=False)
            order = np.delete(order, drop)
        xyz, w, grp = xyz[order], w[order], grp[order]
        wmax = max(w.max(), 1e-12)
        r = np.where(grp >= 0, 3.0 + 13.0 * np.sqrt(w / wmax), 0.8 + 3.0 * np.sqrt(w / wmax))
        col = np.array([group_rr(g, ans) if g >= 0 else VOTE_LIGHT for g in grp], np.uint8)
        rr.log('votes/bins', rr.Points3D(xyz, colors=col, radii=rr.Radius.ui_points(r)))
        gs = D.groups_of(q)
        if gs:
            gt = np.array([g['t'] for g in gs])
            gy = np.array([g.get('yaw', 0.0) for g in gs])
            gx = self._vote_xyz(gt, gy)
            labels = [('answer' if g['id'] == ans else f'group {k + 1}') + f": {g['weight']:.0f} votes" +
                      (f", count {g['count']}" if 'count' in g else '') for k, g in enumerate(gs)]
            show = sorted(range(len(gs)), key=lambda k: (gs[k]['id'] != ans, k))[:3]     # the answer always labelled
            rr.log('votes/groups', rr.Points3D(gx[show], labels=[labels[k] for k in show], show_labels=True,
                                               colors=[group_rr(gs[k]['id'], ans) for k in show],
                                               radii=rr.Radius.ui_points(2.0)))
        else:
            self._clear('votes/groups')
        top = 2 * math.pi * self.hs if self.vspace == 'heading' else None
        for name, pose in (('answer', q.est if q.accepted else None), ('truth', q.truth)):
            if pose is None:
                rr.log(f'votes/{name}', rr.Clear(recursive=True))
                continue
            col_ = RR['estimate' if name == 'answer' else 'truth']
            if top is not None:
                x, y = pose.t[:2] - self.vshift
                z = (D.wrap(pose.heading) + math.pi) * self.hs
                rr.log(f'votes/{name}', rr.LineStrips3D([[[x, y, 0], [x, y, top]]], colors=[rgba(col_, 200)],
                                                        radii=rr.Radius.ui_points(2.0 if name == 'answer' else 1.4)))
                rr.log(f'votes/{name}/pose', rr.Points3D([[x, y, z]], colors=[col_], radii=rr.Radius.ui_points(5.0)))
            else:
                rr.log(f'votes/{name}/pose', rr.Points3D(self._vote_xyz(pose.t), colors=[col_],
                                                         radii=rr.Radius.ui_points(6.0)))
        # zoom: raw votes relative to the best group (x, y only), fixed window
        b = q.best_group()
        ref = None
        if b is not None:
            g = next(g_ for g_ in gs if g_['id'] == b)
            ref = g['t'][:2]
        elif q.truth is not None:
            ref = q.truth.t[:2]
        if ref is None:
            self._clear('zoom/votes', 'zoom/answer', 'zoom/truth')
            return
        Z = self.zoom_cells * self.cell
        d = q.vote_t[:, :2] - ref
        inside = np.flatnonzero(np.abs(d).max(1) <= Z)
        if len(inside) > 40000:
            inside = np.random.default_rng(0).choice(inside, 40000, replace=False)
        ww = q.vote_w[inside]
        rad = 1.0 + 3.5 * np.sqrt(ww / max(q.vote_w.max(), 1e-12))
        gg = q.vote_group[inside]
        colz = np.array([group_rr(g, ans) if g >= 0 else VOTE_LIGHT for g in gg], np.uint8)
        dz = d[inside]
        rr.log('zoom/votes', rr.Points2D(np.c_[dz[:, 0], -dz[:, 1]], colors=colz.reshape(-1, 3) if len(colz) else None,
                                         radii=rr.Radius.ui_points(rad), draw_order=10))
        for name, pose in (('answer', q.est if q.accepted else None), ('truth', q.truth)):
            if pose is None:
                self._clear(f'zoom/{name}')
                continue
            p = pose.t[:2] - ref
            f = pose.forward[:2]
            f = f / max(np.linalg.norm(f), 1e-12) * 2 * self.cell
            rr.log(f'zoom/{name}', rr.Arrows2D(origins=[[p[0], -p[1]]], vectors=[[f[0], -f[1]]],
                                               colors=[RR['estimate' if name == 'answer' else 'truth']],
                                               radii=rr.Radius.ui_points(2.5), draw_order=30))

    def _log_sensor(self, q: D.Query):
        import rerun as rr
        matched = q.matched
        col = np.where(matched[:, None], [RR['matched']], [RR['unmatched']])
        W, H = self.sensor_canvas
        if self.own_frame:
            k = W / (2 * self.own_r)
            uv = np.c_[W / 2 - q.q_x[:, 1] * k, H / 2 - q.q_x[:, 0] * k]
            rr.log('sensor/landmarks', rr.Points2D(uv, colors=col, radii=rr.Radius.ui_points(3.0), draw_order=30))
            rr.log('sensor/origin', rr.Arrows2D(origins=[[W / 2, H / 2]], vectors=[[0, -0.08 * H]], colors=[[40, 40, 40]],
                                                radii=rr.Radius.ui_points(2.0), draw_order=31))
            return
        img, place = D.mosaic(q.images, height=None, max_width=2400)
        if img is None:
            self._clear('sensor/image', 'sensor/landmarks')
            return
        # one canvas size for all queries: scale the mosaic into it (keeps the bounds fixed)
        f = min(W / img.shape[1], H / img.shape[0])
        if abs(f - 1) > 1e-3:
            import cv2
            img = cv2.resize(img, (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f))))
            place = [(x0 * f, s * f) for x0, s in place]
        rr.log('sensor/image', rr.EncodedImage(contents=_jpeg(img), media_type='image/jpeg', draw_order=-10))
        uv, ok = D.landmark_pixels(q, place)
        vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        if vis.any():
            rr.log('sensor/landmarks', rr.Points2D(uv[vis], colors=col[vis], radii=rr.Radius.ui_points(3.5),
                                                   draw_order=30))
        else:
            self._clear('sensor/landmarks')


LEGEND = """\
**Colours**

- grey: map landmarks
- green: query landmark with a match; red: without a match
- orange: estimate (pose, landmarks placed by it, group of the answer)
- blue: ground truth (pose, landmarks placed by it)
- other colours: the other selected vote groups; light grey: votes outside every group

**Votes.** Every candidate (a query tuple whose descriptor matches a map tuple) gives one pose from its
four landmark pairs; that pose is one vote. Votes are summed in pose bins (x, y, heading = vertical
axis); sphere size = summed vote weight. The largest bins become groups; each group gets one fit on
its pooled landmark pairs and one count; the dense spot is the answer.
"""


def main(argv=None):
    import rerun as rr

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('demo_dir', type=Path)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--only', choices=['all', 'failures', 'successes'], default='all')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--queries', nargs='*', help='only these query names, in this order')
    ap.add_argument('--map', help='map name (map_<name>.npz); default: the only map, or the one named in the variant')
    ap.add_argument('--cov-max', type=int, default=120, help='covariance ellipses per query (subset)')
    ap.add_argument('--window', default='auto', help='2D map: half width of a window that moves with the query '
                    '(map units), auto (when the map is much larger than a query) or off')
    ap.add_argument('--follow', choices=['auto', 'on', 'off'], default='auto',
                    help='3D map view follows the query (auto: when the map is much larger than a query)')
    ap.add_argument('--save', type=Path, help='write an .rrd file instead of spawning the viewer')
    ap.add_argument('--memory-limit', default='4GB')
    a = ap.parse_args(argv)

    files, df = D.select_queries(a.demo_dir, a.variant, a.only, a.max, a.queries)
    if not files:
        raise SystemExit(f'no debug files in {a.demo_dir / "debug" / a.variant} for --only {a.only}')
    qs = [D.load_query(f) for f in files]
    cache = {}
    per_q = {q.name: D.map_of_query(q, a.demo_dir, cache) for q in qs} if not a.map else {}
    per_q = {k: m for k, m in per_q.items() if m is not None}
    if per_q and len({id(m) for m in per_q.values()}) > 1 and next(iter(per_q.values())).dim == 2:
        # 2D maps with their own background (floor plans of several floors): one recording per map
        groups = {}
        for q in qs:
            m = per_q.get(q.name)
            groups.setdefault(id(m), (m, []))[1].append(q)
        for m, sub in groups.values():
            out = None if a.save is None else a.save.with_name(f'{a.save.stem}__{m.name}.rrd')
            _record(a, sub, m, None, df, out)
        return
    if per_q:                           # the map named by (or stored in) the debug files
        dmap = next(iter(per_q.values()))
    else:
        mp = D.find_map(a.demo_dir, a.variant, a.map)
        dmap = D.load_map(mp) if mp is not None else None
    qmaps = per_q if per_q and len({id(m) for m in per_q.values()}) > 1 else None   # 3D: the map logged per query
    _record(a, qs, dmap, qmaps, df, a.save)


def _record(a, qs, dmap, qmaps, df, save):
    import rerun as rr
    rec = Recorder(a.demo_dir, a.variant, dmap, qs, df, cov_max=a.cov_max, follow=a.follow, window=a.window,
                   qmaps=qmaps)
    bp = rec.blueprint()
    rr.init(f'ellipse_recog_{a.demo_dir.name}_{a.variant}', default_blueprint=bp, recording_id=None)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        rr.save(save, default_blueprint=bp)
    else:
        rr.spawn(memory_limit=a.memory_limit, default_blueprint=bp)
    rec.log_static()
    for i, q in enumerate(qs):
        print(rec.log_query(i, q), flush=True)
    if save:
        rr.disconnect()
        print(f'wrote {save} ({save.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
