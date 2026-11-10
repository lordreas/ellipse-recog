"""Persistent synthetic cylinder/sphere forest and independent observations.

Random surface patches are shared by observations; no ground-truth identity is
used by matchers. Analytic normals are only for scene checks/visualization.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class Forest:
    trees: np.ndarray  # cx, cy, trunk radius, height, crown radius
    seed: int
    repeated: bool = False
    patch_size: float = .5

    @classmethod
    def create(cls, count=64, seed=1001, repeated=False):
        if count < 1:
            raise ValueError('count must be positive')
        rng = np.random.default_rng(seed)
        side = int(np.ceil(np.sqrt(count))) + 2
        cells = np.array([(i, j) for i in range(-side, side+1)
                          for j in range(-side, side+1)])
        cells = cells[np.lexsort((cells[:, 1], cells[:, 0], np.sum(cells*cells, axis=1)))][:count]
        centers = cells * 6.0 + rng.uniform(-1.0, 1.0, (count, 2))
        params = np.array([np.random.default_rng(np.random.SeedSequence([seed, i, 99])).random(3)
                           for i in range(count)])
        radius = .3+.3*params[:, 0]
        height = 3.+2.*params[:, 1]
        crown = 1.3+.7*params[:, 2]
        if repeated:
            centers = cells * 6.; radius[:] = .45; height[:] = 4.; crown[:] = 1.7
        return cls(np.column_stack((centers, radius, height, crown)), seed, repeated)

    def sample(self, points_per_tree=512, observation=0):
        if points_per_tree < 1:
            raise ValueError('points_per_tree must be positive')
        points, features, normals, owners = [], [], [], []
        for tree_id, (cx, cy, radius, height, crown) in enumerate(self.trees):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, tree_id, observation, 725]))
            accepted = []
            # Rejection removes cylinder/sphere surfaces hidden inside the other solid.
            while sum(len(p) for p in accepted) < points_per_tree:
                n = max(32, points_per_tree)
                trunk = rng.random(n) < (2*np.pi*radius*height)/(2*np.pi*radius*height+4*np.pi*crown*crown)
                u = rng.uniform(-np.pi, np.pi, n)
                z = rng.uniform(0, height, n)
                p = np.column_stack((radius*np.cos(u), radius*np.sin(u), z))
                normal = np.column_stack((np.cos(u), np.sin(u), np.zeros(n)))
                sphere_normal = rng.normal(size=(n, 3)); sphere_normal /= np.linalg.norm(sphere_normal, axis=1)[:, None]
                p[~trunk] = crown*sphere_normal[~trunk] + [0, 0, height]
                normal[~trunk] = sphere_normal[~trunk]
                visible = np.where(trunk, np.linalg.norm(p-[0, 0, height], axis=1) >= crown,
                                   (np.linalg.norm(p[:, :2], axis=1) >= radius) | (p[:, 2] >= height))
                accepted.append(np.column_stack((p[visible], normal[visible], trunk[visible])))
            raw = np.concatenate(accepted)[:points_per_tree]
            local, normal, trunk = raw[:, :3], raw[:, 3:6], raw[:, 6].astype(bool)
            # Persistent random surface texture in UV coordinates, independent of sampling.
            angle = np.arctan2(local[:, 1], local[:, 0]) + np.pi
            u = np.floor(angle*np.where(trunk, radius, crown)/self.patch_size).astype(np.uint64)
            v = np.floor(np.where(trunk, local[:, 2],
                         crown*np.arccos(np.clip((local[:, 2]-height)/crown, -1, 1)))/self.patch_size).astype(np.uint64)
            colors = []
            for channel in range(3):
                key = (u*np.uint64(73856093)) ^ (v*np.uint64(19349663)) ^ np.uint64(tree_id*83492791+self.seed*97+channel*2654435761)
                key ^= trunk.astype(np.uint64)*np.uint64(97531)
                key ^= key >> np.uint64(16); key *= np.uint64(0x45d9f3b)
                key ^= key >> np.uint64(16)
                colors.append((key & np.uint64(0xffffff)).astype(float)/0xffffff)
            points.append(local+[cx, cy, 0]); features.append(np.column_stack(colors))
            normals.append(normal); owners.extend([tree_id]*points_per_tree)
        return dict(x=np.concatenate(points), f=np.concatenate(features),
                    normals=np.concatenate(normals), tree=np.asarray(owners))


def forest_queries(world, cloud, count=20, absent=10, seed=2101, noise=.04,
                   feature_noise=.03, dropout=.1, resample=False, dimension=3,
                   radius=8., max_points=4096):
    """Random crops/poses; absent crops come from a different forest.

    2D is an explicit x/z projection, not an alleged 3D-invariant descriptor.
    Map and queries use the same projection before applying SE(2).
    """
    rng = np.random.default_rng(seed)
    negative_world = Forest.create(len(world.trees), seed+100000, world.repeated)
    per_tree = len(cloud['x'])//len(world.trees)
    positive_cloud = world.sample(per_tree, observation=seed) if resample else cloud
    negative_cloud = negative_world.sample(per_tree)
    trees = [cKDTree(c['x']) for c in (positive_cloud, negative_cloud)]
    out = []
    for i in range(count+absent):
        positive = i < count
        w, c, tree = (world, positive_cloud, trees[0]) if positive else (negative_world, negative_cloud, trees[1])
        owner = int(rng.integers(len(w.trees)))
        center = np.r_[w.trees[owner, :2]+rng.uniform(-1, 1, 2), rng.uniform(1.5, 3.5)]
        ids = np.asarray(tree.query_ball_point(center, radius), int)
        ids = ids[rng.random(len(ids)) >= dropout]
        if len(ids)>max_points: ids = rng.choice(ids, max_points, replace=False)
        x = c['x'][ids]; f = c['f'][ids]
        if dimension == 2:
            x = x[:, [0, 2]]; center = center[[0, 2]]
            a = rng.uniform(-np.pi, np.pi)
            r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        else:
            r = Rotation.random(random_state=rng).as_matrix()
        q = (x-center)@r + rng.normal(0, noise, x.shape)
        out.append(dict(x=q, f=np.clip(f+rng.normal(0, feature_noise, f.shape), 0, 1),
                        positive=positive, rotation=r, translation=center,
                        ids=ids if positive and not resample else np.full(len(ids), -1),
                        tree=owner, resampled=resample))
    return out
