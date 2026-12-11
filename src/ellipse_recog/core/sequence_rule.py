"""Decision by agreement of consecutive answers (option of 2026-12-11, LaMAria loop closure; off unless a runner uses it).

A query that belongs to a sequence (the keyframes of one run, in time order) has the odometry pose T_WS(t_i) of the
device in the run's own frame W and, from the engine, an answer A_i: the pose of the device in the map frame (the
first answer, with no threshold). The answer implies a correction of the odometry frame, C_i = A_i T_WS(t_i)^-1.
Two answers agree when the correction of the earlier one predicts the later one: with P = C_k T_WS(t_i), the
difference P^-1 A_i is within ``max_t`` (translation) and ``max_deg`` (rotation angle). A wrong place gives an
answer that the next answers do not repeat; a true loop gives the same correction several times in a row, up to the
odometry drift between them.

Rule: query i is accepted when its answer agrees with the answers of at least ``m`` of the ``K`` previous queries of
the sequence that have an answer slot (queries without an answer count as slots without agreement). Causal: only
earlier answers and the current one are used. Score for a sweep: the number of agreeing earlier answers.
"""
from __future__ import annotations

import numpy as np


def _inv(T: np.ndarray) -> np.ndarray:
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    out[..., :3, :3] = np.swapaxes(R, -1, -2)
    out[..., :3, 3] = -np.einsum('...ji,...j->...i', R, t)
    out[..., 3, 3] = 1.0
    return out


def agreement(answers: list, odometry: np.ndarray, K: int = 5, max_t: float = 0.5, max_deg: float = 2.0) -> np.ndarray:
    """Number of the K previous queries whose answer agrees with the answer of query i.

    answers: per query (time order) the answer pose A_i (4, 4) in the map frame, or None (no answer);
    odometry: (N, 4, 4) the odometry pose T_WS(t_i) of every query in the run's own frame."""
    n = len(answers)
    out = np.zeros(n, np.int64)
    C = [None if a is None else np.asarray(a, float) @ _inv(np.asarray(odometry[i], float)) for i, a in enumerate(answers)]
    cos_min = np.cos(np.radians(max_deg))
    for i in range(n):
        if C[i] is None:
            continue
        A = np.asarray(answers[i], float)
        for k in range(max(0, i - K), i):
            if C[k] is None:
                continue
            D = _inv(C[k] @ np.asarray(odometry[i], float)) @ A
            if np.linalg.norm(D[:3, 3]) <= max_t and (np.trace(D[:3, :3]) - 1.0) / 2.0 >= cos_min:
                out[i] += 1
    return out


def accept(agree: np.ndarray, m: int) -> np.ndarray:
    """Accepted queries: at least m agreeing earlier answers."""
    return np.asarray(agree) >= int(m)
