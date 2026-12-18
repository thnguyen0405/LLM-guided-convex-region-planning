"""Exact inscribed circle and maximum-area inscribed ellipse of a convex polygon.

These supply r_in(R) for `spacious` and e(R) = a_max / a_min for `corridor`.
Covariance aspect ratio and mean clearance are different quantities.
"""
from itertools import combinations
import math

import numpy as np


def _halfplanes(poly):
    """Return unit outward normals A and offsets b with A x <= b inside poly."""
    points = np.asarray(poly, dtype=float)
    following = np.roll(points, -1, axis=0)
    area2 = np.sum(points[:, 0]*following[:, 1] - following[:, 0]*points[:, 1])
    if area2 < 0:
        points = points[::-1]
        following = np.roll(points, -1, axis=0)
    edge = following - points
    length = np.hypot(edge[:, 0], edge[:, 1])
    keep = length > 1e-12*length.max()
    points, edge, length = points[keep], edge[keep], length[keep]
    normals = np.column_stack((edge[:, 1], -edge[:, 0]))/length[:, None]
    return normals, np.sum(normals*points, axis=1)


def inscribed_circle_radius(poly):
    """Solve max r subject to a_i.x + r <= b_i by enumerating its vertices."""
    points = np.asarray(poly, dtype=float)
    origin = points.mean(axis=0)
    scale = float(np.ptp(points, axis=0).max())
    normals, offsets = _halfplanes((points-origin)/scale)
    system = np.column_stack((normals, np.ones(len(normals))))
    best = 0.0
    for triple in combinations(range(len(normals)), 3):
        matrix = system[list(triple)]
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        solution = np.linalg.solve(matrix, offsets[list(triple)])
        if solution[2] > best and np.all(system @ solution <= offsets + 1e-10):
            best = float(solution[2])
    if best <= 0:
        raise ValueError('Region must be convex with positive area')
    return best*scale


def inscribed_ellipse_axes(poly, gap=1e-10):
    """Return (a_max, a_min) of the maximum-area ellipse {B u + d : |u| <= 1}.

    Maximizes log det B subject to |B a_i| + a_i.d <= b_i with a log-barrier
    Newton method. The optimum is affine-equivariant, so the polygon is whitened
    first to keep thin regions well conditioned.
    """
    points = np.asarray(poly, dtype=float)
    origin = points.mean(axis=0)
    centered = points-origin
    values, vectors = np.linalg.eigh(centered.T @ centered/len(points))
    if values[0] <= 0:
        raise ValueError('Region must have positive area')
    unwhiten = vectors*np.sqrt(values)
    white = centered @ (vectors/np.sqrt(values))
    normals, offsets = _halfplanes(white)
    count = len(normals)

    # Variables: B = [[p, q], [q, s]], center d = (x, y).
    ax, ay = normals[:, 0], normals[:, 1]
    zero = np.zeros(count)
    slack_gradient = np.column_stack((zero, zero, zero, -ax, -ay))
    rows = np.stack((np.column_stack((ax, ay, zero, zero, zero)),
                     np.column_stack((zero, ax, ay, zero, zero))), axis=1)
    det_hessian = np.zeros((5, 5))
    det_hessian[0, 2] = det_hessian[2, 0] = 1.0
    det_hessian[1, 1] = -2.0
    cone_hessian = 2*(np.einsum('ni,nj->nij', slack_gradient, slack_gradient)
                      - np.einsum('nki,nkj->nij', rows, rows))

    def evaluate(z, weight):
        det = z[0]*z[2]-z[1]*z[1]
        slack = offsets + slack_gradient @ z
        image = rows @ z
        cone = slack*slack-np.sum(image*image, axis=1)
        if z[0] <= 0 or det <= 0 or np.any(slack <= 0) or np.any(cone <= 0):
            return None
        return (-weight*math.log(det)-float(np.sum(np.log(cone))), det, slack, image, cone)

    # The whitened polygon contains a small disc around its Chebyshev-like center.
    radius = inscribed_circle_radius(white)
    system = np.column_stack((normals, np.ones(count)))
    center = None
    for triple in combinations(range(count), 3):
        matrix = system[list(triple)]
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        solution = np.linalg.solve(matrix, offsets[list(triple)])
        if abs(solution[2]-radius) < 1e-8*radius and np.all(system @ solution <= offsets+1e-9):
            center = solution[:2]
            break
    if center is None:
        raise ValueError('Could not locate an interior point of the region')
    z = np.array([radius/2, 0.0, radius/2, center[0], center[1]])

    weight = 1.0
    while True:
        for _ in range(100):
            value, det, slack, image, cone = evaluate(z, weight)
            det_gradient = np.array([z[2], -2*z[1], z[0], 0.0, 0.0])
            cone_gradient = 2*(slack[:, None]*slack_gradient-np.einsum('nk,nki->ni', image, rows))
            scaled = cone_gradient/cone[:, None]
            gradient = -weight*det_gradient/det-scaled.sum(axis=0)
            hessian = (weight*(np.outer(det_gradient, det_gradient)/det**2-det_hessian/det)
                       + scaled.T @ scaled-np.sum(cone_hessian/cone[:, None, None], axis=0))
            step = np.linalg.solve(hessian, -gradient)
            decrement = float(-gradient @ step)
            if decrement < 1e-12:
                break
            size = 1.0
            while size > 1e-14:
                trial = evaluate(z+size*step, weight)
                if trial is not None and trial[0] <= value-0.25*size*decrement:
                    break
                size *= 0.5
            else:
                break  # Floating-point resolution reached.
            z = z+size*step
        if 2*count/weight < gap:
            break
        weight *= 10.0
    matrix = unwhiten @ np.array([[z[0], z[1]], [z[1], z[2]]])
    high, low = np.linalg.svd(matrix, compute_uv=False)
    return float(high), float(low)
