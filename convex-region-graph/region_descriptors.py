"""Intrinsic descriptors for a uniform-area distribution over a convex region.

Lengths are metres, areas m². Clearance includes the workspace boundary as
C_obs. Mean clearance uses deterministic area-weighted triangle quadrature,
not distance to the artificial convex-region boundaries.
"""
import math
import numpy as np


def _ccw_shifted_polygon(poly):
    if len(poly) < 3:
        raise ValueError('Region must have at least three vertices')
    ox, oy = float(poly[0][0]), float(poly[0][1])
    p = [(float(x) - ox, float(y) - oy) for x, y in poly]
    area2 = sum(x * v - u * y for (x, y), (u, v) in zip(p, p[1:] + p[:1]))
    if abs(area2) < 1e-14:
        raise ValueError('Region must have positive area')
    if area2 < 0:
        p = p[::-1]
    return p


def _polygon_halfplanes(p):
    """Return unit outward normals (ax, ay) and offsets b for ax*x + ay*y <= b."""
    planes = []
    for (x1, y1), (x2, y2) in zip(p, p[1:] + p[:1]):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 1e-14:
            continue
        ax, ay = dy / length, -dx / length
        b = ax * x1 + ay * y1
        planes.append((ax, ay, b))
    if len(planes) < 3:
        raise ValueError('Region must have at least three non-degenerate edges')
    return planes


def _clip_convex_polygon(poly, ax, ay, rhs):
    """Clip a convex polygon to half-plane ax*x + ay*y <= rhs."""
    if not poly:
        return []
    out = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        d1 = ax * x1 + ay * y1 - rhs
        d2 = ax * x2 + ay * y2 - rhs
        in1, in2 = d1 <= 1e-12, d2 <= 1e-12
        if in1 and in2:
            out.append((x2, y2))
        elif in1 and not in2:
            t = d1 / (d1 - d2)
            out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        elif not in1 and in2:
            t = d1 / (d1 - d2)
            out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
            out.append((x2, y2))
    return out


def _maximum_inscribed_circle_shifted(p, planes):
    xs = [pt[0] for pt in p]
    ys = [pt[1] for pt in p]
    hi = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.5 + 1e-9
    lo = 0.0
    best_poly = p
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        clipped = p
        for ax, ay, b in planes:
            clipped = _clip_convex_polygon(clipped, ax, ay, b - mid)
            if len(clipped) < 3:
                break
        if len(clipped) >= 3:
            lo = mid
            best_poly = clipped
        else:
            hi = mid
    cx = sum(pt[0] for pt in best_poly) / len(best_poly)
    cy = sum(pt[1] for pt in best_poly) / len(best_poly)
    # Clamp radius to exact minimum slack at center to avoid floating overshoot.
    r_exact = min(b - (ax * cx + ay * cy) for ax, ay, b in planes)
    return (cx, cy), max(lo, r_exact)


def maximum_inscribed_ball_radius(poly):
    """Exact maximum inscribed circle radius for a 2D convex polygon."""
    p = _ccw_shifted_polygon(poly)
    planes = _polygon_halfplanes(p)
    _, radius = _maximum_inscribed_circle_shifted(p, planes)
    return float(radius)


def maximum_inscribed_ellipsoid_axis_ratio(poly):
    """Axis ratio (a_max / a_min >= 1) of the maximum-area inscribed ellipse."""
    p = _ccw_shifted_polygon(poly)
    planes = _polygon_halfplanes(p)
    (cx, cy), r0 = _maximum_inscribed_circle_shifted(p, planes)
    if r0 <= 1e-14:
        raise ValueError('Degenerate region with zero inradius')

    A = np.array([(ax, ay) for ax, ay, _ in planes], dtype=float)
    b = np.array([rhs for _, _, rhs in planes], dtype=float)

    def eval_obj_grad(v, t):
        b00, b11, b01, dx, dy = v
        det = b00 * b11 - b01 * b01
        if b00 <= 0.0 or det <= 0.0:
            return None, None
        B = np.array([[b00, b01], [b01, b11]], dtype=float)
        Ba = A @ B
        norms = np.hypot(Ba[:, 0], Ba[:, 1])
        slacks = b - (A[:, 0] * dx + A[:, 1] * dy) - norms
        if np.any(slacks <= 0.0):
            return None, None
        obj = -t * math.log(det) - float(np.sum(np.log(slacks)))
        inv_det = 1.0 / det
        grad = np.empty(5, dtype=float)
        grad[0] = -t * b11 * inv_det
        grad[1] = -t * b00 * inv_det
        grad[2] = t * 2.0 * b01 * inv_det
        inv_s = 1.0 / slacks
        inv_sn = inv_s / np.maximum(norms, 1e-15)
        grad[0] += float(np.sum(inv_sn * Ba[:, 0] * A[:, 0]))
        grad[1] += float(np.sum(inv_sn * Ba[:, 1] * A[:, 1]))
        grad[2] += float(np.sum(inv_sn * (Ba[:, 0] * A[:, 1] + Ba[:, 1] * A[:, 0])))
        grad[3] = float(np.sum(inv_s * A[:, 0]))
        grad[4] = float(np.sum(inv_s * A[:, 1]))
        return obj, grad

    v = np.array([0.5 * r0, 0.5 * r0, 0.0, cx, cy], dtype=float)
    for t in (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0):
        eps = 1e-6 * max(1.0, r0)
        for _ in range(25):
            obj, grad = eval_obj_grad(v, t)
            if obj is None:
                break
            H = np.empty((5, 5), dtype=float)
            for j in range(5):
                step = np.zeros(5, dtype=float)
                step[j] = eps
                _, gp = eval_obj_grad(v + step, t)
                _, gm = eval_obj_grad(v - step, t)
                if gp is None or gm is None:
                    H[:, j] = 0.0
                    H[j, j] = 1.0
                else:
                    H[:, j] = (gp - gm) / (2.0 * eps)
            H = 0.5 * (H + H.T) + 1e-12 * np.eye(5)
            try:
                direction = -np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                direction = -grad
            if float(grad @ direction) >= 0.0:
                direction = -grad
            if float(np.linalg.norm(direction)) <= 1e-10 * max(1.0, r0):
                break
            alpha = 1.0
            accepted = False
            slope = float(grad @ direction)
            for _ in range(30):
                cand = v + alpha * direction
                cand_obj, _ = eval_obj_grad(cand, t)
                if cand_obj is not None and cand_obj <= obj + 1e-4 * alpha * slope:
                    v = cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

    b00, b11, b01 = v[0], v[1], v[2]
    tr = b00 + b11
    gap = math.hypot(b00 - b11, 2.0 * b01)
    l_max = 0.5 * (tr + gap)
    l_min = 0.5 * (tr - gap)
    return max(1.0, float(l_max / l_min))


def polygon_moments(poly):
    # Shift coordinates to avoid cancellation on maps far from the origin.
    ox, oy = poly[0]
    p = [(x - ox, y - oy) for x, y in poly]
    area2 = mx = my = xx = yy = xy = 0.0
    perimeter = 0.0
    for (x, y), (u, v) in zip(p, p[1:] + p[:1]):
        c = x * v - u * y
        area2 += c
        mx += (x + u) * c
        my += (y + v) * c
        xx += (x*x + x*u + u*u) * c
        yy += (y*y + y*v + v*v) * c
        xy += (2*x*y + x*v + u*y + 2*u*v) * c
        perimeter += math.hypot(u-x, v-y)
    if abs(area2) < 1e-14:
        raise ValueError('Region must have positive area')
    cx, cy = mx / (3*area2), my / (3*area2)
    vx, vy = xx/(6*area2)-cx*cx, yy/(6*area2)-cy*cy
    cov = xy/(12*area2)-cx*cy
    gap = math.hypot(vx-vy, 2*cov)
    low, high = (vx+vy-gap)/2, (vx+vy+gap)/2
    if low <= 0:
        raise ValueError('Degenerate region covariance')
    area = abs(area2)/2
    return {
        'area': area, 'perimeter': perimeter,
        'diameter': max(math.dist(a, b) for a in poly for b in poly),
        'aspect_ratio': high/low,
        'compactness': perimeter**2/(4*math.pi*area),
        'covariance_eigenvalues': [low, high],
        'maximum_inscribed_ball_radius': maximum_inscribed_ball_radius(poly),
        'maximum_inscribed_ellipsoid_axis_ratio': maximum_inscribed_ellipsoid_axis_ratio(poly),
    }


def triangle_samples(a, b, c, subdivisions=12):
    """Equal-area centroids of n² small triangles in a triangle."""
    def at(i, j):
        return (a[0] + (b[0]-a[0])*i/subdivisions + (c[0]-a[0])*j/subdivisions,
                a[1] + (b[1]-a[1])*i/subdivisions + (c[1]-a[1])*j/subdivisions)
    for i in range(subdivisions):
        for j in range(subdivisions-i):
            yield at(i+1/3, j+1/3)
            if i+j < subdivisions-1:
                yield at(i+2/3, j+2/3)


def enrich_graph(graph, geometry=None):
    # Local import avoids a module-level cycle with build_graph.
    from build_graph import point_clearance, polygon_area, shared_portal
    by_id = {}
    for vertex in graph['vertices']:
        poly = vertex['polygon']
        d = polygon_moments(poly)
        outgoing = [e for e in graph['directed_edges'] if e['source'] == vertex['id']]
        raw_portals = [shared_portal(poly, other['polygon'], 1e-9)
                       for other in graph['vertices'] if other['id'] != vertex['id']]
        raw_portals = [portal for portal in raw_portals if portal is not None]
        d['degree'] = len(raw_portals)
        d['safe_degree'] = len({e['target'] for e in outgoing})
        d['conductance'] = sum(math.dist(*portal) for portal in raw_portals)/d['perimeter']
        d['safe_conductance'] = sum(e['safe_portal_width'] for e in outgoing)/d['perimeter']
        d['mean_clearance'] = None
        d['centroid_clearance'] = None
        if geometry is not None:
            boundary, obstacles = geometry['boundary'], geometry['obstacles']
            d['centroid_clearance'] = point_clearance(vertex['centroid'], boundary, obstacles)
            integral = 0.0
            for i in range(1, len(poly)-1):
                tri = [poly[0], poly[i], poly[i+1]]
                area = polygon_area(tri)
                if area <= 1e-14:
                    continue
                values = [point_clearance(p, boundary, obstacles) for p in triangle_samples(*tri)]
                integral += area * sum(values)/len(values)
            d['mean_clearance'] = integral/d['area']
        vertex['descriptors'] = d
        by_id[vertex['id']] = d
    for edge in graph['directed_edges']:
        a, b = (by_id[edge[key]]['mean_clearance'] for key in ('source', 'target'))
        edge['traversability'] = None if a is None or b is None else edge['portal_width']*min(a, b)
        edge['safe_traversability'] = None if a is None or b is None else edge['safe_portal_width']*min(a, b)
    graph['descriptor_metadata'] = {
        'schema': 'intrinsic-region-descriptors/v1',
        'length_unit': 'm', 'area_unit': 'm^2',
        'covariance': 'uniform area, exact polygon moments; aspect ratio = lambda_max/lambda_min',
        'clearance_obstacles': 'obstacle polygons and workspace exterior; NOT region boundaries',
        'mean_clearance_method': 'area-weighted triangle quadrature, 12^2 samples per fan triangle',
        'missing_clearance': 'null when original map geometry is unavailable',
        'conductance': 'sum of all geometric shared-boundary portal widths / perimeter; safe_degree and safe_conductance use only traversable graph edges',
        'traversability': 'original portal width * min(mean clearances), units m^2; not a safety certificate',
    }
    if geometry is not None:
        boundary_area = polygon_area(geometry['boundary'])
        graph['map_metrics'] = {'boundary_area': boundary_area,
            'obstacle_area': sum(polygon_area(p) for p in geometry['obstacles'])}
        graph['map_metrics']['obstacle_area_ratio'] = graph['map_metrics']['obstacle_area']/boundary_area
    return graph
