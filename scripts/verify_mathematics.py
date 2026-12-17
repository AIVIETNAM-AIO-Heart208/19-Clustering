"""Check CDC equations and examples without running a clustering experiment."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import atan2, ceil, dist, factorial, fsum, hypot, isclose, nextafter, pi, tau
from pathlib import Path
from statistics import variance


def angular_dcm(angles):
    """Compute the normalized angular variance for a sequence in radians."""
    wrapped = (angle % tau for angle in angles)
    ordered = sorted(0.0 if angle == tau else angle for angle in wrapped)
    k = len(ordered)
    gaps = [b - a for a, b in zip(ordered, ordered[1:])]
    gaps.append(tau - ordered[-1] + ordered[0])
    assert isclose(fsum(gaps), tau)
    return k * fsum((gap - tau / k) ** 2 for gap in gaps) / ((k - 1) * tau**2)


def dot(a, b):
    """Return the inner product of two vectors."""
    return fsum(x * y for x, y in zip(a, b))


def cross(a, b):
    """Return the cross product of two three-dimensional vectors."""
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def subtract(a, b):
    """Return the vector from b to a."""
    return tuple(x - y for x, y in zip(a, b))


def check_angles():
    """Verify angular bounds, rotation with fixed directions and duplicate weights."""
    regular = (0, pi / 2, pi, 3 * pi / 2)
    assert abs(angular_dcm(regular)) < 1e-14
    assert abs(angular_dcm([angle + 35 * pi / 18 for angle in regular])) < 1e-14
    assert isclose(angular_dcm([0, pi / 12, pi / 6, pi / 4]), 25 / 36)
    assert isclose(angular_dcm([0] * 4), 1)
    assert isclose(angular_dcm([0, 0]), 1)
    assert isclose(angular_dcm([0, pi / 2]), 1 / 4)
    assert angular_dcm([-nextafter(0.0, 1.0), pi / 2]) == angular_dcm([0, pi / 2])
    assert all(0 <= angular_dcm([0, j * tau / 100, pi, 3 * pi / 2]) <= 1
               for j in range(101))


def tetrahedron_scores(direction):
    """Check origin containment and compute the paper, solid-angle and MATLAB scores."""
    fourth = tuple(x / hypot(*direction) for x in direction)
    points = [(1, 0, 0), (0, 1, 0), (0, 0, 1), fourth]
    edges = [subtract(point, fourth) for point in points[:3]]
    assert abs(dot(edges[0], cross(edges[1], edges[2]))) > 0
    weights = [-x for x in fourth] + [1]
    assert min(weights) > 0
    assert all(abs(fsum(w * x for w, x in zip(weights, column))) < 1e-14
               for column in zip(*points))

    areas, solid_angles, vertex_determinants = [], [], []
    for a, b, c in combinations(points, 3):
        u, v = subtract(b, a), subtract(c, a)
        gram = dot(u, u) * dot(v, v) - dot(u, v) ** 2
        area = gram**0.5 / factorial(2)
        assert isclose(area, hypot(*cross(u, v)) / 2, rel_tol=1e-14)
        areas.append(area)
        vertex_determinants.append(abs(dot(a, cross(b, c))))
        solid_angles.append(2 * atan2(vertex_determinants[-1],
                                      1 + dot(a, b) + dot(a, c) + dot(b, c)))
    sphere_area = 4 * pi
    assert len(areas) == 4 and isclose(fsum(solid_angles), sphere_area, rel_tol=1e-14)
    correction = (sphere_area - fsum(areas)) / 4
    scores = [4 * fsum((x - sphere_area / 4) ** 2 for x in values) / (3 * sphere_area**2)
              for values in ([a + correction for a in areas], solid_angles)]
    assert all(0 <= score <= 1 for score in scores)
    # For a square vertex matrix in 3D, sqrt(det(V V^T)) = abs(det(V)).
    # The MATLAB divisor Gamma(d - 1) is 1 in this example.
    return *scores, variance(vertex_determinants)


def check_graph():
    """Verify the sparse boundary example, equality, paths and a tie under rotation."""
    centers = [(-0.5, 0), (0.5, 0)]
    boundary = [(x + dx, dy) for x, _ in centers for dx in (-0.4, 0.4) for dy in (-1, 1)]
    radii = [min(dist(center, point) for point in boundary) for center in centers]
    assert all(isclose(r, 1.16**0.5) for r in radii)
    assert dist(*centers) < sum(radii)
    assert nextafter(3, 0) <= 1 + 2 and 3 <= 1 + 2 < nextafter(3, 4)
    centers = (0, 2, 4, 10)
    edges = {(a, b) for a, b in combinations(centers, 2) if abs(a - b) <= 2}
    assert edges == {(0, 2), (2, 4)}
    reached = {0}
    for _ in centers:
        reached |= {b for a, b in edges if a in reached}
    assert reached == {0, 2, 4}

    radii = {0: 1.3, 2: 1.1, 4: 1.0, 6: 1.2}
    edges = {(a, b) for a, b in combinations(radii, 2) if b - a <= radii[a] + radii[b]}
    assert edges == {(0, 2), (2, 4), (4, 6)}
    order = sorted(radii, key=radii.get, reverse=True)
    assert order == [0, 6, 2, 4]
    # The first two centers label disjoint pairs. Both bridge endpoints are
    # already labeled before their turns in the reference loop.
    left = {a for a in radii if abs(a - order[0]) <= radii[a] + radii[order[0]]}
    right = {a for a in radii if abs(a - order[1]) <= radii[a] + radii[order[1]]}
    assert left == {0, 2} and right == {4, 6}

    original = [(-1, 0), (1, 0)]
    rotated = [(-x, -y) for x, y in original]
    for points, expected in ((original, 0), (rotated, 1)):
        nearest = min(range(2), key=lambda i: (dist((0, 0), points[i]), points[i]))
        assert nearest == expected


def check_rank_and_euler():
    """Verify the examples for threshold membership and the planar boundary count."""
    distinct = [1, 2, 3, 4]
    cases = [
        (distinct, "0.60", (3, 2, 2)),
        ([1, 2, 2, 4], "0.50", (3, 2, 1)),
        ([2] * 4, "0.50", (4, 2, 0)),
        (distinct, "0.01", (1, 0, 0)),
        (distinct, "0.99", (4, 3, 3)),
        (distinct, "0.50", (3, 2, 1)),
    ]
    for ordered, ratio, expected in cases:
        target = len(ordered) * Fraction(ratio)
        m = target.numerator // target.denominator
        threshold_descending = ordered[::-1][len(ordered) - m - 1]
        threshold_matlab = ordered[ceil(target) - 1]
        counts = (sum(x <= threshold_descending for x in ordered), m,
                  sum(x < threshold_matlab for x in ordered))
        assert counts == expected

    for (v, e, f, c, h), boundary in [((3, 3, 1, 1, 0), 3),
                                      ((8, 16, 8, 1, 1), 8)]:
        assert v - e + f == c - h
        assert 2 * e - 3 * f == boundary == 2 * v - f - 2 * c + 2 * h


def check_ds1(path):
    """Check duplicate counts and label agreement on a local copy of the pinned DS1."""
    groups = {}
    for row in path.read_text(encoding="utf-8").splitlines():
        if row.strip():
            x, y, label = row.split()
            groups.setdefault((Fraction(x), Fraction(y)), []).append(label)
    multiplicity = Counter(map(len, groups.values()))
    assert sum(size * count for size, count in multiplicity.items()) == 999
    assert len(groups) == 974 and multiplicity == {1: 949, 2: 25}
    assert all(len(set(labels)) == 1 for labels in groups.values())
    assert 974 * Fraction("0.70") // 1 == 681
    print("DS1: 999 rows, 974 locations, 25 pairs, no conflicting labels.")


def check_origin_outside_hull():
    """Verify the first-octant 3D counterexample where the origin lies strictly outside the hull."""
    inv_sqrt3 = 1.0 / (3.0**0.5)
    points = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (inv_sqrt3, inv_sqrt3, inv_sqrt3)]
    # Exact barycentric weights of (0,0,0): w1=w2=w3=1/(3-sqrt(3)), w4=-sqrt(3)/(3-sqrt(3)) < 0
    denom = 3.0 - 3.0**0.5
    weights = [1.0 / denom, 1.0 / denom, 1.0 / denom, -(3.0**0.5) / denom]
    assert isclose(fsum(weights), 1.0, rel_tol=1e-14)
    assert weights[3] < -1.0  # strictly negative => origin is strictly outside the convex hull
    assert all(abs(fsum(w * x for w, x in zip(weights, col))) < 1e-14 for col in zip(*points))

    areas, solid_angles = [], []
    for a, b, c in combinations(points, 3):
        u, v = subtract(b, a), subtract(c, a)
        areas.append(hypot(*cross(u, v)) / 2.0)
        det_abc = abs(dot(a, cross(b, c)))
        solid_angles.append(2.0 * atan2(det_abc, 1.0 + dot(a, b) + dot(a, c) + dot(b, c)))
    sphere_area = 4.0 * pi
    # Front face covers pi/2; three back faces partition the exact same octant (sum = pi/2), total = pi.
    assert isclose(fsum(solid_angles), pi, rel_tol=1e-14)
    correction = (sphere_area - fsum(areas)) / 4.0
    flat_dcm = 4.0 * fsum((a + correction - sphere_area / 4.0) ** 2 for a in areas) / (3.0 * sphere_area**2)
    assert isclose(flat_dcm, 0.00128528, abs_tol=1e-8)
    return flat_dcm, fsum(solid_angles), weights[3]


def main():
    """Run the checks and print the recomputed solid-angle counterexample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds1", type=Path, help="optional local path to the official DS1.txt")
    args = parser.parse_args()
    check_angles()
    check_graph()
    check_rank_and_euler()
    out_dcm, out_omega, out_w4 = check_origin_outside_hull()
    first = tetrahedron_scores((-1, -1, -1))
    second = tetrahedron_scores((-1, -1, -12))
    expected_scores = [
        0.0005182744, 0.0277777778, 0.0446581987,
        0.0001998812, 0.0745257386, 0.2783531465,
    ]
    assert all(isclose(x, y, abs_tol=5e-11) for x, y in zip(first + second, expected_scores))
    assert first[0] > second[0] and first[1] < second[1]
    for coordinates, (flat, solid, matlab) in zip(
        ((-1, -1, -1), (-1, -1, -12)), (first, second)
    ):
        print(f"{coordinates}: flat DCM {flat:.10f}, solid-angle DCM {solid:.10f}, "
              f"MATLAB expression {matlab:.10f}")
    print(f"Origin outside hull (first octant): w4={out_w4:.6f}, sum(Omega)={out_omega:.6f} (pi), flat DCM={out_dcm:.8f}")
    if args.ds1 is not None:
        check_ds1(args.ds1)
    print("CDC mathematical checks passed.")


if __name__ == "__main__":
    main()
