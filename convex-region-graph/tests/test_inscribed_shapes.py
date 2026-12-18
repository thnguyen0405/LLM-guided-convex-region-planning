import math
import random
import unittest

from shapely.geometry import Polygon

from inscribed_shapes import inscribed_circle_radius, inscribed_ellipse_axes


class InscribedShapeTests(unittest.TestCase):
    def test_rectangle_rotation_translation_winding_and_collinear_vertex(self):
        rectangle = [(0, 0), (2, 0), (6, 0), (6, 1), (0, 1)]
        for angle in (0, .7):
            c, s = math.cos(angle), math.sin(angle)
            poly = [(c*x-s*y+500, s*x+c*y-300) for x, y in rectangle]
            for points in (poly, poly[::-1]):
                self.assertAlmostEqual(inscribed_circle_radius(points), .5)
                high, low = inscribed_ellipse_axes(points)
                self.assertAlmostEqual(high, 3, places=6)
                self.assertAlmostEqual(low, .5, places=6)

    def test_triangles_match_incircle_and_steiner_inellipse(self):
        rng = random.Random(3)
        for _ in range(40):
            points = [(rng.random()*5, rng.random()) for _ in range(3)]
            triangle = Polygon(points)
            if triangle.area < .02:
                continue
            self.assertAlmostEqual(inscribed_circle_radius(points), 2*triangle.area/triangle.length)
            high, low = inscribed_ellipse_axes(points)
            self.assertAlmostEqual(math.pi*high*low, math.pi*triangle.area/(3*math.sqrt(3)), places=7)
            z = [complex(*p) for p in points]
            center = sum(z)/3
            product = (z[0]*z[1]+z[1]*z[2]+z[2]*z[0])/3
            self.assertAlmostEqual(math.sqrt(high*high-low*low), abs((center**2-product)**.5), places=5)

    def test_regular_hexagon_is_a_circle(self):
        points = [(math.cos(i*math.pi/3), math.sin(i*math.pi/3)) for i in range(6)]
        high, low = inscribed_ellipse_axes(points)
        self.assertAlmostEqual(high/low, 1, places=6)
        self.assertAlmostEqual(high, math.sqrt(3)/2, places=6)


if __name__ == '__main__':
    unittest.main()
