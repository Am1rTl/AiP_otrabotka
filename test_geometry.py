import math
import unittest

from geometry import (
    Ball,
    DimensionMismatchError,
    InvalidCoordinateError,
    InvalidToleranceError,
    Point,
    UnsupportedOperationError,
    Vector,
)


class GeometryTests(unittest.TestCase):
    def test_vector_arithmetic_and_anchor(self):
        start = Point(1, 2, 3)
        first = Vector(start, 3, 4, 0)
        second = Vector(Point(9, 9, 9), -4, 3, 0)
        self.assertEqual(first.end, Point(4, 6, 3))
        self.assertEqual(abs(first), 5)
        self.assertEqual((first + second).components, (-1, 7, 0))
        self.assertEqual((first - second).components, (7, 1, 0))
        self.assertEqual((first + second).start, start)
        self.assertEqual((2 * first).components, (6, 8, 0))
        self.assertEqual((first * second), 0)
        self.assertEqual(first @ second, 0)

    def test_vector_relations_in_three_and_four_dimensions(self):
        start = Point(0, 0, 0)
        self.assertTrue(Vector(start, 3, 4, 0).is_collinear(Vector(start, -6, -8, 0)))
        self.assertTrue(Vector(start, 3, 4, 0).is_perpendicular(Vector(start, -4, 3, 0)))
        self.assertFalse(Vector(start, 3, 4, 0).is_collinear(Vector(start, 3, 0, 4)))
        four = Point(0, 0, 0, 0)
        self.assertTrue(Vector(four, 0, 0, 0, 0).is_collinear(Vector(four, 1, 2, 3, 4)))
        self.assertTrue(Vector(four, 1, 0, 0, 0).is_perpendicular(Vector(four, 0, 1, 2, 3)))
        self.assertEqual(Vector(start, 3, 4, 0), Vector(Point(5, 6, 7), 3, 4, 0))

    def test_known_ball_formulas_and_membership(self):
        center = Point(1, 2, 3)
        ball = Ball(center, 3, 4, 0)
        self.assertEqual(ball.center, center)
        self.assertEqual(ball.radius, 5)
        self.assertAlmostEqual(ball.surface_area(), 100 * math.pi)
        self.assertAlmostEqual(ball.volume(), 500 * math.pi / 3)
        self.assertTrue(Point(2, 3, 4) in ball)
        self.assertTrue(ball.on_sphere(Point(6, 2, 3)))
        self.assertFalse(Point(7, 2, 3) in ball)
        self.assertFalse(ball.on_sphere(Point(2, 3, 4)))

    def test_ball_scales_and_zero_ball_is_degenerate(self):
        ball = Ball(Point(0, 0), 3, 4)
        scaled = -2 * ball
        self.assertIsInstance(scaled, Ball)
        self.assertEqual(scaled.center, ball.center)
        self.assertEqual(scaled.radius, 10)
        self.assertAlmostEqual(ball.volume(), 25 * math.pi)
        self.assertAlmostEqual(ball.surface_area(), 10 * math.pi)
        zero = ball * 0
        self.assertEqual(zero.radius, 0)
        self.assertEqual(zero.volume(), 0)
        self.assertEqual(zero.surface_area(), 0)

    def test_dimension_and_input_errors(self):
        with self.assertRaises(InvalidCoordinateError):
            Point(1, math.nan)
        with self.assertRaises(InvalidCoordinateError):
            Point()
        with self.assertRaises(DimensionMismatchError):
            Vector(Point(0, 0), 1, 2, 3)
        with self.assertRaises(DimensionMismatchError):
            Vector(Point(0, 0), 1, 2) + Vector(Point(0), 1)
        with self.assertRaises(DimensionMismatchError):
            Ball(Point(0, 0), 1, 0).contains_point(Point(0, 0, 0))
        with self.assertRaises(InvalidToleranceError):
            Ball(Point(0, 0), 1, 0).on_sphere(Point(1, 0), tolerance=-1)

    def test_ball_rejects_vector_arithmetic_from_both_sides(self):
        start = Point(0, 0, 0)
        ball = Ball(start, 3, 4, 0)
        vector = Vector(start, 1, 2, 3)
        operations = (
            lambda: ball + vector,
            lambda: vector + ball,
            lambda: ball - vector,
            lambda: vector - ball,
            lambda: ball * vector,
            lambda: vector * ball,
            lambda: ball @ vector,
            lambda: vector @ ball,
            lambda: abs(ball),
            lambda: ball / 2,
        )
        for operation in operations:
            with self.subTest(operation=operation):
                with self.assertRaises(UnsupportedOperationError):
                    operation()


if __name__ == "__main__":
    unittest.main()
