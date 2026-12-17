"""Многомерные точки, векторы и шары."""

from __future__ import annotations

import math
from numbers import Real


class GeometryError(Exception):
    """Базовая ошибка геометрических объектов."""


class InvalidCoordinateError(GeometryError, ValueError):
    """Координата отсутствует, не является числом или не конечна."""


class DimensionMismatchError(GeometryError, ValueError):
    """Размерности объектов не совпадают."""


class InvalidOperandError(GeometryError, TypeError):
    """Тип операнда не подходит для операции."""


class UnsupportedOperationError(GeometryError, TypeError):
    """Операция запрещена для данного геометрического объекта."""


class InvalidToleranceError(GeometryError, ValueError):
    """Погрешность сравнения должна быть конечной и неотрицательной."""


def _finite_number(value: Real, *, coordinate: bool):
    error = InvalidCoordinateError if coordinate else InvalidOperandError
    if isinstance(value, bool) or not isinstance(value, Real):
        raise error("Ожидается вещественное число, не bool.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise error("Число нельзя представить конечным вещественным значением.") from exc
    if not math.isfinite(number):
        raise error("Число должно быть конечным.")
    return number


def _tolerance(value: Real):
    try:
        result = _finite_number(value, coordinate=False)
    except InvalidOperandError as exc:
        raise InvalidToleranceError("Погрешность должна быть конечным числом.") from exc
    if result < 0:
        raise InvalidToleranceError("Погрешность не может быть отрицательной.")
    return result


def _format_coordinates(values: tuple[float, ...]):
    return ", ".join(f"{value:g}" for value in values)


class Point:
    """Точка в пространстве произвольной положительной размерности."""

    def __init__(self, *coordinates: Real):
        if not coordinates:
            raise InvalidCoordinateError("У точки должна быть хотя бы одна координата.")
        self._coords = tuple(_finite_number(value, coordinate=True) for value in coordinates)

    @property
    def coordinates(self):
        return self._coords

    @property
    def dimension(self):
        return len(self._coords)

    def distance_to(self, other: Point):
        if type(other) is not Point:
            raise InvalidOperandError("Расстояние вычисляется между двумя точками.")
        if self.dimension != other.dimension:
            raise DimensionMismatchError("Размерности точек не совпадают.")
        return math.hypot(*(a - b for a, b in zip(self._coords, other._coords)))

    def __eq__(self, other: object):
        return type(other) is Point and self._coords == other.coordinates

    def __repr__(self):
        return f"Point({_format_coordinates(self._coords)})"

    def __str__(self):
        return repr(self)


class Vector(Point):
    """Вектор с началом start и компонентами в унаследованной точке.

    Векторные операции работают с компонентами. Результат сложения или
    вычитания начинается в начале левого операнда. Равенство не зависит от
    начала: векторы с одинаковыми компонентами считаются равными.
    """

    def __init__(self, start: Point, *components: Real):
        if type(start) is not Point:
            raise InvalidOperandError("Начало вектора должно быть точкой Point.")
        super().__init__(*components)
        if self.dimension != start.dimension:
            raise DimensionMismatchError("Размерности начала и вектора не совпадают.")
        self._start = start

    @property
    def start(self):
        return self._start

    @property
    def components(self):
        return self.coordinates

    @property
    def end(self):
        return Point(*(a + b for a, b in zip(self.start.coordinates, self.components)))

    def norm(self):
        return math.hypot(*self.components)

    def __abs__(self):
        return self.norm()

    def _check_vector(self, other: object):
        if type(other) is not Vector:
            raise InvalidOperandError("Ожидается вектор Vector; шар не является операндом векторной операции.")
        if self.dimension != other.dimension:
            raise DimensionMismatchError("Размерности векторов не совпадают.")
        return other

    def __add__(self, other: object):
        vector = self._check_vector(other)
        return Vector(self.start, *(a + b for a, b in zip(self.components, vector.components)))

    def __sub__(self, other: object):
        vector = self._check_vector(other)
        return Vector(self.start, *(a - b for a, b in zip(self.components, vector.components)))

    def dot(self, other: object):
        vector = self._check_vector(other)
        result = math.fsum(a * b for a, b in zip(self.components, vector.components))
        if not math.isfinite(result):
            raise InvalidOperandError("Скалярное произведение вышло за диапазон конечных чисел.")
        return result

    def __matmul__(self, other: object):
        return self.dot(other)

    def __mul__(self, other: object):
        if type(other) is Vector:
            return self.dot(other)
        factor = _finite_number(other, coordinate=False)
        return Vector(self.start, *(value * factor for value in self.components))

    def __rmul__(self, other: object):
        factor = _finite_number(other, coordinate=False)
        return Vector(self.start, *(value * factor for value in self.components))

    def is_collinear(self, other: object, *, tolerance: Real = 1e-10):
        """Проверка линейной зависимости векторов в любой размерности.

        Нулевой вектор считается коллинеарным любому вектору.
        """
        vector = self._check_vector(other)
        eps = _tolerance(tolerance)
        left_norm, right_norm = self.norm(), vector.norm()
        if left_norm == 0 or right_norm == 0:
            return True
        left = tuple(value / left_norm for value in self.components)
        right = tuple(value / right_norm for value in vector.components)
        # У коллинеарных векторов определитель для каждой пары координат равен нулю.
        return all(
            abs(left[i] * right[j] - left[j] * right[i]) <= eps
            for i in range(self.dimension)
            for j in range(i + 1, self.dimension)
        )

    def is_perpendicular(self, other: object, *, tolerance: Real = 1e-10):
        """Проверка ортогональности с учётом заданной погрешности."""
        vector = self._check_vector(other)
        eps = _tolerance(tolerance)
        left_norm, right_norm = self.norm(), vector.norm()
        if left_norm == 0 or right_norm == 0:
            return True
        unit_dot = math.fsum(
            (a / left_norm) * (b / right_norm)
            for a, b in zip(self.components, vector.components)
        )
        return abs(unit_dot) <= eps

    def __eq__(self, other: object):
        return type(other) is Vector and self.components == other.components

    def __repr__(self):
        return f"Vector(start={self.start!r}, components=({_format_coordinates(self.components)}))"


class Ball(Vector):
    """Замкнутый многомерный шар, построенный на радиус-векторе.

    Центр шара — начало унаследованного вектора; радиус — его норма.
    Из арифметических операций разрешено только умножение на число.
    """

    @property
    def center(self):
        return self.start

    @property
    def radius(self):
        return super().norm()

    def _check_point(self, point: object):
        if type(point) is not Point:
            raise InvalidOperandError("Для проверки принадлежности нужна точка Point.")
        if point.dimension != self.dimension:
            raise DimensionMismatchError("Размерности шара и точки не совпадают.")
        return point

    def contains_point(self, point: Point, *, tolerance: Real = 1e-10):
        checked = self._check_point(point)
        eps = _tolerance(tolerance)
        return self.center.distance_to(checked) <= self.radius + eps

    def on_sphere(self, point: Point, *, tolerance: Real = 1e-10):
        checked = self._check_point(point)
        eps = _tolerance(tolerance)
        return abs(self.center.distance_to(checked) - self.radius) <= eps

    def __contains__(self, point: object):
        return self.contains_point(point)

    def volume(self):
        """Расчёт объёма n-мерного шара по формуле pi^(n/2) * r^n / Gamma(n/2 + 1)."""
        radius = self.radius
        if radius == 0:
            return 0.0
        n = self.dimension
        exponent = n / 2 * math.log(math.pi) + n * math.log(radius) - math.lgamma(n / 2 + 1)
        try:
            return math.exp(exponent)
        except OverflowError as exc:
            raise GeometryError("Объём вышел за диапазон конечных чисел.") from exc

    def surface_area(self):
        """Расчёт площади границы n-мерного шара по формуле 2*pi^(n/2)*r^(n-1)/Gamma(n/2)."""
        radius = self.radius
        if radius == 0:
            return 0.0
        n = self.dimension
        exponent = (
            math.log(2)
            + n / 2 * math.log(math.pi)
            + (n - 1) * math.log(radius)
            - math.lgamma(n / 2)
        )
        try:
            return math.exp(exponent)
        except OverflowError as exc:
            raise GeometryError("Площадь вышла за диапазон конечных чисел.") from exc

    def __mul__(self, other: object):
        if isinstance(other, Vector):
            raise UnsupportedOperationError("Шар можно умножать только на число.")
        factor = _finite_number(other, coordinate=False)
        return Ball(self.center, *(value * factor for value in self.components))

    def __rmul__(self, other: object):
        return self * other

    def __add__(self, other: object):
        raise UnsupportedOperationError("Сложение шаров и векторов запрещено.")

    __radd__ = __add__

    def __sub__(self, other: object):
        raise UnsupportedOperationError("Вычитание шаров и векторов запрещено.")

    __rsub__ = __sub__

    def dot(self, other: object):
        raise UnsupportedOperationError("Скалярное произведение с шаром запрещено.")

    __rmatmul__ = dot

    def norm(self):
        raise UnsupportedOperationError("Для шара используйте свойство radius.")

    def distance_to(self, other: Point):
        raise UnsupportedOperationError("Расстояние измеряют между точками, а не от шара.")

    def is_collinear(self, other: object, *, tolerance: Real = 1e-10):
        raise UnsupportedOperationError("Коллинеарность не определена для шара.")

    def is_perpendicular(self, other: object, *, tolerance: Real = 1e-10):
        raise UnsupportedOperationError("Перпендикулярность не определена для шара.")

    def __truediv__(self, other: object):
        raise UnsupportedOperationError("Деление шара запрещено.")

    __rtruediv__ = __truediv__

    def __eq__(self, other: object):
        return type(other) is Ball and self.center == other.center and self.radius == other.radius

    def __repr__(self):
        return f"Ball(center={self.center!r}, radius_vector=({_format_coordinates(self.components)}))"
