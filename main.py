from geometry import (
    Ball,
    DimensionMismatchError,
    InvalidCoordinateError,
    Point,
    UnsupportedOperationError,
    Vector,
)


def main():
    origin = Point(1, 2, 3)
    first = Vector(origin, 3, 4, 0)
    second = Vector(Point(0, 0, 0), -4, 3, 0)

    print("Точка и векторы:")
    print("  начало:", origin)
    print("  первый:", first, "конец:", first.end, "модуль:", abs(first))
    print("  второй:", second)
    print("  сумма:", first + second)
    print("  разность:", first - second)
    print("  умножение на 2:", 2 * first)
    print("  скалярное произведение:", first * second)
    print("  перпендикулярны:", first.is_perpendicular(second))
    print("  коллинеарны с (6, 8, 0):", first.is_collinear(Vector(origin, 6, 8, 0)))
    print("  равны при разных началах:", first == Vector(Point(9, 9, 9), 3, 4, 0))

    ball = Ball(origin, 3, 4, 0)
    inside = Point(2, 3, 4)
    boundary = Point(6, 2, 3)
    outside = Point(7, 2, 3)
    print("\nМногомерный шар:")
    print(" ", ball, "радиус:", ball.radius)
    print("  площадь сферы:", round(ball.surface_area(), 3))
    print("  объём шара:", round(ball.volume(), 3))
    print("  внутри:", inside in ball)
    print("  на сфере:", ball.on_sphere(boundary))
    print("  вне шара:", outside not in ball)
    print("  после умножения на 2:", ball * 2, "радиус:", (ball * 2).radius)

    print("\nОбработка ошибок:")
    try:
        _ = first + Vector(Point(0, 0), 1, 2)
    except DimensionMismatchError as exc:
        print("  разные размерности:", exc)

    try:
        _ = ball + first
    except UnsupportedOperationError as exc:
        print("  запрещённая операция с шаром:", exc)

    try:
        Point(1, float("nan"))
    except InvalidCoordinateError as exc:
        print("  некорректная координата:", exc)


if __name__ == "__main__":
    main()
