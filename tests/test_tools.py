import pytest
from app.tools import calculator


@pytest.mark.parametrize("expr,expected", [("15 * 3", "45"), ("(20-5)/3", "5.0"), ("-2 + 7", "5"), ("2**10", "1024")])
def test_ok(expr, expected):
    assert calculator(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "9**9**9", "1/0", "abs(-1)", "a+1", "1" * 300])
def test_rejected(expr):
    assert calculator(expr).startswith("Error")
