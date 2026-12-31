"""Agent tools. The calculator uses an AST whitelist instead of eval()."""
import ast
import operator

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_POW_EXPONENT = 100
MAX_EXPR_LEN = 200


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POW_EXPONENT:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression."""
    if len(expression) > MAX_EXPR_LEN:
        return "Error: expression too long"
    try:
        result = _eval(ast.parse(expression.strip(), mode="eval"))
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


TOOL_DEFINITIONS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression, e.g. '15 * 3' or '(20-5)/3'.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string",
                                          "description": "The arithmetic expression to evaluate"}},
            "required": ["expression"],
        },
    },
}]

AVAILABLE_TOOLS = {"calculator": calculator}
