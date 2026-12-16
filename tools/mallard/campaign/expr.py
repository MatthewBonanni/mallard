"""Arithmetic of a campaign's `set` values and QoIs: numbers, the axes (and a QoI's columns) by name, + - * / ** %,
comparisons and the functions below, elementwise on columns; no attributes, subscripts or calls of anything else."""
import ast
import functools
import math
import operator

import numpy as np

FUNCTIONS = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10, "sin": math.sin,
             "cos": math.cos, "tan": math.tan, "abs": abs, "min": min, "max": max, "round": round,
             "floor": math.floor, "ceil": math.ceil, "int": int, "float": float}
ON_ARRAYS = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log, "log10": np.log10, "sin": np.sin, "cos": np.cos,
             "tan": np.tan, "abs": np.abs, "min": lambda *a: functools.reduce(np.minimum, a),
             "max": lambda *a: functools.reduce(np.maximum, a), "round": np.round, "floor": np.floor,
             "ceil": np.ceil, "int": lambda a: np.asarray(a).astype(int), "float": lambda a: np.asarray(a, float)}
CONSTANTS = {"pi": math.pi, "e": math.e}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}


class ExpressionError(ValueError):
    pass


def names(text):
    """The names an expression reads, functions and constants left out."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"{text!r} is not an expression: {e.msg}") from None
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - set(FUNCTIONS) - set(CONSTANTS)


def evaluate(text, variables):
    """The value of `text` with `variables` (a dict of names to values)."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"{text!r} is not an expression: {e.msg}") from None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
            raise ExpressionError(f"{text!r}: unknown name {node.id!r} (axes: {', '.join(sorted(variables))})")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return _COMPARE[type(node.ops[0])](ev(node.left), ev(node.comparators[0]))
        if isinstance(node, ast.IfExp):
            test = ev(node.test)
            if isinstance(test, np.ndarray):
                return np.where(test, ev(node.body), ev(node.orelse))
            return ev(node.body) if test else ev(node.orelse)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                and not node.keywords):
            args = [ev(a) for a in node.args]
            columns = any(isinstance(a, np.ndarray) for a in args)
            return (ON_ARRAYS if columns else FUNCTIONS)[node.func.id](*args)
        raise ExpressionError(f"{text!r}: {ast.unparse(node)!r} is not allowed")

    try:
        return ev(tree)
    except (ArithmeticError, TypeError) as e:
        raise ExpressionError(f"{text!r}: {e}") from None
