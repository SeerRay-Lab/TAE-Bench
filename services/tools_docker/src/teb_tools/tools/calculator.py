"""Exact calculator: AST whitelist, then SymPy with decimals parsed as exact rationals."""

import ast
import atexit
import concurrent.futures as cf
import multiprocessing as mp
import os
import time
import threading
from typing import Annotated, Literal

from pydantic import Field

from teb_tools.core.errors import ToolError
from teb_tools.core.registry import tool

FUNCTIONS = {
    "sqrt", "cbrt", "root", "exp", "log", "ln", "log10", "log2",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "abs", "floor", "ceil", "round", "sign", "factorial", "binomial", "comb", "perm",
    "gcd", "lcm", "mod", "min", "max", "mean", "median", "stdev", "pstdev", "hypot",
    "radians", "degrees",
}
CONSTANTS = {"pi", "e", "E", "inf"}
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
)
MAX_EXPRESSION_CHARS = 2000
TIMEOUT_S = 5.0


def validate(expression: str) -> str:
    if not expression.strip():
        raise ToolError("INVALID_ARGS", "expression is empty")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ToolError("INVALID_ARGS", f"expression longer than {MAX_EXPRESSION_CHARS} chars")
    normalized = expression.replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ToolError("INVALID_ARGS", f"cannot parse expression: {exc.msg}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ToolError("INVALID_ARGS", f"unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)) or \
                isinstance(node, ast.Constant) and isinstance(node.value, bool):
            raise ToolError("INVALID_ARGS", "only numeric literals are allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                raise ToolError("INVALID_ARGS", f"unknown function; allowed: {', '.join(sorted(FUNCTIONS))}")
            if node.keywords:
                raise ToolError("INVALID_ARGS", "keyword arguments are not supported")
        if isinstance(node, ast.Name) and node.id not in FUNCTIONS | CONSTANTS:
            raise ToolError("INVALID_ARGS", f"unknown name '{node.id}'")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = node.right
            if isinstance(exponent, ast.Constant) and abs(exponent.value) > 100_000:
                raise ToolError("INVALID_ARGS", "exponent too large")
    return normalized


def _evaluate(expression: str, digits: int, angle_unit: str) -> dict:
    """Runs in a worker process. Returns plain strings/numbers only."""
    import sympy as sp

    def trig(fn):
        return (lambda x: fn(x * sp.pi / 180)) if angle_unit == "deg" else fn

    def inverse_trig(fn):
        return (lambda x: fn(x) * 180 / sp.pi) if angle_unit == "deg" else fn

    def _sequence(args):
        return [sp.nsimplify(a) if isinstance(a, float) else a for a in args]

    def mean(*args):
        values = _sequence(args)
        return sp.Add(*values) / len(values)

    def median(*args):
        values = sorted(_sequence(args), key=lambda v: float(v))
        n = len(values)
        return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2

    def round_half_up(x, n=0):
        """School rounding (half away from zero), not Python's banker's rounding."""
        from decimal import ROUND_HALF_UP, Decimal

        n = int(n)
        quantum = Decimal(1).scaleb(-n)
        rounded = Decimal(sp.sstr(sp.N(x, 60))).quantize(quantum, rounding=ROUND_HALF_UP)
        return sp.Rational(str(rounded))

    def variance(values, ddof):
        m = sp.Add(*values) / len(values)
        return sp.Add(*[(v - m) ** 2 for v in values]) / (len(values) - ddof)

    namespace = {
        "sqrt": sp.sqrt, "cbrt": sp.cbrt, "root": sp.root, "exp": sp.exp,
        "log": lambda x, base=None: sp.log(x) if base is None else sp.log(x, base),
        "ln": sp.log, "log10": lambda x: sp.log(x, 10), "log2": lambda x: sp.log(x, 2),
        "sin": trig(sp.sin), "cos": trig(sp.cos), "tan": trig(sp.tan),
        "asin": inverse_trig(sp.asin), "acos": inverse_trig(sp.acos), "atan": inverse_trig(sp.atan),
        "atan2": lambda y, x: sp.atan2(y, x) * (180 / sp.pi if angle_unit == "deg" else 1),
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "abs": sp.Abs, "floor": sp.floor, "ceil": sp.ceiling, "sign": sp.sign,
        "round": round_half_up,
        "factorial": sp.factorial, "binomial": sp.binomial, "comb": sp.binomial,
        "perm": lambda n, k: sp.factorial(n) / sp.factorial(n - k),
        "gcd": sp.gcd, "lcm": sp.lcm, "mod": sp.Mod, "min": sp.Min, "max": sp.Max,
        "mean": mean, "median": median,
        "stdev": lambda *a: sp.sqrt(variance(_sequence(a), 1)),
        "pstdev": lambda *a: sp.sqrt(variance(_sequence(a), 0)),
        "hypot": lambda *a: sp.sqrt(sp.Add(*[v ** 2 for v in a])),
        "radians": lambda x: x * sp.pi / 180, "degrees": lambda x: x * 180 / sp.pi,
        "pi": sp.pi, "e": sp.E, "E": sp.E, "inf": sp.oo,
    }
    result = sp.sympify(expression, locals=namespace, rational=True)
    result = sp.simplify(result) if result.is_number and not result.is_Rational else result
    if not result.is_number:
        raise ValueError("expression did not evaluate to a number")
    numeric = sp.N(result, digits)
    out = {
        "exact": sp.sstr(result),
        "decimal": sp.sstr(numeric),
        "is_real": bool(result.is_real),
        "is_integer": bool(result.is_integer),
        "is_rational": bool(result.is_rational),
        "value": None,
    }
    if result.is_integer and abs(result) < 2 ** 63:
        out["value"] = int(result)
    elif result.is_real and result.is_finite:
        out["value"] = float(numeric)
    return out


_pool: cf.ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()


# Worker processes shared by every run on this server (TEB_CALC_WORKERS, default 2). Under concurrent load the 5 s
# limit used to include waiting for a free worker and a fresh worker's interpreter start + sympy import, which gave
# spurious EXEC_TIMEOUTs; a timeout also reset the pool and broke the other runs' evaluations.
WORKERS = max(1, int(os.environ.get("TEB_CALC_WORKERS", "2") or 2))
QUEUE_WAIT_S = 120.0


def _warm() -> bool:
    import sympy  # noqa: F401  (the expensive part of a worker's first evaluation)
    return True


def _get_pool() -> cf.ProcessPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            pool = cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
            for f in [pool.submit(_warm) for _ in range(WORKERS)]:   # start + import before any limit applies
                f.result(timeout=QUEUE_WAIT_S)
            _pool = pool
        return _pool


def _reset_pool(only: cf.ProcessPoolExecutor | None = None) -> None:
    global _pool
    with _pool_lock:
        if _pool is not None and (only is None or _pool is only):
            for process in list(getattr(_pool, "_processes", {}).values()):
                process.kill()
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None


atexit.register(_reset_pool)


@tool("calculator", """
Evaluate a numeric expression exactly (decimals are treated as exact fractions, so 0.1+0.2 = 3/10).
Operators: + - * / // % ** (or ^). Functions: sqrt cbrt root(x,n) exp log(x[,base]) ln log10 log2
sin cos tan asin acos atan atan2 sinh cosh tanh abs floor ceil round(x[,n]) sign factorial binomial/comb
perm gcd lcm mod min max mean median stdev(sample) pstdev(population) hypot radians degrees; constants pi e.
Returns the exact symbolic value and a decimal with the requested significant digits.
""")
def calculator(
    expression: Annotated[str, Field(description="Math expression, e.g. '(3.5^2 + sqrt(2)) / 7'")],
    digits: Annotated[int, Field(ge=1, le=100, description="Significant digits for the decimal result")] = 15,
    angle_unit: Annotated[Literal["rad", "deg"], Field(description="Unit for trig function arguments/results")] = "rad",
) -> dict:
    normalized = validate(expression)
    for attempt in (1, 2):
        pool = _get_pool()
        future = pool.submit(_evaluate, normalized, digits, angle_unit)
        deadline = time.monotonic() + QUEUE_WAIT_S
        while not future.running() and not future.done():   # queued behind other runs: not part of the 5 s
            if time.monotonic() > deadline:
                future.cancel()
                raise ToolError("TOOL_FAILED", "calculator workers busy")
            time.sleep(0.005)
        try:
            out = future.result(timeout=TIMEOUT_S)
            break
        except cf.TimeoutError as exc:
            _reset_pool(pool)
            raise ToolError("EXEC_TIMEOUT", f"evaluation exceeded {TIMEOUT_S}s") from exc
        except cf.process.BrokenProcessPool:
            _reset_pool(pool)                    # another run's runaway expression reset the pool: evaluate again
            if attempt == 2:
                raise ToolError("TOOL_FAILED", "calculator worker pool broke twice")
        except (ValueError, TypeError, ZeroDivisionError, ArithmeticError) as exc:
            raise ToolError("INVALID_ARGS", f"cannot evaluate: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - sympy raises many error types for bad math
            raise ToolError("INVALID_ARGS", f"cannot evaluate: {type(exc).__name__}: {exc}") from exc
    return {"expression": expression, "angle_unit": angle_unit, **out}
