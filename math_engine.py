"""Safe natural-language math engine.  Requires: pip install sympy

Public API used by main.py:
    solve_math_message(message) -> dict | None   (None = "not a math message")
    parse_plot_request(message)  -> list[(label, sympy_expr)] | None
    parse_expression(text)       -> sympy expression (safe, no eval)
"""

from __future__ import annotations

import ast
import math
import re
import statistics
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Optional

import sympy as sp

# --------------------------------------------------------------------------
# Limits (protect the server from "9**9**9", "factorial 10**9", huge input...)
# --------------------------------------------------------------------------
MAX_EXPR_LEN = 300
MAX_EXPONENT = 10_000
MAX_RESULT_DIGITS = 5_000
MAX_FACTORIAL = 2_000
MAX_MATRIX = 8
SOLVE_TIMEOUT = 8  # seconds

_FUNCS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot,
    "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "sqrt": sp.sqrt, "exp": sp.exp, "abs": sp.Abs,
    "log": sp.log, "ln": sp.log,            # log == natural log
    "log10": lambda a: sp.log(a, 10), "log2": lambda a: sp.log(a, 2),
}
_CONSTANTS = {"pi": sp.pi, "e": sp.E}
# letters allowed as variables (no e/i/l/o: they look like constants/digits)
_VAR_LETTERS = set("abcdfghjkmnpqrstuvwxyz")
_FUNC_NAMES = "|".join(sorted(_FUNCS, key=len, reverse=True))


class MathInputError(ValueError):
    """Raised when an expression is not supported or cannot be parsed."""


class MathLimitError(MathInputError):
    """Input IS math, but the result is undefined / too big / too slow.
    These are always reported to the user (never silently handed to chat)."""


_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="math")


def _with_timeout(fn):
    future = _EXECUTOR.submit(fn)
    try:
        return future.result(timeout=SOLVE_TIMEOUT)
    except FutureTimeout:
        future.cancel()
        raise MathLimitError("That calculation took too long. Try a simpler one.")


# --------------------------------------------------------------------------
# Safe evaluation helpers
# --------------------------------------------------------------------------
def _safe_pow(a, b):
    if getattr(a, "is_number", False) and getattr(b, "is_number", False):
        try:
            base, exp = abs(float(a)), abs(float(b))
        except (TypeError, ValueError, OverflowError):
            base, exp = 0.0, 0.0
        if exp > MAX_EXPONENT or (base > 1 and exp * math.log10(base) > MAX_RESULT_DIGITS):
            raise MathLimitError("That number is too large to compute.")
    return a ** b


_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: _safe_pow,
    ast.Mod: lambda a, b: sp.Mod(a, b),
}
_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def _check_defined(value):
    if getattr(value, "has", None) and value.has(sp.zoo, sp.nan):
        raise MathLimitError("The result is undefined (for example, division by zero).")
    return value


def _pretty(text: str) -> str:
    return text.replace("**", "^")


def _display(value: Any) -> str:
    value = _check_defined(sp.simplify(value))
    out = _pretty(sp.sstr(value))
    if isinstance(value, sp.Rational) and value.q != 1:
        remaining = value.q
        for p in (2, 5):
            while remaining % p == 0:
                remaining //= p
        if remaining == 1:                     # terminating decimal
            return f"{out} ({float(value):.10g})"
        return f"{out} (≈ {float(value):.10g})"
    if getattr(value, "is_number", False) and not value.is_Integer and not value.is_Rational \
            and value.is_real:
        return f"{out} (≈ {float(value):.10g})"
    return out


# --------------------------------------------------------------------------
# Natural language -> python-like expression
# --------------------------------------------------------------------------
def _normalise(text: str) -> str:
    s = text.strip().lower()
    for src, dst in (("−", "-"), ("×", "*"), ("÷", "/"), ("^", "**"),
                     ("²", "**2"), ("³", "**3"), ("√", "sqrt"), ("π", "pi"), ("°", " degrees")):
        s = s.replace(src, dst)

    s = re.sub(r"^(?:please\s+)?(?:calculate|compute|evaluate|what\s+is|what's|find)\s+", "", s)
    s = re.sub(r"[?!.]+$", "", s).strip()

    operand = r"(\d+(?:\.\d+)?|[a-z]\b|\([^()]*\))"
    s = re.sub(rf"\b(?:the\s+)?square\s+root\s+of\s+{operand}", r"sqrt(\1)", s)
    s = re.sub(rf"\b(?:the\s+)?cube\s+root\s+of\s+{operand}", r"(\1)**(1/3)", s)

    s = re.sub(r"^\s*divide\s+(.+?)\s+by\s+(.+)$", r"(\1)/(\2)", s)
    s = re.sub(r"^\s*division\s+of\s+(.+?)\s+by\s+(.+)$", r"(\1)/(\2)", s)
    s = re.sub(r"^\s*multiply\s+(.+?)\s+(?:by|and)\s+(.+)$", r"(\1)*(\2)", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s+percent\s+of\s+", r"(\1/100)*", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg)\b", r"(\1*pi/180)", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?|[a-z])\s+squared\b", r"\1**2", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?|[a-z])\s+cubed\b", r"\1**3", s)
    s = re.sub(r"\bto the power of\b|\braised to\b|\bpower(?:\s+of)?\b", "**", s)

    for pattern, replacement in (
        (r"\badded to\b", "+"), (r"\bplus\b", "+"), (r"\bminus\b", "-"),
        (r"\bmultiplied by\b", "*"), (r"\btimes\b", "*"), (r"\binto\b", "*"),
        (r"\bdivided by\b", "/"), (r"\bover\b", "/"),
    ):
        s = re.sub(pattern, replacement, s)

    # "sinx" / "sin x" / "log 100"  ->  sin(x) / log(100)
    s = re.sub(rf"\b({_FUNC_NAMES})([xyzt])\b", r"\1(\2)", s)
    s = re.sub(rf"\b({_FUNC_NAMES})\s+(\d+(?:\.\d+)?|[a-z])\b(?!\s*\()", r"\1(\2)", s)

    # implicit multiplication: 2x, 3(x+1), (x+1)(x-1), x(x+1)
    s = re.sub(r"(?<=[0-9])\s*(?=[a-z(])", "*", s)
    s = re.sub(r"(?<=\))\s*(?=[0-9a-z(])", "*", s)
    s = re.sub(r"\b([a-z]{1,2})\(",
               lambda m: m.group(0) if m.group(1) in _FUNCS else f"{m.group(1)}*(", s)
    return re.sub(r"\s+", "", s)


def _safe_parse(expression: str) -> sp.Expr:
    expression = expression.strip()
    if not expression or len(expression) > MAX_EXPR_LEN:
        raise MathInputError("Please enter a valid, shorter mathematical expression.")
    if not re.fullmatch(r"[0-9a-zA-Z_+*/%().,\-\s]+", expression):
        raise MathInputError("I couldn't understand some symbols in that expression.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise MathInputError("Please check the mathematical expression.") from exc

    def visit(node: ast.AST):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return sp.Rational(str(node.value))      # exact: 0.1 + 0.2 == 3/10
        if isinstance(node, ast.Name):
            name = node.id
            if name in _CONSTANTS:
                return _CONSTANTS[name]
            if name in _FUNCS:
                raise MathInputError(f"'{name}' needs brackets, for example {name}(x).")
            if 0 < len(name) <= 2 and all(c in _VAR_LETTERS for c in name):
                return sp.Mul(*[sp.Symbol(c) for c in name])
            raise MathInputError(f"I don't understand '{name}'.")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _FUNCS.get(node.func.id)
            if fn is None or len(node.args) != 1 or node.keywords:
                raise MathInputError("Unsupported mathematical function.")
            return fn(visit(node.args[0]))
        raise MathInputError("Unsupported mathematical operation.")

    return visit(tree)


def parse_expression(text: str) -> sp.Expr:
    """Public helper: natural text -> safe sympy expression."""
    return _safe_parse(_normalise(text))


# --------------------------------------------------------------------------
# Result helpers
# --------------------------------------------------------------------------
def _result(response: str, kind: str, **extra) -> dict:
    return {"response": response, "source": "math_engine", "math_type": kind, **extra}


def _variable(expr: sp.Expr) -> sp.Symbol:
    symbols = sorted(expr.free_symbols, key=str)
    return symbols[0] if symbols else sp.Symbol("x")


def _numbers(text: str) -> list:
    return [sp.Rational(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


def _int_args(text: str, count: int) -> list[int]:
    nums = re.findall(r"\d+", text)
    if len(nums) < count:
        raise MathInputError("Please give whole numbers.")
    return [int(n) for n in nums[:count]]


# --------------------------------------------------------------------------
# Individual solvers
# --------------------------------------------------------------------------
def _solve_matrix(text: str) -> Optional[dict]:
    m = re.search(r"matrix\s*(\[\s*\[.*\]\s*\])", text, re.I | re.S)
    if not m:
        return None
    try:
        data = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        raise MathInputError("Matrix format example: matrix [[1,2],[3,4]]")
    if (not isinstance(data, list) or not data or len(data) > MAX_MATRIX
            or any(not isinstance(r, list) or len(r) != len(data[0]) or not r
                   or len(r) > MAX_MATRIX for r in data)
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   for r in data for v in r)):
        raise MathInputError(f"Matrix must be rectangular numbers, at most {MAX_MATRIX}x{MAX_MATRIX}.")
    M = sp.Matrix([[sp.Rational(str(v)) for v in row] for row in data])
    lines = [f"Matrix:\n{_pretty(sp.sstr(M))}", f"Rank: {M.rank()}", f"Transpose:\n{sp.sstr(M.T)}"]
    if M.is_square:
        det = M.det()
        lines.append(f"Determinant: {det}")
        lines.append(f"Inverse: {sp.sstr(M.inv()) if det != 0 else 'Not invertible'}")
        lines.append(f"Eigenvalues: {sp.sstr(M.eigenvals())}")
    return _result("\n".join(lines), "matrix")


def _solve_number_theory(text: str, low: str) -> Optional[dict]:
    m = re.match(r"^(?:factorial(?:\s+of)?\s+(\d+)|(\d+)\s*!)$", low)
    if m:
        n = int(m.group(1) or m.group(2))
        if n > MAX_FACTORIAL:
            raise MathLimitError(f"Factorial is limited to {MAX_FACTORIAL}.")
        return _result(f"{n}! = {sp.factorial(n)}", "factorial")

    m = re.match(r"^(ncr|npr)\s+(\d+)\s+(\d+)$|^(\d+)\s+choose\s+(\d+)$", low)
    if m:
        if m.group(1):
            kind, n, r = m.group(1), int(m.group(2)), int(m.group(3))
        else:
            kind, n, r = "ncr", int(m.group(4)), int(m.group(5))
        if n > MAX_FACTORIAL or r > n:
            raise MathLimitError("Need r <= n and n <= %d." % MAX_FACTORIAL)
        value = sp.binomial(n, r) if kind == "ncr" else sp.factorial(n) / sp.factorial(n - r)
        return _result(f"{'C' if kind == 'ncr' else 'P'}({n},{r}) = {value}", kind)

    m = re.match(r"^(gcd|hcf|lcm)\s+(?:of\s+)?(.+)$", low)
    if m:
        nums = [int(n) for n in re.findall(r"\d+", m.group(2))]
        if len(nums) < 2:
            raise MathInputError("Give at least two whole numbers.")
        fn = sp.igcd if m.group(1) in ("gcd", "hcf") else sp.ilcm
        return _result(f"{m.group(1).upper()} = {fn(*nums)}", m.group(1))

    m = re.match(r"^(?:is\s+(\d+)\s+(?:a\s+)?prime|prime\s+factors?\s+of\s+(\d+)|factors?\s+of\s+(\d+))\??$", low)
    if m:
        if m.group(1):
            n = int(m.group(1))
            return _result(f"{n} is {'' if sp.isprime(n) else 'not '}a prime number.", "prime")
        n = int(m.group(2) or m.group(3))
        if n < 2 or n > 10**15:
            raise MathInputError("Use a whole number between 2 and 10^15.")
        factors = sp.factorint(n)
        text_f = " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(factors.items()))
        return _result(f"{n} = {text_f}", "factors")
    return None


def _solve_statistics(text: str) -> Optional[dict]:
    m = re.search(r"\b(average|mean|median|mode|variance|standard\s+deviation|std)\s+of\s+(.+)$", text, re.I)
    if not m:
        return None
    nums = _numbers(m.group(2))
    if len(nums) < 2:
        return None
    kind = m.group(1).lower().split()[0]
    vals = [float(n) for n in nums]
    if kind in ("average", "mean"):
        ans = sp.simplify(sum(nums) / len(nums))
        return _result(f"Average = {_display(ans)}", "average", result=sp.sstr(ans))
    if kind == "median":
        return _result(f"Median = {statistics.median(vals):g}", "median")
    if kind == "mode":
        return _result(f"Mode = {', '.join(f'{v:g}' for v in statistics.multimode(vals))}", "mode")
    if kind == "variance":
        return _result(f"Variance (population) = {statistics.pvariance(vals):.6g}", "variance")
    return _result(f"Standard deviation (population) = {statistics.pstdev(vals):.6g}", "std")


def _solve_speed(text: str) -> Optional[dict]:
    m = re.search(
        r"\b(?:walks|walked|travels|travelled|covers|covered|runs|drives|drove)\s+"
        r"(\d+(?:\.\d+)?)\s*km\s+in\s+(\d+(?:\.\d+)?)\s*hours?"
        r"(?:\s+(?:and\s+)?(\d+(?:\.\d+)?)\s*minutes?)?", text, re.I)
    if not m:
        return None
    distance, hours = sp.Rational(m.group(1)), sp.Rational(m.group(2))
    total = hours + sp.Rational(m.group(3) or "0") / 60
    if total == 0:
        raise MathInputError("Time must be greater than zero.")
    speed = sp.simplify(distance / total)
    return _result(f"Speed = Distance / Time = {_display(speed)} km/hr", "speed", result=sp.sstr(speed))


def _split_calculus(body: str):
    """'x^2 from 0 to 2 dx' -> ('x^2', var, lower, upper)"""
    lower = upper = var = None
    m = re.search(r"\s+from\s+(.+?)\s+to\s+(.+?)(?=\s+(?:d[a-z]|with respect to|w\.r\.t\.?)\b|$)", body)
    if m:
        lower, upper = m.group(1), m.group(2)
        body = body[:m.start()] + body[m.end():]
    m = re.search(r"\s+(?:with respect to|w\.r\.t\.?)\s+([a-z])\s*$", body)
    if m:
        var, body = m.group(1), body[:m.start()]
    m = re.search(r"\s*\bd([a-z])\s*$", body)
    if m and not var:
        var, body = m.group(1), body[:m.start()]
    return re.sub(r"^of\s+", "", body.strip()), var, lower, upper


def _solve_calculus(low: str) -> Optional[dict]:
    m = re.match(r"^(?:differentiate|derivative(?:\s+of)?|find\s+the\s+derivative\s+of)\s*(.+)$", low)
    if m:
        body, var_name, _, _ = _split_calculus(m.group(1))
        expr = parse_expression(body)
        var = sp.Symbol(var_name) if var_name else _variable(expr)
        ans = sp.diff(expr, var)
        return _result(f"Derivative = {_pretty(sp.sstr(ans))}", "derivative", result=sp.sstr(ans))

    m = re.match(r"^(?:integrate|integral(?:\s+of)?|find\s+the\s+integral\s+of)\s*(.+)$", low)
    if m:
        body, var_name, lo, hi = _split_calculus(m.group(1))
        expr = parse_expression(body)
        var = sp.Symbol(var_name) if var_name else _variable(expr)
        if lo is not None:
            ans = sp.integrate(expr, (var, parse_expression(lo), parse_expression(hi)))
            return _result(f"Definite integral = {_display(ans)}", "integral", result=sp.sstr(ans))
        ans = sp.integrate(expr, var)
        return _result(f"Integral = {_pretty(sp.sstr(ans))} + C", "integral", result=sp.sstr(ans))

    m = re.match(r"^(?:limit|lim)\s+(?:of\s+)?(.+?)\s+as\s+([a-z])\s*(?:->|→|approaches|tends\s+to)\s*(.+)$", low)
    if m:
        body, var_name, point_text = m.groups()
        direction = "+-"
        point_text = point_text.strip()
        if re.search(r"\d[+-]$", point_text):
            direction, point_text = point_text[-1], point_text[:-1]
        if point_text in ("infinity", "inf", "oo", "∞"):
            point = sp.oo
        elif point_text in ("-infinity", "-inf", "-oo", "-∞"):
            point = -sp.oo
        else:
            point = parse_expression(point_text)
        ans = sp.limit(parse_expression(body), sp.Symbol(var_name), point, dir=direction)
        return _result(f"Limit = {_display(ans)}", "limit", result=sp.sstr(ans))
    return None


def _solve_equations(raw: str) -> Optional[dict]:
    stripped = raw.strip()
    body = re.sub(r"^(?:please\s+)?(?:solve|find\s+the\s+value\s+of\s+[a-z]|find\s+[a-z])\b[:\s]*",
                  "", stripped, flags=re.I)
    explicit = body != stripped
    if "=" not in body and not explicit:
        return None
    parts = [p for p in re.split(r"\s*(?:;|,|\band\b)\s*", body) if p.strip()]
    if not parts or len(parts) > 6:
        raise MathInputError("I can solve up to 6 equations at once.")

    equations = []
    for part in parts:
        if part.count("=") > 1:
            raise MathInputError("Each equation should have a single '='.")
        if "=" in part:
            left, right = part.split("=", 1)
            if right.strip() in ("", "?"):
                return _result(f"Result: {_display(parse_expression(left))}", "expression")
            equations.append(sp.Eq(parse_expression(left), parse_expression(right)))
        else:
            equations.append(sp.Eq(parse_expression(part), 0))

    symbols = sorted(set().union(*[eq.free_symbols for eq in equations]), key=str)
    if not symbols:
        ok = all(bool(sp.simplify(eq.lhs - eq.rhs) == 0) for eq in equations)
        return _result("The statement is " + ("true." if ok else "false."), "equation")
    solutions = sp.solve(equations, symbols, dict=True)
    if not solutions:
        return _result("No solution found.", "equation", result="[]")
    text = "; ".join(", ".join(f"{k} = {_display(v)}" for k, v in sol.items()) for sol in solutions)
    return _result("Solution: " + text, "equation", result=str(solutions))


_PHONE_OR_DATE = re.compile(
    r"(?<!\d)\d{3}-\d{4}(?!\d)|(?<!\d)\d{3}-\d{3}-\d{4}(?!\d)|"
    r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)|(?<!\d)\d{1,2}/\d{1,2}/\d{2,4}(?!\d)")


def _solve_single(raw: str) -> Optional[dict]:
    text = raw.strip()
    low = text.lower()
    if not text:
        return None

    for solver in (
        lambda: _solve_number_theory(text, re.sub(r"[?.]+$", "", low).strip()),
        lambda: _solve_matrix(text),
        lambda: _solve_statistics(text),
        lambda: _solve_speed(text),
        lambda: _solve_calculus(low),
        lambda: _solve_equations(text),
    ):
        found = solver()
        if found is not None:
            return found

    for prefix, operation in (("simplify ", sp.simplify), ("factor ", sp.factor), ("expand ", sp.expand)):
        if low.startswith(prefix):
            expr = parse_expression(text[len(prefix):])
            if prefix == "factor " and expr.is_Integer and expr > 1:
                return _solve_number_theory(text, f"prime factors of {expr}")
            ans = operation(expr)
            return _result(f"Result: {_pretty(sp.sstr(ans))}", prefix.strip(), result=sp.sstr(ans))

    # Ordinary arithmetic / symbolic expression.
    if _PHONE_OR_DATE.search(text):
        return None
    looks_math = bool(re.search(r"\d", text)) and bool(re.search(
        r"[+\-*/%^()]|\b(plus|minus|times|multiply|multiplied|divided|divide|percent|percentage|"
        r"of|sqrt|square root|cube root|sin|cos|tan|log|ln|squared|cubed|over|into)\b|[²³√×÷]", low))
    if looks_math:
        ans = parse_expression(text)
        return _result(f"Result: {_display(ans)}", "expression", result=sp.sstr(_check_defined(sp.simplify(ans))))
    return None


def _split_questions(message: str) -> list[str]:
    lines = [ln.strip() for ln in message.splitlines() if ln.strip()]
    if len(lines) > 1:
        cleaned = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln) for ln in lines]
        return [ln for ln in cleaned if ln][:10]

    starts = re.compile(
        r"\b(?:what\s+is|what's|find\b|solve\b|differentiate\b|derivative(?:\s+of)?\b|"
        r"integrate\b|integral(?:\s+of)?\b|calculate\b|compute\b|evaluate\b|divide\b|"
        r"division\s+of\b|multiply\b|average\s+of\b|a\s+person\b)", re.I)
    matches = list(starts.finditer(message))
    if len(matches) < 2 or matches[0].start() > 12:
        return [message.strip()]
    parts = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(message)
        part = message[match.start():end].strip(" \t\r\n,;")
        if part:
            parts.append(part)
    return parts[:10] if len(parts) > 1 else [message.strip()]


_MATH_HINT = re.compile(
    r"\b(divide|division|percent|percentage|average|differentiate|integrate|solve|square root|"
    r"multiply|derivative|limit|matrix|factorial|gcd|lcm)\b", re.I)


def solve_math_message(message: str) -> Optional[dict]:
    """Entry point used by main.py: solve math or return None for normal chat."""
    raw = (message or "").strip()
    if not raw or len(raw) > 2000:
        return None

    questions = _split_questions(raw)
    if len(questions) > 1:
        lines, results = [], []
        for question in questions:
            try:
                item = _with_timeout(lambda q=question: _solve_single(q))
            except Exception as exc:                              # noqa: BLE001
                item = _result(f"Could not solve: {exc}", "error")
            if item is None:
                return None     # a non-math line: this is normal chat, not a math sheet
            lines.append(f"• {item['response']}")
            results.append(item)
        return _result("Here are the answers:\n" + "\n".join(lines), "multiple", results=results)

    try:
        return _with_timeout(lambda: _solve_single(raw))
    except Exception as exc:                                      # noqa: BLE001
        if isinstance(exc, MathLimitError):
            return _result(f"Could not solve: {exc}", "error")
        if re.search(r"\d", raw) and _MATH_HINT.search(raw):
            msg = str(exc) if isinstance(exc, MathInputError) else "I couldn't work that one out."
            return _result(f"Could not solve: {msg}", "error")
        return None


def parse_plot_request(message: str):
    """'plot sin(x); x^2' -> [('sin(x)', expr), ('x^2', expr)], or None if not a plot request."""
    m = re.match(r"^\s*(?:plot|graph|draw(?:\s+the)?\s+graph\s+of)\s+(.+)$", message or "", re.I | re.S)
    if not m:
        return None
    curves = []
    for part in re.split(r"\s*;\s*|\s*,\s*(?![^()]*\))", m.group(1)):
        label = re.sub(r"(?i)^\s*(?:f|y)\s*(?:\(\s*x\s*\))?\s*=\s*", "", part).strip()
        if not label:
            continue
        expr = parse_expression(label)
        extra = expr.free_symbols - {sp.Symbol("x")}
        if extra:
            raise MathInputError("I can only plot functions of x.")
        curves.append((label, expr))
    if not curves:
        raise MathInputError("Tell me what to plot, e.g. plot sin(x); x^2")
    return curves[:5]
