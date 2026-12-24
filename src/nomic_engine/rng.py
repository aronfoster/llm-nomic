"""Safe, seedable RNG and dice rolling for judge scoring.

The scoring judge never invents random numbers. It asks the engine to
evaluate a restricted expression, and the engine returns the concrete
faces and total. Expressions are parsed with a recursive-descent
parser. ``eval()`` is not used, and names other than dice notation,
``randint``, and ``range`` are rejected.

Supported forms:
- Dice notation: ``d6``, ``1d6``, ``2d10``, ``3d6+2``
- Inclusive integer ranges: ``randint(1, 6)``, ``range(1, 10)``
- Basic integer arithmetic: ``+``, ``-``, ``*``, parentheses, unary minus
- Combined expressions: ``6 + 1d6``

``range(low, high)`` is inclusive of both ends, matching ``randint``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

MAX_EXPRESSION_LENGTH = 200
MAX_DICE_COUNT = 100
MAX_DICE_SIDES = 1000
MAX_ABS_INTEGER = 1_000_000
MAX_RANGE_SPAN = 1_000_000
MAX_PAREN_DEPTH = 16
MAX_ROLLS_PER_REQUEST = 16
MAX_ABS_RESULT = MAX_ABS_INTEGER * MAX_DICE_COUNT

_STATE_VERSION_KEY = "version"
_STATE_INTERNAL_KEY = "internalstate"
_STATE_GAUSS_KEY = "gauss_next"


class DiceError(ValueError):
    """Raised when a dice or range expression is invalid or unsafe."""


@dataclass(frozen=True)
class RollResult:
    """Concrete outcome of one evaluated expression."""

    expression: str
    values: tuple[int, ...]
    total: int


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    position: int


def parse_expression(expression: str) -> None:
    """Validate ``expression`` without rolling.

    Raises:
        DiceError: If the expression is malformed, unsafe, or out of
            bounds, including arithmetic whose worst-case result
            exceeds the evaluation limit.
    """
    _parse_tree(expression)


def evaluate_expression(expression: str, rng: random.Random) -> RollResult:
    """Parse and evaluate ``expression`` using ``rng``.

    Args:
        expression: Dice, range, or arithmetic expression.
        rng: Source of randomness. A seeded ``random.Random`` makes
            the result deterministic.

    Returns:
        The original expression, each random draw, and the integer
        total.

    Raises:
        DiceError: If the expression is malformed, unsafe, or out of
            bounds.
    """
    tree = _parse_tree(expression)
    values: list[int] = []
    total = _eval(tree, rng, values)
    return RollResult(
        expression=expression.strip(),
        values=tuple(values),
        total=total,
    )


class GameRng:
    """Game-scoped RNG that can be seeded and resumed from saved state."""

    def __init__(
        self,
        seed: int | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        """Create an RNG.

        Args:
            seed: Optional integer seed. ``None`` uses OS entropy via
                an unseeded ``random.Random``.
            state: Optional previously exported ``random.Random``
                state. When present, it is restored and ``seed`` is
                ignored so a resumed game continues the same stream.
        """
        if seed is not None and isinstance(seed, bool):
            raise DiceError("RNG seed must be an integer, not a boolean.")
        self._rng = random.Random() if seed is None else random.Random(seed)
        if state is not None:
            self.restore_state(state)

    def roll(self, expression: str) -> RollResult:
        """Evaluate one expression and advance the RNG stream."""
        return evaluate_expression(expression, self._rng)

    def roll_many(self, expressions: list[str]) -> list[RollResult]:
        """Evaluate each expression in order."""
        if len(expressions) > MAX_ROLLS_PER_REQUEST:
            raise DiceError(
                "Too many roll expressions: "
                f"{len(expressions)} exceeds the limit of "
                f"{MAX_ROLLS_PER_REQUEST}."
            )
        return [self.roll(expression) for expression in expressions]

    def export_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the RNG state."""
        version, internal, gauss_next = self._rng.getstate()
        return {
            _STATE_VERSION_KEY: version,
            _STATE_INTERNAL_KEY: list(internal),
            _STATE_GAUSS_KEY: gauss_next,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`export_state`."""
        try:
            version = state[_STATE_VERSION_KEY]
            internal = state[_STATE_INTERNAL_KEY]
            gauss_next = state[_STATE_GAUSS_KEY]
        except KeyError as exc:
            raise DiceError(
                f"RNG state is missing key {exc.args[0]!r}."
            ) from exc
        if not isinstance(version, int) or isinstance(version, bool):
            raise DiceError("RNG state version must be an integer.")
        if not isinstance(internal, list) or not all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in internal
        ):
            raise DiceError("RNG state internalstate must be a list of ints.")
        if gauss_next is not None and not isinstance(gauss_next, float):
            raise DiceError("RNG state gauss_next must be a float or null.")
        try:
            self._rng.setstate((version, tuple(internal), gauss_next))
        except (TypeError, ValueError) as exc:
            raise DiceError(f"RNG state could not be restored: {exc}") from exc


def rng_for_game(holder: object) -> GameRng:
    """Return the game RNG, creating one on ``holder`` if needed.

    Loaded games always have ``GameManager.rng``. Tests that mock the
    manager may omit it; this helper attaches a fresh unseeded RNG so
    a roll request still produces engine-computed results.
    """
    existing = getattr(holder, "rng", None)
    if isinstance(existing, GameRng):
        return existing
    created = GameRng()
    try:
        setattr(holder, "rng", created)
    except (AttributeError, TypeError):
        return created
    return created


def _parse_tree(expression: str) -> _Node:
    """Parse ``expression`` and reject unbounded arithmetic results."""
    tree = _Parser(_tokenize(expression)).parse()
    _validate_result_bounds(tree)
    return tree


def _tokenize(expression: str) -> list[_Token]:
    if not isinstance(expression, str):
        raise DiceError("Dice expression must be a string.")
    text = expression.strip()
    if not text:
        raise DiceError("Dice expression must not be empty.")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise DiceError(
            "Dice expression is too long: "
            f"{len(text)} characters exceeds the limit of "
            f"{MAX_EXPRESSION_LENGTH}."
        )

    tokens: list[_Token] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char in "+-*(),":
            if char == "*" and index + 1 < length and text[index + 1] == "*":
                raise DiceError(
                    "Unsupported operator '**' in dice expression "
                    f"at position {index}."
                )
            kind = {
                "+": "PLUS",
                "-": "MINUS",
                "*": "STAR",
                "(": "LPAREN",
                ")": "RPAREN",
                ",": "COMMA",
            }[char]
            tokens.append(_Token(kind, char, index))
            index += 1
            continue
        if char.isdigit():
            start = index
            while index < length and text[index].isdigit():
                index += 1
            number = text[start:index]
            if index < length and text[index] in "dD":
                index += 1
                sides_start = index
                if index >= length or not text[index].isdigit():
                    raise DiceError(
                        "Dice notation must include a positive side "
                        f"count after 'd' at position {start}."
                    )
                while index < length and text[index].isdigit():
                    index += 1
                tokens.append(
                    _Token(
                        "DICE",
                        f"{number}d{text[sides_start:index]}",
                        start,
                    )
                )
            else:
                tokens.append(_Token("INT", number, start))
            continue
        if char in "dD":
            start = index
            index += 1
            sides_start = index
            if index >= length or not text[index].isdigit():
                raise DiceError(
                    "Dice notation must include a positive side "
                    f"count after 'd' at position {start}."
                )
            while index < length and text[index].isdigit():
                index += 1
            tokens.append(
                _Token("DICE", f"1d{text[sides_start:index]}", start)
            )
            continue
        if char.isalpha() or char == "_":
            start = index
            while index < length and (
                text[index].isalnum() or text[index] == "_"
            ):
                index += 1
            name = text[start:index]
            lowered = name.lower()
            if lowered == "randint":
                tokens.append(_Token("RANDINT", name, start))
            elif lowered == "range":
                tokens.append(_Token("RANGE", name, start))
            else:
                raise DiceError(
                    f"Unsupported name {name!r} in dice expression."
                )
            continue
        raise DiceError(
            f"Unsupported character {char!r} in dice expression "
            f"at position {index}."
        )
    tokens.append(_Token("EOF", "", length))
    return tokens


class _Parser:
    """Recursive-descent parser for the restricted dice grammar."""

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._index = 0
        self._depth = 0

    def parse(self) -> "_Node":
        node = self._parse_expr()
        if self._peek().kind != "EOF":
            token = self._peek()
            raise DiceError(
                "Unexpected token "
                f"{token.value!r} at position {token.position}."
            )
        return node

    def _parse_expr(self) -> "_Node":
        node = self._parse_term()
        while self._peek().kind in {"PLUS", "MINUS"}:
            op = self._advance().value
            right = self._parse_term()
            node = _Binary(op, node, right)
        return node

    def _parse_term(self) -> "_Node":
        node = self._parse_unary()
        while self._peek().kind == "STAR":
            self._advance()
            right = self._parse_unary()
            node = _Binary("*", node, right)
        return node

    def _parse_unary(self) -> "_Node":
        if self._peek().kind == "MINUS":
            self._advance()
            return _UnaryMinus(self._parse_unary())
        if self._peek().kind == "PLUS":
            self._advance()
            return self._parse_unary()
        return self._parse_atom()

    def _parse_atom(self) -> "_Node":
        token = self._peek()
        if token.kind == "INT":
            self._advance()
            value = _parse_bounded_int(token.value, "integer")
            return _Literal(value)
        if token.kind == "DICE":
            self._advance()
            count_text, sides_text = token.value.lower().split("d", 1)
            count = _parse_bounded_int(count_text, "dice count")
            sides = _parse_bounded_int(sides_text, "dice sides")
            if count < 1 or count > MAX_DICE_COUNT:
                raise DiceError(
                    f"Dice count {count} is outside 1..{MAX_DICE_COUNT}."
                )
            if sides < 1 or sides > MAX_DICE_SIDES:
                raise DiceError(
                    f"Dice sides {sides} is outside 1..{MAX_DICE_SIDES}."
                )
            return _Dice(count, sides)
        if token.kind in {"RANDINT", "RANGE"}:
            return self._parse_range_call(token.kind)
        if token.kind == "LPAREN":
            self._advance()
            self._depth += 1
            if self._depth > MAX_PAREN_DEPTH:
                raise DiceError(
                    "Parentheses are nested too deeply: "
                    f"limit is {MAX_PAREN_DEPTH}."
                )
            node = self._parse_expr()
            self._expect("RPAREN")
            self._depth -= 1
            return node
        raise DiceError(
            "Expected a number, dice roll, range call, or '(' "
            f"at position {token.position}."
        )

    def _parse_range_call(self, kind: str) -> "_Node":
        name = self._advance().value
        self._expect("LPAREN")
        low = self._parse_call_int(name)
        self._expect("COMMA")
        high = self._parse_call_int(name)
        self._expect("RPAREN")
        if low > high:
            raise DiceError(
                f"{name}({low}, {high}) has low greater than high."
            )
        span = high - low + 1
        if span > MAX_RANGE_SPAN:
            raise DiceError(
                f"{name} span {span} exceeds the limit of {MAX_RANGE_SPAN}."
            )
        return _RangeCall(kind, low, high)

    def _parse_call_int(self, name: str) -> int:
        sign = 1
        if self._peek().kind == "MINUS":
            self._advance()
            sign = -1
        elif self._peek().kind == "PLUS":
            self._advance()
        token = self._peek()
        if token.kind != "INT":
            raise DiceError(f"{name} arguments must be integer literals.")
        self._advance()
        return sign * _parse_bounded_int(token.value, f"{name} argument")

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _expect(self, kind: str) -> _Token:
        token = self._peek()
        if token.kind != kind:
            raise DiceError(f"Expected {kind} at position {token.position}.")
        return self._advance()


class _Node:
    """AST node marker."""


@dataclass(frozen=True)
class _Literal(_Node):
    value: int


@dataclass(frozen=True)
class _Dice(_Node):
    count: int
    sides: int


@dataclass(frozen=True)
class _RangeCall(_Node):
    kind: str
    low: int
    high: int


@dataclass(frozen=True)
class _UnaryMinus(_Node):
    operand: _Node


@dataclass(frozen=True)
class _Binary(_Node):
    op: str
    left: _Node
    right: _Node


def _parse_bounded_int(text: str, label: str) -> int:
    if len(text) > 12:
        raise DiceError(f"{label} {text!r} is too large.")
    value = int(text)
    if abs(value) > MAX_ABS_INTEGER:
        raise DiceError(
            f"{label} {value} exceeds the limit of {MAX_ABS_INTEGER}."
        )
    return value


def _eval(node: _Node, rng: random.Random, values: list[int]) -> int:
    if isinstance(node, _Literal):
        return node.value
    if isinstance(node, _Dice):
        faces = [rng.randint(1, node.sides) for _ in range(node.count)]
        values.extend(faces)
        return sum(faces)
    if isinstance(node, _RangeCall):
        drawn = rng.randint(node.low, node.high)
        values.append(drawn)
        return drawn
    if isinstance(node, _UnaryMinus):
        return -_eval(node.operand, rng, values)
    if isinstance(node, _Binary):
        left = _eval(node.left, rng, values)
        right = _eval(node.right, rng, values)
        if node.op == "+":
            result = left + right
        elif node.op == "-":
            result = left - right
        else:
            result = left * right
        if abs(result) > MAX_ABS_RESULT:
            raise DiceError("Expression result is too large.")
        return result
    raise DiceError("Internal parser error: unknown node.")


def _validate_result_bounds(node: _Node) -> None:
    """Reject expressions whose worst-case result exceeds the limit.

    Bounds are computed from the AST without drawing random values, so
    a rejected expression never advances the game RNG.
    """
    low, high = _bounds(node)
    if max(abs(low), abs(high)) > MAX_ABS_RESULT:
        raise DiceError("Expression result is too large.")


def _bounds(node: _Node) -> tuple[int, int]:
    """Return conservative inclusive min/max values for ``node``."""
    if isinstance(node, _Literal):
        return node.value, node.value
    if isinstance(node, _Dice):
        return node.count, node.count * node.sides
    if isinstance(node, _RangeCall):
        return node.low, node.high
    if isinstance(node, _UnaryMinus):
        low, high = _bounds(node.operand)
        bounded = (-high, -low)
        _reject_if_out_of_range(bounded)
        return bounded
    if isinstance(node, _Binary):
        left_low, left_high = _bounds(node.left)
        right_low, right_high = _bounds(node.right)
        if node.op == "+":
            bounded = (left_low + right_low, left_high + right_high)
        elif node.op == "-":
            bounded = (left_low - right_high, left_high - right_low)
        else:
            products = (
                left_low * right_low,
                left_low * right_high,
                left_high * right_low,
                left_high * right_high,
            )
            bounded = (min(products), max(products))
        _reject_if_out_of_range(bounded)
        return bounded
    raise DiceError("Internal parser error: unknown node.")


def _reject_if_out_of_range(bounds: tuple[int, int]) -> None:
    low, high = bounds
    if max(abs(low), abs(high)) > MAX_ABS_RESULT:
        raise DiceError("Expression result is too large.")
