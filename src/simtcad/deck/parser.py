"""Native SimTCAD command-file parser (.otd device deck & .ots structure deck).

Original SimTCAD grammar inspired by industry TCAD workflows:
  - Workbench-style @param@ parameter substitution before lexing
  - Device deck (.otd): section blocks Workspace{}, Terminal{}, Models{}, Numerics{}, Output{}, Sequence{}
  - Structure deck (.ots): sequential commands region, contact, profile, refine, build_mesh
  - Helpful line/column error messages on malformed syntax or unknown keywords
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


class DeckParseError(ValueError):
    """Syntax or semantic error in an SimTCAD command deck, with line and column info."""

    def __init__(self, message: str, line: int = 1, col: int = 1) -> None:
        self.line = line
        self.col = col
        super().__init__(f"Line {line}, Col {col}: {message}")


_PARAM_RE = re.compile(r"@([A-Za-z_][A-Za-z0-9_]*)@")


def substitute_params(text: str, params: dict[str, Any] | None = None) -> str:
    """Substitute workbench-style @param@ placeholders in a command deck."""
    params = params or {}

    def _repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in params:
            # Compute line/col for clear diagnostics
            pos = match.start()
            line = text.count("\n", 0, pos) + 1
            col = pos - text.rfind("\n", 0, pos)
            raise DeckParseError(f"Unresolved workbench parameter '@{name}@'", line, col)
        return str(params[name])

    return _PARAM_RE.sub(_repl, text)


@dataclass
class Token:
    kind: str  # IDENT, NUMBER, STRING, LBRACE, RBRACE, LPAREN, RPAREN, EQUALS, COMMA, NEWLINE, EOF
    value: str
    line: int
    col: int


_TOKEN_SPEC = [
    ("COMMENT", r"#[^\n]*|//[^\n]*"),
    ("STRING", r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''),
    ("NUMBER", r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_.-]*"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("EQUALS", r"="),
    ("COMMA", r","),
    ("NEWLINE", r"\n"),
    ("SKIP", r"[ \t\r;]+"),
    ("MISMATCH", r"."),
]
_MASTER_RE = re.compile("|".join(f"(?P<{k}>{p})" for k, p in _TOKEN_SPEC))


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    line = 1
    line_start = 0
    for m in _MASTER_RE.finditer(text):
        kind = m.lastgroup or "MISMATCH"
        val = m.group()
        col = m.start() - line_start + 1
        if kind == "NEWLINE":
            tokens.append(Token("NEWLINE", "\n", line, col))
            line += 1
            line_start = m.end()
        elif kind in ("SKIP", "COMMENT"):
            continue
        elif kind == "MISMATCH":
            raise DeckParseError(f"Unexpected character {val!r}", line, col)
        else:
            if kind == "STRING":
                val = val[1:-1]
            tokens.append(Token(kind, val, line, col))
    tokens.append(Token("EOF", "", line, 1))
    return tokens


def _coerce_value(tok: Token) -> Any:
    if tok.kind == "NUMBER":
        if "." in tok.value or "e" in tok.value or "E" in tok.value:
            return float(tok.value)
        return int(tok.value)
    if tok.kind == "STRING":
        return tok.value
    if tok.kind == "IDENT":
        low = tok.value.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return tok.value
    raise DeckParseError(f"Expected value, got {tok.kind} ({tok.value!r})", tok.line, tok.col)


class _Cursor:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, skip_newlines: bool = True) -> Token:
        i = self.pos
        if skip_newlines:
            while i < len(self.tokens) and self.tokens[i].kind == "NEWLINE":
                i += 1
        return self.tokens[i]

    def next(self, skip_newlines: bool = True) -> Token:
        if skip_newlines:
            while self.pos < len(self.tokens) and self.tokens[self.pos].kind == "NEWLINE":
                self.pos += 1
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind: str, skip_newlines: bool = True) -> Token:
        tok = self.next(skip_newlines=skip_newlines)
        if tok.kind != kind:
            raise DeckParseError(f"Expected {kind}, got {tok.kind} ({tok.value!r})", tok.line, tok.col)
        return tok

    def parse_value(self) -> Any:
        tok = self.peek()
        if tok.kind == "LPAREN":
            self.next()
            items = []
            while self.peek().kind != "RPAREN":
                items.append(self.parse_value())
                if self.peek().kind == "COMMA":
                    self.next()
            self.expect("RPAREN")
            return tuple(items)
        return _coerce_value(self.next())


@dataclass
class RampStep:
    terminal: str
    start: float
    stop: float
    steps: int
    equations: list[str] = field(default_factory=lambda: ["Poisson", "Electron", "Hole"])
    fixed_biases: dict[str, float] = field(default_factory=dict)


@dataclass
class DeviceDeck:
    """Parsed SimTCAD Device Deck (.otd)."""

    workspace: dict[str, Any] = field(default_factory=dict)
    terminals: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    numerics: dict[str, Any] = field(default_factory=dict)
    traps: dict[str, dict[str, Any]] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    sequence: list[dict[str, Any]] = field(default_factory=list)


_VALID_DEVICE_SECTIONS = {"Workspace", "Terminal", "Models", "Traps", "Numerics", "Output", "Sequence"}


def _parse_kv_block(cur: _Cursor) -> dict[str, Any]:
    cur.expect("LBRACE")
    data: dict[str, Any] = {}
    while cur.peek().kind != "RBRACE":
        if cur.peek().kind == "COMMA":
            cur.next()
            continue
        key_tok = cur.expect("IDENT")
        if cur.peek().kind == "EQUALS":
            cur.next()
            data[key_tok.value] = cur.parse_value()
        elif cur.peek().kind == "LBRACE":
            # Nested block (e.g., Terminal { contact "gate" { ... } })
            data[key_tok.value] = _parse_kv_block(cur)
        else:
            # Flag-style keyword inside block
            data[key_tok.value] = True
    cur.expect("RBRACE")
    return data


def _parse_terminal_block(cur: _Cursor) -> dict[str, dict[str, Any]]:
    cur.expect("LBRACE")
    terms: dict[str, dict[str, Any]] = {}
    while cur.peek().kind != "RBRACE":
        cur.expect("LBRACE") if cur.peek().kind == "LBRACE" else None
        # Allow either:  name = "gate" ...  inside { ... }  OR  gate { bias = 0.0 }
        tok = cur.peek()
        if tok.kind in ("IDENT", "STRING"):
            name_tok = cur.next()
            if cur.peek().kind == "LBRACE":
                terms[name_tok.value] = _parse_kv_block(cur)
            elif cur.peek().kind == "EQUALS":
                # Single-terminal block: { name = "anode" bias = 0.0 }
                cur.next()
                val = cur.parse_value()
                entry = {name_tok.value: val}
                while cur.peek().kind not in ("RBRACE", "EOF"):
                    k = cur.expect("IDENT").value
                    cur.expect("EQUALS")
                    entry[k] = cur.parse_value()
                tname = str(entry.pop("name", "contact"))
                terms[tname] = entry
            else:
                raise DeckParseError(
                    f"Expected '{{' or '=' after terminal identifier {name_tok.value!r}",
                    tok.line,
                    tok.col,
                )
        else:
            raise DeckParseError(f"Unexpected token {tok.value!r} in Terminal block", tok.line, tok.col)
    cur.expect("RBRACE")
    return terms


def _parse_sequence_block(cur: _Cursor) -> list[dict[str, Any]]:
    cur.expect("LBRACE")
    steps: list[dict[str, Any]] = []
    while cur.peek().kind != "RBRACE":
        cmd = cur.expect("IDENT")
        if cmd.value == "Equilibrium":
            cur.expect("LBRACE")
            eqs = []
            while cur.peek().kind != "RBRACE":
                eqs.append(cur.expect("IDENT").value)
            cur.expect("RBRACE")
            steps.append({"op": "Equilibrium", "equations": eqs})
        elif cmd.value == "Coupled":
            cur.expect("LBRACE")
            eqs = []
            while cur.peek().kind != "RBRACE":
                eqs.append(cur.expect("IDENT").value)
            cur.expect("RBRACE")
            steps.append({"op": "Coupled", "equations": eqs})
        elif cmd.value == "Bias":
            args = _parse_paren_kwargs(cur)
            steps.append({"op": "Bias", **args})
        elif cmd.value == "Ramp":
            args = _parse_paren_kwargs(cur)
            body_eqs = ["Poisson", "Electron", "Hole"]
            if cur.peek().kind == "LBRACE":
                cur.expect("LBRACE")
                if cur.peek().kind == "IDENT" and cur.peek().value == "Coupled":
                    cur.next()
                    cur.expect("LBRACE")
                    body_eqs = []
                    while cur.peek().kind != "RBRACE":
                        body_eqs.append(cur.expect("IDENT").value)
                    cur.expect("RBRACE")
                cur.expect("RBRACE")
            steps.append({"op": "Ramp", "equations": body_eqs, **args})
        elif cmd.value == "Transient":
            args = _parse_paren_kwargs(cur)
            body_eqs = ["Poisson", "Electron", "Hole"]
            if cur.peek().kind == "LBRACE":
                cur.expect("LBRACE")
                if cur.peek().kind == "IDENT" and cur.peek().value == "Coupled":
                    cur.next()
                    cur.expect("LBRACE")
                    body_eqs = []
                    while cur.peek().kind != "RBRACE":
                        body_eqs.append(cur.expect("IDENT").value)
                    cur.expect("RBRACE")
                cur.expect("RBRACE")
            steps.append({"op": "Transient", "equations": body_eqs, **args})
        elif cmd.value == "AC":
            args = _parse_paren_kwargs(cur)
            body_eqs = ["Poisson", "Electron", "Hole"]
            if cur.peek().kind == "LBRACE":
                cur.expect("LBRACE")
                if cur.peek().kind == "IDENT" and cur.peek().value == "Coupled":
                    cur.next()
                    cur.expect("LBRACE")
                    body_eqs = []
                    while cur.peek().kind != "RBRACE":
                        body_eqs.append(cur.expect("IDENT").value)
                    cur.expect("RBRACE")
                cur.expect("RBRACE")
            steps.append({"op": "AC", "equations": body_eqs, **args})
        else:
            raise DeckParseError(
                f"Unknown Sequence command {cmd.value!r} (expected Equilibrium, Coupled, Bias, Ramp, Transient, or AC)",
                cmd.line,
                cmd.col,
            )
    cur.expect("RBRACE")
    return steps


def _parse_paren_kwargs(cur: _Cursor) -> dict[str, Any]:
    cur.expect("LPAREN")
    kwargs: dict[str, Any] = {}
    while cur.peek().kind != "RPAREN":
        k = cur.expect("IDENT").value
        cur.expect("EQUALS")
        kwargs[k] = cur.parse_value()
        if cur.peek().kind == "COMMA":
            cur.next()
    cur.expect("RPAREN")
    return kwargs


def parse_device_deck(text: str, params: dict[str, Any] | None = None) -> DeviceDeck:
    """Parse an SimTCAD Device Deck (.otd) string into a DeviceDeck object."""
    expanded = substitute_params(text, params)
    tokens = tokenize(expanded)
    cur = _Cursor(tokens)
    deck = DeviceDeck()

    while cur.peek().kind != "EOF":
        sec = cur.expect("IDENT")
        if sec.value not in _VALID_DEVICE_SECTIONS:
            raise DeckParseError(
                f"Unknown section {sec.value!r}. Valid sections: {sorted(_VALID_DEVICE_SECTIONS)}",
                sec.line,
                sec.col,
            )
        if sec.value == "Workspace":
            deck.workspace.update(_parse_kv_block(cur))
        elif sec.value == "Terminal":
            deck.terminals.update(_parse_terminal_block(cur))
        elif sec.value == "Models":
            deck.models.update(_parse_kv_block(cur))
        elif sec.value == "Traps":
            deck.traps.update(_parse_terminal_block(cur))
        elif sec.value == "Numerics":
            deck.numerics.update(_parse_kv_block(cur))
        elif sec.value == "Output":
            cur.expect("LBRACE")
            while cur.peek().kind != "RBRACE":
                tok = cur.next()
                if tok.kind in ("IDENT", "STRING"):
                    deck.outputs.append(tok.value)
                elif tok.kind == "COMMA":
                    continue
                else:
                    raise DeckParseError(f"Unexpected token {tok.value!r} in Output block", tok.line, tok.col)
            cur.expect("RBRACE")
        elif sec.value == "Sequence":
            deck.sequence.extend(_parse_sequence_block(cur))
    return deck


@dataclass
class StructureDeck:
    """Parsed SimTCAD Structure Deck (.ots) with sequential geometry/doping/mesh commands."""

    dim: int = 2
    regions: list[dict[str, Any]] = field(default_factory=list)
    contacts: list[dict[str, Any]] = field(default_factory=list)
    profiles: list[dict[str, Any]] = field(default_factory=list)
    refinements: list[dict[str, Any]] = field(default_factory=list)
    mesh_spec: dict[str, Any] = field(default_factory=dict)


_VALID_STRUCTURE_CMDS = {"dim", "region", "contact", "profile", "refine", "build_mesh"}


def parse_structure_deck(text: str, params: dict[str, Any] | None = None) -> StructureDeck:
    """Parse an SimTCAD Structure Deck (.ots) with sequential commands."""
    expanded = substitute_params(text, params)
    tokens = tokenize(expanded)
    cur = _Cursor(tokens)
    sdeck = StructureDeck()

    while cur.peek().kind != "EOF":
        cmd = cur.expect("IDENT")
        if cmd.value not in _VALID_STRUCTURE_CMDS:
            raise DeckParseError(
                f"Unknown structure command {cmd.value!r}. Valid commands: {sorted(_VALID_STRUCTURE_CMDS)}",
                cmd.line,
                cmd.col,
            )
        if cmd.value == "dim":
            if cur.peek(skip_newlines=False).kind == "EQUALS":
                cur.next(skip_newlines=False)
            tok = cur.next(skip_newlines=False)
            dim_val = int(_coerce_value(tok))
            if dim_val not in (2, 3):
                raise DeckParseError(f"Unsupported dimension {dim_val!r} (expected 2 or 3)", tok.line, tok.col)
            sdeck.dim = dim_val
            continue

        entry: dict[str, Any] = {}
        # Optional positional name string
        if cur.peek(skip_newlines=False).kind == "STRING":
            entry["name"] = cur.next(skip_newlines=False).value

        while cur.peek(skip_newlines=False).kind not in ("NEWLINE", "EOF"):
            key_tok = cur.expect("IDENT", skip_newlines=False)
            cur.expect("EQUALS", skip_newlines=False)
            entry[key_tok.value] = cur.parse_value()

        if cmd.value == "region":
            sdeck.regions.append(entry)
        elif cmd.value == "contact":
            sdeck.contacts.append(entry)
        elif cmd.value == "profile":
            sdeck.profiles.append(entry)
        elif cmd.value == "refine":
            sdeck.refinements.append(entry)
        elif cmd.value == "build_mesh":
            sdeck.mesh_spec.update(entry)
    return sdeck
