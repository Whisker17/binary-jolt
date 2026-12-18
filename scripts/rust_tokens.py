"""Tokenize Rust source for source inspection scripts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    start: int = 0
    end: int = 0


def is_rust_ident_start(ch: str) -> bool:
    """Return True if `ch` can start a Rust identifier (UAX #31 XID_Start or `_`)."""
    return len(ch) == 1 and ch.isidentifier()


def is_rust_ident_continue(ch: str) -> bool:
    """Return True if `ch` can continue a Rust identifier (UAX #31 XID_Continue)."""
    return len(ch) == 1 and ("a" + ch).isidentifier()


def _quoted(text: str, start: int) -> tuple[int, str | None]:
    """Read a Rust ordinary string, decoding only valid string escapes."""
    position = start + 1
    value = []
    valid = True
    escapes = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", '"': '"', "'": "'", "\\": "\\"}
    while position < len(text):
        char = text[position]
        position += 1
        if char == '"':
            return position, "".join(value) if valid else None
        if char != "\\":
            value.append(char)
            continue
        if position == len(text):
            break
        escape = text[position]
        position += 1
        if escape in escapes:
            value.append(escapes[escape])
        elif escape in "\r\n":
            while position < len(text) and text[position].isspace():
                position += 1
        elif escape == "x":
            digits = text[position:position + 2]
            try:
                code = int(digits, 16)
                if len(digits) != 2 or code > 127:
                    raise ValueError
                value.append(chr(code))
            except ValueError:
                valid = False
            position += len(digits)
        elif escape == "u" and text[position:position + 1] == "{":
            close = text.find("}", position + 1)
            if close == -1:
                return len(text), None
            try:
                digits = text[position + 1:close].replace("_", "")
                code = int(digits, 16)
                if not 1 <= len(digits) <= 6 or 0xD800 <= code <= 0xDFFF:
                    raise ValueError
                value.append(chr(code))
            except (ValueError, OverflowError):
                valid = False
            position = close + 1
        else:
            valid = False
    return len(text), None


def _raw_string(text: str, start: int) -> tuple[int, str | None] | None:
    if text[start:start + 1] != "r":
        return None
    quote = start + 1
    while text[quote:quote + 1] == "#":
        quote += 1
    if text[quote:quote + 1] != '"':
        return None
    ending = '"' + text[start + 1:quote]
    close = text.find(ending, quote + 1)
    if close == -1:
        return len(text), None
    return close + len(ending), text[quote + 1:close]


def _char_end(text: str, start: int) -> int | None:
    """Recognize character literals without swallowing Rust lifetimes."""
    position = start + 1
    if position >= len(text) or text[position] in "\r\n'":
        return None
    if text[position] == "\\":
        position += 1
        if text[position:position + 1] == "u" and text[position + 1:position + 2] == "{":
            close = text.find("}", position + 2)
            if close == -1:
                return None
            position = close + 1
        elif text[position:position + 1] == "x":
            position += 3
        else:
            position += 1
    else:
        position += 1
    if text[position:position + 1] == "'":
        return position + 1
    return None


def rust_tokens(text: str) -> list[Token]:
    tokens = []
    position = 0
    line = 1
    while position < len(text):
        start = position
        start_line = line
        char = text[position]
        token = None
        if char.isspace():
            position += 1
        elif text.startswith("//", position):
            end = text.find("\n", position + 2)
            position = len(text) if end == -1 else end
        elif text.startswith("/*", position):
            depth = 1
            position += 2
            while position < len(text) and depth:
                if text.startswith("/*", position):
                    depth += 1
                    position += 2
                elif text.startswith("*/", position):
                    depth -= 1
                    position += 2
                else:
                    position += 1
        elif char == '"':
            position, value = _quoted(text, position)
            token = Token("string" if value is not None else "invalid", value or "", line)
        elif (raw := _raw_string(text, position)) is not None:
            position, value = raw
            token = Token("string" if value is not None else "invalid", value or "", line)
        elif char in "bc" and text[position + 1:position + 2] == '"':
            position, _ = _quoted(text, position + 1)
            token = Token("other", "byte/C string", line)
        elif char in "bc" and (raw := _raw_string(text, position + 1)) is not None:
            position, _ = raw
            token = Token("other", "raw byte/C string", line)
        elif char == "'" and (end := _char_end(text, position)) is not None:
            position = end
            token = Token("other", "character", line)
        elif char == "b" and text[position + 1:position + 2] == "'" and (end := _char_end(text, position + 1)) is not None:
            position = end
            token = Token("other", "byte character", line)
        elif is_rust_ident_start(char):
            position += 1
            if text.startswith("r#", start):
                position += 1
            while position < len(text) and is_rust_ident_continue(text[position]):
                position += 1
            value = text[start:position]
            token = Token("identifier", value.removeprefix("r#"), line)
        else:
            position += 1
            token = Token("punctuation", char, line)
        line += text[start:position].count("\n")
        if token is not None:
            tokens.append(Token(token.kind, token.value, start_line, start, position))
    return tokens
