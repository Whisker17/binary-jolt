"""Stream Chrome traces with 64 KiB reads and at most 128-character span fields."""

import json
import math

BUFFER_SIZE = 64 * 1024
MAX_FIELD_CHARS = 128


class _JSONStream:
    def __init__(self, source):
        self.source = source
        self.buffer = ""
        self.position = 0
        self.eof = False

    def fill(self):
        self.buffer = self.buffer[self.position:]
        self.position = 0
        text = self.source.read(BUFFER_SIZE)
        self.eof = not text
        self.buffer += text
        return bool(text)

    def peek(self):
        while self.position == len(self.buffer) and not self.eof:
            self.fill()
        return self.buffer[self.position:self.position + 1]

    def take(self):
        value = self.peek()
        if not value:
            raise ValueError("unexpected end of JSON")
        self.position += 1
        return value

    def space(self):
        while self.peek() and self.peek() in " \t\r\n":
            self.position += 1

    def expect(self, character):
        self.space()
        if self.take() != character:
            raise ValueError(f"expected {character!r} in JSON")

    def string(self, capture=0, reject_long=False):
        self.expect('"')
        result = ""
        escapes = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
                   "n": "\n", "r": "\r", "t": "\t"}
        while True:
            character = self.take()
            if character == '"':
                return result
            if character == "\\":
                escaped = self.take()
                if escaped == "u":
                    digits = "".join(self.take() for _ in range(4))
                    if any(c not in "0123456789abcdefABCDEF" for c in digits):
                        raise ValueError("invalid JSON Unicode escape")
                    character = chr(int(digits, 16))
                elif escaped in escapes:
                    character = escapes[escaped]
                else:
                    raise ValueError("invalid JSON escape")
            elif ord(character) < 32:
                raise ValueError("unescaped control character in JSON")
            if reject_long and len(result) == capture:
                raise ValueError(f"trace identity exceeds {capture} characters")
            if len(result) < capture:
                result += character

    def event(self):
        self.expect("{")
        value = {}
        self.space()
        if self.peek() == "}":
            self.take()
            return value
        while True:
            key = self.string(capture=5)
            self.expect(":")
            if key in ("name", "ph", "ts", "dur", "pid", "tid"):
                if key in value:
                    raise ValueError("duplicate trace event field")
                self.space()
                if self.peek() == '"':
                    if key in ("ts", "dur"):
                        raise ValueError(f"trace {key} must be numeric")
                    identity = key in ("pid", "tid")
                    value[key] = self.string(capture={"name": 1, "ph": 2}.get(key, MAX_FIELD_CHARS),
                                             reject_long=identity)
                else:
                    if key in ("name", "ph") or self.peek() not in "-0123456789" or not self.peek():
                        raise ValueError(f"invalid type for trace {key}")
                    value[key] = self.scalar()
            else:
                self.discard()
            self.space()
            separator = self.take()
            if separator == "}":
                return value
            if separator != ",":
                raise ValueError("invalid trace event separator")
            self.space()

    def scalar(self, capture=True):
        """Validate scalar grammar; retain only bounded fields that need a value."""
        self.space()
        token = []

        def consume():
            character = self.take()
            if capture:
                if len(token) == MAX_FIELD_CHARS:
                    raise ValueError(f"trace numeric field exceeds {MAX_FIELD_CHARS} characters")
                token.append(character)
            return character

        def digits():
            found = False
            while self.peek() and self.peek() in "0123456789":
                consume()
                found = True
            if not found:
                raise ValueError("missing digit in JSON number")

        literal = {"t": "true", "f": "false", "n": "null"}.get(self.peek())
        if literal:
            for character in literal:
                if consume() != character:
                    raise ValueError("invalid JSON literal")
        else:
            if self.peek() == "-":
                consume()
            if self.peek() == "0":
                consume()
            else:
                digits()
            if self.peek() == ".":
                consume()
                digits()
            if self.peek() and self.peek() in "eE":
                consume()
                if self.peek() and self.peek() in "+-":
                    consume()
                digits()
        if self.peek() and self.peek() not in " \t\r\n,]}":
            raise ValueError("invalid JSON scalar suffix")
        return json.loads("".join(token)) if capture else None

    def discard(self):
        """Check non-event metadata without building its containers or strings."""
        self.space()
        character = self.peek()
        if character == '"':
            self.string()
        elif character in ("{", "["):
            self.take()
            end = "}" if character == "{" else "]"
            self.space()
            if self.peek() == end:
                self.take()
                return
            while True:
                if character == "{":
                    self.string()
                    self.expect(":")
                self.discard()
                self.space()
                separator = self.take()
                if separator == end:
                    return
                if separator != ",":
                    raise ValueError("invalid JSON container separator")
                self.space()
        else:
            self.scalar(capture=False)

    def events(self, spans):
        self.expect("[")
        self.space()
        if self.peek() == "]":
            self.take()
            return
        while True:
            event = self.event()
            spans.observe(event)
            del event
            self.space()
            separator = self.take()
            if separator == "]":
                return
            if separator != ",":
                raise ValueError("invalid trace event separator")

    def trace(self, spans):
        self.space()
        if self.peek() == "[":
            self.events(spans)
        else:
            self.expect("{")
            found = False
            self.space()
            if self.peek() != "}":
                while True:
                    key = self.string(capture=len("traceEvents") + 1)
                    self.expect(":")
                    if key == "traceEvents":
                        if found:
                            raise ValueError("duplicate traceEvents field")
                        found = True
                        self.events(spans)
                    else:
                        self.discard()
                    self.space()
                    separator = self.take()
                    if separator == "}":
                        break
                    if separator != ",":
                        raise ValueError("invalid trace object separator")
                    self.space()
            else:
                self.take()
            if not found:
                raise ValueError("missing traceEvents array")
        self.space()
        if self.peek():
            raise ValueError("trailing data after trace JSON")


class _Spans:
    def __init__(self):
        self.open = {}
        self.completed = False

    def number(self, value):
        if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
            raise ValueError("trace time or duration must be finite and nonnegative")
        return value

    def observe(self, event):
        phase = event.get("ph")
        timestamp = self.number(event["ts"]) if "ts" in event else None
        if phase not in ("B", "E", "X"):
            return
        if timestamp is None:
            raise ValueError("execution event lacks a timestamp")
        if phase != "E" and (type(event.get("name")) is not str or not event["name"]):
            raise ValueError("execution span lacks a name")
        if phase == "X":
            self.number(event.get("dur"))
            self.completed = True
            return
        if any(type(event.get(key)) not in (int, str) for key in ("pid", "tid")):
            raise ValueError("B/E spans require process and thread ids")
        key = (event["pid"], event["tid"])
        stack = self.open.get(key)
        if stack and timestamp < stack[-1]:
            raise ValueError("timestamp regresses within an open thread stack")
        if phase == "B":
            self.open.setdefault(key, []).append(timestamp)
        else:
            if not stack:
                raise ValueError("unmatched E span")
            stack.pop()
            if stack:
                stack[-1] = timestamp
            else:
                del self.open[key]
            self.completed = True

    def finish(self):
        if self.open:
            raise ValueError("unfinished B span")
        if not self.completed:
            raise ValueError("trace contains no completed execution span")


def check_trace(path):
    try:
        with path.open(encoding="utf-8") as source:
            spans = _Spans()
            _JSONStream(source).trace(spans)
            spans.finish()
    except (OSError, UnicodeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(f"missing or incomplete Perfetto trace: {path}: {error}") from error
