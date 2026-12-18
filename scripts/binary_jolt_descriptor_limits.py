#!/usr/bin/env python3
"""Export Rust's descriptor implementation limits.

Run `python3 -B scripts/binary_jolt_descriptor_limits.py --write` after reviewing
changes to the limits; `--check` compares the export with the current values.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

if __package__:
    from .rust_tokens import rust_tokens
else:
    from rust_tokens import rust_tokens


ROOT = Path(__file__).resolve().parents[1]
EXPORT_PATH = Path("scripts/fixtures/registration_descriptor_limits.json")
STATEMENT_CAPS_OWNER = "crates/binary-jolt-verifier/src/admission/descriptor/production.rs"
STATEMENT_CAP_FIELDS = ("chunk_count_max", "advice_bytes_max", "public_io_words_max", "snapshot_bits_max")
OWNER_CONSTANTS = {
    "crates/binary-jolt-verifier/src/advice/mod.rs": (
        ("max_log_advice_words", "MAX_LOG_WORDS", "u8"),
    ),
    "crates/binary-jolt-verifier/src/commitment.rs": (
        ("max_log_image_words", "MAX_LOG_IMAGE_WORDS", "usize"),
        ("max_scheduled_log_rows", "MAX_SCHEDULED_LOG_ROWS", "usize"),
    ),
    STATEMENT_CAPS_OWNER: (),
    "crates/binary-jolt-verifier/src/snapshot.rs": ((None, "SNAPSHOT_BITS_MAX", "u8"),),
    "crates/binary-jolt-verifier/src/join.rs": ((None, "MAX_EXECUTION_CHUNKS", "u32"),),
    "crates/binary-jolt-verifier/src/admission/bounds.rs": (
        (None, "MAX_PUBLIC_IO_WORDS", "u128"),
        ("max_compilation_tiles", "MAX_COMPILATION_TILES", "u128"),
        ("max_compilation_coefficient_entries", "MAX_COMPILATION_COEFFICIENT_ENTRIES", "u128"),
        ("max_pointer_read_entries", "MAX_POINTER_READ_ENTRIES", "u128"),
    ),
}


class LimitsExportError(ValueError):
    """The Rust limits cannot be read or their export needs regeneration."""


@dataclass(frozen=True)
class DescriptorLimits:
    max_log_advice_words: int
    max_log_image_words: int
    max_scheduled_log_rows: int
    max_compilation_tiles: int
    max_compilation_coefficient_entries: int
    max_pointer_read_entries: int
    chunk_count_max: int
    advice_bytes_max: int
    public_io_words_max: int
    snapshot_bits_max: int


def _rust_integer(expression: str) -> int:
    try:
        node = ast.parse(expression.strip(), mode="eval").body
    except SyntaxError as error:
        raise LimitsExportError("unsupported Rust limit expression") from error
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif (isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift)
          and isinstance(node.left, ast.Constant) and type(node.left.value) is int
          and isinstance(node.right, ast.Constant) and type(node.right.value) is int
          and 0 <= node.right.value < 128):
        value = node.left.value << node.right.value
    else:
        raise LimitsExportError("Rust limits must be integer literals or literal left shifts")
    if not 0 <= value < 1 << 128:
        raise LimitsExportError("Rust limit is outside the supported u128 range")
    return value


def _extract_const_tokens(tokens: list, name: str, rust_type: str, relative: str) -> list:
    matches = [
        index for index, token in enumerate(tokens[:-1])
        if token.kind == "identifier" and token.value == "const"
        and tokens[index + 1].kind == "identifier" and tokens[index + 1].value == name
    ]
    if len(matches) != 1:
        raise LimitsExportError(f"expected exactly one Rust owner for {name} in {relative}")
    start = matches[0]
    if [token.value for token in tokens[start:start + 5]] != ["const", name, ":", rust_type, "="]:
        raise LimitsExportError(f"unsupported Rust owner declaration for {name} in {relative}")
    end = next(
        (index for index in range(start + 5, len(tokens))
         if tokens[index].kind == "punctuation" and tokens[index].value == ";"),
        None,
    )
    if end is None:
        raise LimitsExportError(f"unterminated Rust owner declaration for {name} in {relative}")
    return tokens[start + 5:end]


def _statement_caps(root: Path, constants: dict[str, int]) -> dict[str, int]:
    source = (root / STATEMENT_CAPS_OWNER).read_text(encoding="utf-8")
    tokens = rust_tokens(source)
    expression = _extract_const_tokens(tokens, "MAX", "Self", STATEMENT_CAPS_OWNER)
    values = [token.value for token in expression]
    if values[:2] != ["Self", "{"] or values[-1:] != ["}"]:
        raise LimitsExportError("expected a StatementCaps::MAX struct literal")
    caps = {}
    for member in " ".join(values[2:-1]).removesuffix(" ,").split(","):
        field, separator, value = member.partition(":")
        field = field.strip()
        if not separator or field not in STATEMENT_CAP_FIELDS or field in caps:
            raise LimitsExportError("unexpected StatementCaps::MAX field")
        value = re.sub(r"\s+as\s+u(?:8|32|64)\s*$", "", value)
        value = re.sub(r"\b[A-Z][A-Z_0-9]*\b", lambda m: str(constants.get(m[0], m[0])), value)
        caps[field] = _rust_integer(re.sub(r"\s+", "", value))
    if caps.keys() != set(STATEMENT_CAP_FIELDS):
        raise LimitsExportError("missing StatementCaps::MAX field")
    return caps


def build_export(root: Path) -> dict:
    limits = {}
    rust_constants = {}
    for relative, constants in OWNER_CONSTANTS.items():
        if not constants:
            continue
        source = (root / relative).read_text(encoding="utf-8")
        tokens = rust_tokens(source)
        for field, name, rust_type in constants:
            expr_tokens = _extract_const_tokens(tokens, name, rust_type, relative)
            expression = "".join(source[token.start:token.end] for token in expr_tokens)
            value = _rust_integer(expression)
            rust_constants[name] = value
            if field is not None:
                limits[field] = value
    limits.update(_statement_caps(root, rust_constants))
    return {"limits": asdict(DescriptorLimits(**limits))}


def load_limits(root: Path | None = None) -> DescriptorLimits:
    root = ROOT if root is None else root
    try:
        exported = json.loads((root / EXPORT_PATH).read_text())
        current = build_export(root)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise LimitsExportError("cannot read descriptor limits and their Rust owners") from error
    if exported != current:
        raise LimitsExportError(
            "stale descriptor limits; review Rust changes, then run "
            "python3 -B scripts/binary_jolt_descriptor_limits.py --write"
        )
    return DescriptorLimits(**current["limits"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        if args.write:
            (ROOT / EXPORT_PATH).write_text(json.dumps(build_export(ROOT), indent=2) + "\n")
        else:
            load_limits()
    except (OSError, LimitsExportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
