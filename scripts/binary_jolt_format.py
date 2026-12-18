"""Read the verifier's format epoch from a source checkout."""

import re
from functools import lru_cache
from pathlib import Path

if __package__:
    from .rust_tokens import rust_tokens
else:
    from rust_tokens import rust_tokens


EPOCH_OWNER = Path("crates/binary-jolt-verifier/src/format.rs")


def format_epoch(root: Path) -> int:
    return _parse_epoch((root / EPOCH_OWNER).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _parse_epoch(source: str) -> int:
    tokens = rust_tokens(source)
    declarations = [i for i, (keyword, name) in enumerate(zip(tokens, tokens[1:]))
                    if (keyword.kind, keyword.value) == ("identifier", "const")
                    and (name.kind, name.value) == ("identifier", "FORMAT_EPOCH")]
    if len(declarations) != 1 or declarations[0] == 0:
        raise ValueError(f"expected one public FORMAT_EPOCH declaration in {EPOCH_OWNER}")
    start = tokens[declarations[0] - 1].start
    declaration = re.match(r"pub const FORMAT_EPOCH: u32 = (0|[1-9][0-9]*);", source[start:])
    if declaration is None or int(declaration[1]) >= 1 << 32:
        raise ValueError(f"invalid FORMAT_EPOCH declaration in {EPOCH_OWNER}")
    return int(declaration[1])
