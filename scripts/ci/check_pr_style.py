"""Run the diff-scoped style rules on lines the pull request adds since <base>."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_style_invariants import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(["--diff-only", "--base", sys.argv[1]]))
