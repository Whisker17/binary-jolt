import re
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))
import check_specs_index  # noqa: E402


def _spec(title: str, *rows: tuple[str, str], body: str = "") -> str:
    table = "\n".join(["| Field | Value |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)])
    return f"# {title}\n\n{table}\n" + (f"\n{body}\n" if body else "")


class CheckSpecsIndexTests(unittest.TestCase):
    def _assert_diagnostic(self, errors: list[str], *parts: str) -> None:
        """Assert that one diagnostic names every part: the affected entries and the rejection reason."""
        self.assertTrue(any(all(part in error for part in parts) for error in errors), (parts, errors))

    @staticmethod
    def _write_files(root: Path, files: dict[str, str]) -> None:
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    # keep: (c) valid active, archived, and partial-amendment fixtures pass the checker.
    def test_accepts_valid_index_archive_tables_and_partial_amendments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "# Index\n\n"
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | Supersedes `specs/archive/superseded/old_a.md` |\n"
                        "| [b.md](b.md) | `current` | B | — |\n\n"
                        "## Archive Summary (`specs/archive/`)\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/old_a.md](archive/superseded/old_a.md) | `superseded-by: specs/a.md` | [specs/a.md](a.md) |\n"
                        "| [archive/superseded/old_d.md](archive/superseded/old_d.md) | `superseded-by: docs/new.md` | [docs/new.md](../docs/new.md) |\n\n"
                        "### Retired Binary Jolt Specs (`specs/archive/retired/`)\n\n"
                        "| Spec | Status | Notes |\n"
                        "|---|---|---|\n"
                        "| [archive/retired/ret.md](archive/retired/ret.md) | `retired` | Retired |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/old_a.md`")),
                    "specs/b.md": _spec("B", ("Status", "current")),
                    "specs/archive/superseded/old_a.md": _spec("Old A", ("Status", "superseded-by: specs/a.md")),
                    "specs/archive/superseded/old_d.md": _spec("Old D", ("Status", "superseded-by: docs/new.md")),
                    "specs/archive/retired/ret.md": _spec("Ret", ("Status", "retired")),
                    "docs/new.md": _spec(
                        "New",
                        ("Status", "draft"),
                        (
                            "Supersedes",
                            "`specs/archive/superseded/old_d.md` (whole draft), "
                            "the two-slot parts of `specs/b.md` §13.1",
                        ),
                    ),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

    # keep: (c) checker rejects unlisted specs, duplicate rows, invalid status, and mismatched Supersession.
    def test_rejects_unlisted_duplicates_invalid_status_and_index_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "# Index\n\n"
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `bogus` | A | — |\n"
                        "| [a.md](a.md) | `bogus` | A dup | — |\n"
                        "| [c.md](c.md) | `current` | C | — |\n\n"
                        "## Archive Summary (`specs/archive/`)\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/old.md](archive/superseded/old.md) | `superseded-by: specs/c.md` | [specs/c.md](c.md) |\n"
                        "| [archive/superseded/old.md](archive/superseded/old.md) | `superseded-by: specs/c.md` | [specs/c.md](c.md) |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "bogus")),
                    "specs/b.md": _spec("B", ("Status", "current")),
                    "specs/c.md": _spec("C", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/old.md`")),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/c.md")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "duplicate Active Specifications entry", "a.md")
            self._assert_diagnostic(errors, "duplicate Superseded archive entry", "archive/superseded/old.md")
            self._assert_diagnostic(errors, "specs/b.md", "is not listed in specs/INDEX.md")
            self._assert_diagnostic(errors, "specs/a.md", "invalid status", "bogus")
            self._assert_diagnostic(errors, "specs/c.md", "Supersession column", "does not match")

    # keep: (c) checker rejects missing, wrong-status, and broken-target archive summary entries.
    def test_rejects_missing_and_wrong_archive_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "# Index\n\n"
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n\n"
                        "## Archive Summary (`specs/archive/`)\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/bad_link.md](archive/superseded/bad_link.md) | `superseded-by: docs/new.md` | [wrong](../docs/wrong.md) |\n\n"
                        "### Retired Binary Jolt Specs (`specs/archive/retired/`)\n\n"
                        "| Spec | Status | Notes |\n"
                        "|---|---|---|\n"
                        "| [archive/retired/wrong_status.md](archive/retired/wrong_status.md) | `retired` | Note |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current")),
                    "specs/archive/superseded/missing.md": _spec("M", ("Status", "superseded-by: docs/new.md")),
                    "specs/archive/superseded/bad_link.md": _spec("BL", ("Status", "superseded-by: docs/new.md")),
                    "specs/archive/retired/missing_ret.md": _spec("MR", ("Status", "retired")),
                    "specs/archive/retired/wrong_status.md": _spec("WS", ("Status", "current")),
                    "docs/new.md": _spec(
                        "New",
                        ("Status", "draft"),
                        ("Supersedes", "`specs/archive/superseded/missing.md`, `specs/archive/superseded/bad_link.md`"),
                    ),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/archive/superseded/missing.md", "is not listed")
            self._assert_diagnostic(errors, "specs/archive/retired/missing_ret.md", "is not listed")
            self._assert_diagnostic(errors, "Target link", "../docs/wrong.md", "does not resolve", "docs/new.md")
            self._assert_diagnostic(errors, "archived under specs/archive/retired/", "current")

    # keep: (c) checker rejects one-way superseded-by and one-way Supersedes in both specs and docs.
    def test_rejects_one_way_supersession_in_both_directions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "# Index\n\n"
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | Supersedes `specs/archive/superseded/unmarked_by_spec.md` |\n"
                        "| [b.md](b.md) | `current` | B | — |\n\n"
                        "## Archive Summary (`specs/archive/`)\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/one_way_old.md](archive/superseded/one_way_old.md) | `superseded-by: docs/no_backref.md` | [docs/no_backref.md](../docs/no_backref.md) |\n"
                        "| [archive/superseded/unmarked_by_spec.md](archive/superseded/unmarked_by_spec.md) | `superseded-by: docs/other.md` | [docs/other.md](../docs/other.md) |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/unmarked_by_spec.md`")),
                    "specs/b.md": _spec("B", ("Status", "current")),
                    "specs/archive/superseded/one_way_old.md": _spec("Old", ("Status", "superseded-by: docs/no_backref.md")),
                    "specs/archive/superseded/unmarked_by_spec.md": _spec("Other", ("Status", "superseded-by: docs/other.md")),
                    "docs/no_backref.md": _spec("No backref", ("Status", "draft")),
                    "docs/other.md": _spec(
                        "Other",
                        ("Status", "draft"),
                        ("Supersedes", "`specs/archive/superseded/unmarked_by_spec.md`, `specs/b.md`, `specs/missing.md`"),
                    ),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/archive/superseded/one_way_old.md", "docs/no_backref.md", "does not list")
            self._assert_diagnostic(
                errors, "specs/a.md", "specs/archive/superseded/unmarked_by_spec.md", "has status", "superseded-by: docs/other.md"
            )
            self._assert_diagnostic(errors, "docs/other.md", "specs/b.md", "has status", "current")
            self._assert_diagnostic(errors, "docs/other.md", "specs/missing.md", "does not exist")

    # keep: (c) duplicate GFM rows missing a trailing pipe are still caught as duplicates.
    def test_rejects_duplicate_row_without_trailing_pipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [a.md](a.md) | `current` | A dup | —\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(errors), errors)
            self._assert_diagnostic(errors, "duplicate Active Specifications entry", "a.md")

    # keep: (a) a tree whose only spec file is TEMPLATE.md passes with an index that lists nothing.
    def test_accepts_template_only_tree_with_an_index_without_entries(self) -> None:
        indexes = {
            "empty": "",
            "title": "# Binary Jolt Specifications Index\n\nNo specification is active.\n",
            "empty table": (
                "# Index\n\n## Active Specifications (`specs/`)\n\n"
                "| Spec | Status | Scope | Supersession |\n|---|---|---|---|\n"
            ),
        }
        for label, index in indexes.items():
            with self.subTest(index=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(root, {
                    "specs/INDEX.md": index,
                    "specs/TEMPLATE.md": _spec("Spec: [Feature Name]", ("Status", "proposed")),
                })
                self.assertEqual([], check_specs_index.check_specs_index(root))
                (root / "specs/new.md").write_text(_spec("New", ("Status", "proposed")), encoding="utf-8")
                errors = check_specs_index.check_specs_index(root)
                self._assert_diagnostic(errors, "specs/new.md", "not listed")

    # keep: (c) index sections without a valid GFM header and delimiter row are rejected.
    def test_rejects_missing_gfm_delimiter_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "Active Specifications", "missing a valid GFM table")

    # keep: (c) extra rows such as INDEX.md in the active table are rejected against exact inventory.
    def test_rejects_extra_index_row_in_active_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [INDEX.md](INDEX.md) | `current` | Index | — |\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(errors), errors)
            unexpected_row = re.compile(r"unexpected Active Specifications entry\W+INDEX\.md\b")
            self.assertTrue(any(unexpected_row.search(error) for error in errors), errors)

    # keep: (c) superseded archive Target cell rejects extra or dangling Markdown links.
    def test_rejects_archive_target_with_extra_broken_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | Supersedes `specs/archive/superseded/old.md` |\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/old.md](archive/superseded/old.md) | `superseded-by: specs/a.md` | [specs/a.md](a.md) [broken](missing.md) |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/old.md`")),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/archive/superseded/old.md", "Target cell must contain only the single reciprocal Markdown link")

    # keep: (c) relative Markdown supersession links enforce reciprocal status, Supersedes, and index entries.
    def test_rejects_relative_markdown_link_supersession_without_reciprocal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/old.md](archive/superseded/old.md) | `superseded-by: specs/b.md` | [specs/b.md](b.md) |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "[old.md](archive/superseded/old.md)")),
                    "specs/b.md": _spec("B", ("Status", "current"), ("Superseded by", "[a.md](a.md)")),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/b.md")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/a.md", "Supersession column", "does not match", "specs/archive/superseded/old.md")
            self._assert_diagnostic(errors, "specs/a.md", "specs/archive/superseded/old.md", "has status", "superseded-by: specs/b.md")
            self._assert_diagnostic(errors, "specs/b.md", "lists Superseded by specs/a.md", "has status", "current")
            self._assert_diagnostic(errors, "specs/b.md", "Superseded by specs/a.md", "does not list")

    # keep: (c) fragment links classify as partial amendments while whole-file links require full supersession.
    def test_distinguishes_fragment_amendment_from_whole_spec_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "[b.md](b.md#section-2)"), body="## Amendment"),
                    "specs/b.md": _spec("B", ("Status", "current"), ("Superseded by", "[a.md](a.md#amendment)"), body="## Section 2"),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            (root / "specs/a.md").write_text(
                _spec("A", ("Status", "current"), ("Supersedes", "[b.md](b.md), [missing.md](missing.md#sec)")),
                encoding="utf-8",
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/a.md", "Supersession column", "does not match", "specs/b.md")
            self._assert_diagnostic(errors, "specs/a.md", "lists Supersedes specs/b.md", "has status", "current")
            self._assert_diagnostic(errors, "specs/a.md", "specs/missing.md", "does not exist")

    _INDEX_HEAD = (
        "## Active Specifications (`specs/`)\n\n"
        "| Spec | Status | Scope | Supersession |\n"
        "|---|---|---|---|\n"
        "| [a.md](a.md) | `current` | A | Supersedes `specs/archive/superseded/old.md` |\n\n"
    )

    _SUPERSEDED_TABLE = (
        "| Spec | Status | Target |\n"
        "|---|---|---|\n"
        "| [archive/superseded/old.md](archive/superseded/old.md) | `superseded-by: specs/a.md` | [specs/a.md](a.md) |\n"
    )

    def _superseded_fixture(self, root: Path, superseded_block: str) -> list[str]:
        self._write_files(
            root,
            {
                "specs/INDEX.md": (
                    self._INDEX_HEAD
                    + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                    + superseded_block
                ),
                "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/old.md`")),
                "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
            },
        )
        return check_specs_index.check_specs_index(root)

    # keep: (c) a Superseded table inside a fenced code block is not a rendered table and is rejected.
    def test_rejects_superseded_table_inside_fenced_code_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual([], self._superseded_fixture(Path(tmp), self._SUPERSEDED_TABLE))
        for fence in ("```", "~~~~"):
            with self.subTest(fence=fence), tempfile.TemporaryDirectory() as tmp:
                errors = self._superseded_fixture(Path(tmp), f"{fence}\n{self._SUPERSEDED_TABLE}{fence}\n")
                self._assert_diagnostic(errors, "Superseded archive section", "missing a valid GFM table")

    # keep: (b) space+tab 4-column indentation and <pre> HTML blocks hide tables as non-rendered and are rejected.
    def test_rejects_space_tab_indented_and_pre_wrapped_tables(self) -> None:
        indented = "".join(f" \t{line}\n" for line in self._SUPERSEDED_TABLE.splitlines())
        cases = {
            "space_tab": indented,
            "pre_block": f"<pre>\n{self._SUPERSEDED_TABLE}</pre>\n",
            "div_no_blank": f"<div>\n{self._SUPERSEDED_TABLE}</div>\n",
        }
        for label, block in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                errors = self._superseded_fixture(Path(tmp), block)
                self._assert_diagnostic(errors, "Superseded archive section", "missing a valid GFM table")

    # keep: (b) a fenced Supersedes row is ignored by the metadata reader, while reordered Field/Value columns work.
    def test_rejects_fenced_metadata_row_and_accepts_reordered_metadata_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        self._INDEX_HEAD
                        + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        + self._SUPERSEDED_TABLE
                    ),
                    "specs/a.md": (
                        "# A\n\n"
                        "| Field | Value |\n"
                        "|---|---|\n"
                        "| Status | current |\n\n"
                        "```markdown\n"
                        "| Supersedes | `specs/archive/superseded/old.md` |\n"
                        "```\n\n"
                        "## Summary\n"
                    ),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/a.md", "Supersession column", "does not match", "specs/archive/superseded/old.md")
            self._assert_diagnostic(errors, "specs/archive/superseded/old.md", "specs/a.md", "does not list")

            (root / "specs/a.md").write_text(
                "# A\n\n| Value | Field |\n|---|---|\n| current | Status |\n| `specs/archive/superseded/old.md` | Supersedes |\n",
                encoding="utf-8",
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

    # keep: (b) an unclosed fence inside a list item closes at the list boundary before Active Specifications.
    def test_closes_unclosed_fence_inside_list_item_before_active_section(self) -> None:
        for preface in ("- Note:\n  ```\n  unclosed inside list\n\n", "- ```\n  unclosed on marker line\n\n"):
            with self.subTest(preface=preface), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            "# Index\n\n"
                            + preface
                            + self._INDEX_HEAD
                            + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                            + self._SUPERSEDED_TABLE
                        ),
                        "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/old.md`")),
                        "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                    },
                )
                self.assertEqual([], check_specs_index.check_specs_index(root))

    # keep: (c) columns bind by header name, so a column inserted before Target is rejected and Target is still checked.
    def test_rejects_extra_column_before_target_with_broken_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            errors = self._superseded_fixture(
                Path(tmp),
                "| Spec | Status | Notes | Target |\n"
                "|---|---|---|---|\n"
                "| [archive/superseded/old.md](archive/superseded/old.md) | `superseded-by: specs/a.md` | [specs/a.md](a.md) | [missing](missing.md) |\n",
            )
            self._assert_diagnostic(errors, "unexpected column", "Notes")
            self._assert_diagnostic(errors, "Target link", "missing.md", "does not resolve", "specs/a.md")

    # keep: (c) the active Supersession column binds by header name, not position.
    def test_rejects_extra_column_before_active_supersession(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Notes | Supersession |\n"
                        "|---|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | Supersedes `specs/archive/superseded/old.md` | — |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/old.md`")),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "unexpected column", "Notes")
            self._assert_diagnostic(errors, "specs/a.md", "Supersession column", "does not match")

    # keep: (b) escaped quotes, parenthesized titles, and bracketed angle-bracket links reach validation.
    def test_rejects_angle_and_titled_links_without_reciprocal(self) -> None:
        links = (
            "[b](<b.md>)",
            '[b](b.md "Title")',
            "[b](b.md 'Title')",
            r'[b](b.md "A \"quoted\" title")',
            r"[b](b.md 'A \'quoted\' title')",
            "[b](b.md (A title))",
            "[[b]](<b.md>)",
            "[outer [inner]](<b.md>)",
        )
        for link in links:
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            "## Active Specifications (`specs/`)\n\n"
                            "| Spec | Status | Scope | Supersession |\n"
                            "|---|---|---|---|\n"
                            "| [a.md](a.md) | `current` | A | — |\n"
                            "| [b.md](b.md) | `current` | B | — |\n"
                        ),
                        "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", link)),
                        "specs/b.md": _spec("B", ("Status", "current")),
                    },
                )
                errors = check_specs_index.check_specs_index(root)
                self._assert_diagnostic(errors, "specs/a.md", "lists Supersedes specs/b.md", "has status", "current")

    # keep: (b) escaped-title/paren-title/bracketed relative links to absent files and malformed links never vanish.
    def test_rejects_missing_and_malformed_links_in_supersession_cells(self) -> None:
        missing_links = (
            r'[missing](absent.md "A \"quoted\" title")',
            "[missing](absent.md (A title))",
            "[[label]](<absent.md>)",
        )
        for link in missing_links:
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            "## Active Specifications (`specs/`)\n\n"
                            "| Spec | Status | Scope | Supersession |\n"
                            "|---|---|---|---|\n"
                            "| [a.md](a.md) | `current` | A | — |\n"
                        ),
                        "specs/a.md": _spec("A", ("Status", "current")),
                        "docs/d.md": _spec("D", ("Status", "draft"), ("Supersedes", link)),
                    },
                )
                errors = check_specs_index.check_specs_index(root)
                self.assertEqual(1, len(errors), errors)
                self._assert_diagnostic(errors, "docs/d.md", "docs/absent.md", "does not exist")

        malformed = {
            '[missing](absent.md "unclosed': ("malformed or unsupported Markdown link syntax",),
            "[missing][ref]": ("malformed or unsupported Markdown link syntax",),
            "`absent.md`": ("unresolved relative Markdown reference", "absent.md"),
            '<a href="absent.md">missing</a>': ("unsupported HTML or autolink syntax",),
        }
        for cell, expected in malformed.items():
            with self.subTest(cell=cell), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            "## Active Specifications (`specs/`)\n\n"
                            "| Spec | Status | Scope | Supersession |\n"
                            "|---|---|---|---|\n"
                            "| [a.md](a.md) | `current` | A | — |\n"
                        ),
                        "specs/a.md": _spec("A", ("Status", "current")),
                        "docs/d.md": _spec("D", ("Status", "draft"), ("Supersedes", cell)),
                    },
                )
                errors = check_specs_index.check_specs_index(root)
                self._assert_diagnostic(errors, "docs/d.md", *expected)

    # keep: (b) arbitrary parenthetical qualifications and ambiguous whole/partial prose are rejected.
    def test_rejects_ambiguous_whole_or_partial_prose(self) -> None:
        cases = {
            "all sections of `specs/b.md` (whole spec)": ("unrecognized text", "all sections of"),
            "the whole of `specs/b.md`": ("unrecognized text",),
            "`specs/b.md` §2 (whole spec)": ("marked both whole and partial",),
            "Amends `specs/b.md` (whole spec)": ("marked both whole and partial",),
            "`specs/b.md` replaces nothing": ("unrecognized text", "replaces nothing"),
            "`specs/archive/superseded/old.md` (except §2)": ("unrecognized parenthetical", "(except §2)"),
            "`specs/archive/superseded/old.md` (unknown scope)": ("unrecognized parenthetical", "(unknown scope)"),
            "`specs/archive/superseded/old.md` (Nov 30, except §2)": ("disallowed scope qualification in dated note",),
            "`specs/archive/superseded/old.md`, except §2": ("disallowed scope exception", "except §2"),
            "Amends `specs/b.md` (except §2)": ("contradictory or ambiguous qualification", "(except §2)"),
        }
        for cell, expected in cases.items():
            with self.subTest(cell=cell), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            self._INDEX_HEAD.rstrip()
                            + "\n| [b.md](b.md) | `current` | B | — |\n\n"
                            + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                            + self._SUPERSEDED_TABLE
                        ),
                        "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", cell)),
                        "specs/b.md": _spec("B", ("Status", "current")),
                        "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                    },
                )
                errors = check_specs_index.check_specs_index(root)
                self._assert_diagnostic(errors, "specs/a.md", *expected)

    # keep: (c) the documented whole and partial prose forms pass with zero diagnostics.
    def test_accepts_documented_whole_and_partial_prose(self) -> None:
        cells = (
            "`specs/archive/superseded/old.md` (whole spec), Amends `specs/b.md` §2",
            "`specs/archive/superseded/old.md` (Nov 30), the parts of `specs/b.md` (lines 1–9)",
            "`specs/archive/superseded/old.md` (Nov 30, written against the epoch-2 port core), "
            "the process sections of `specs/b.md` (weekly epochs, tag table)",
        )
        for cell in cells:
            with self.subTest(cell=cell), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            self._INDEX_HEAD.rstrip()
                            + "\n| [b.md](b.md) | `current` | B | — |\n\n"
                            + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                            + self._SUPERSEDED_TABLE
                        ),
                        "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", cell)),
                        "specs/b.md": _spec("B", ("Status", "current")),
                        "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                    },
                )
                self.assertEqual([], check_specs_index.check_specs_index(root))

    # keep: (c) a fragment that matches no heading in the target file is rejected while valid anchors pass.
    def test_rejects_missing_heading_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        ("Supersedes", "[b.md](b.md#missing-anchor), [b.md](b.md#real-section-1)"),
                    ),
                    "specs/b.md": _spec(
                        "B",
                        ("Status", "current"),
                        body="## Real `Section` 1\n\n```\n# Not A Heading\n```",
                    ),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(errors), errors)
            self._assert_diagnostic(errors, "specs/a.md", "specs/b.md#missing-anchor", "does not match any heading")

    # keep: (b) GitHub heading IDs strip emphasis underscores, include Setext headings, and follow collision rules.
    def test_matches_github_heading_ids_for_emphasis_setext_and_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_body = (
                "## _Unique Endpoint_\n\n"
                "Setext _Title_\n"
                "--------------\n\n"
                "## `final_ram`\n\n"
                "## Dup\n\n"
                "## Dup 1\n\n"
                "## Dup\n"
            )
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            "[u](b.md#unique-endpoint), [s](b.md#setext-title), "
                            "[c](b.md#final_ram), [d](b.md#dup-2)",
                        ),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current"), body=target_body),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            (root / "specs/a.md").write_text(
                _spec("A", ("Status", "current"), ("Supersedes", "[bad](b.md#_unique-endpoint_)")),
                encoding="utf-8",
            )
            errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(errors), errors)
            self._assert_diagnostic(errors, "specs/a.md", "specs/b.md#_unique-endpoint_", "does not match any heading")

    # keep: (b) tables immediately after prose parse cleanly, while <source> type-6 HTML blocks swallow tables.
    def test_parses_table_after_prose_and_rejects_table_swallowed_by_source_html_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n"
                        "Intro prose immediately preceding the table.\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                    ),
                    "specs/a.md": (
                        "# A\n\n"
                        "Intro prose before metadata.\n"
                        "| Field | Value |\n"
                        "|---|---|\n"
                        "| Status | current |\n"
                    ),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        '<source src="x"> example\n'
                        "## Active Specifications (`specs/`)\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "missing", "Active Specifications", "section")

    # keep: (b) multi-link cells with escaped quotes in titles and nested linked-image syntax resolve accurately.
    def test_handles_escaped_quotes_in_multi_link_cells_and_nested_linked_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | "
                        r'[old_a](archive/superseded/old_a.md "Say \"hi"), '
                        "[![old_b](icon.png)](<archive/superseded/old_b.md>) |\n\n"
                        "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        "| Spec | Status | Target |\n"
                        "|---|---|---|\n"
                        "| [archive/superseded/old_a.md](archive/superseded/old_a.md) | `superseded-by: specs/a.md` | [specs/a.md](a.md) |\n"
                        "| [archive/superseded/old_b.md](archive/superseded/old_b.md) | `superseded-by: specs/a.md` | [specs/a.md](a.md) |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            r'[old_a](archive/superseded/old_a.md "Say \"hi"), '
                            "[![old_b](icon.png)](<archive/superseded/old_b.md>)",
                        ),
                    ),
                    "specs/archive/superseded/old_a.md": _spec("Old A", ("Status", "superseded-by: specs/a.md")),
                    "specs/archive/superseded/old_b.md": _spec("Old B", ("Status", "superseded-by: specs/a.md")),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            (root / "specs/a.md").write_text(
                _spec(
                    "A",
                    ("Status", "current"),
                    ("Supersedes", "[![old](icon.png)](<archive/superseded/missing.md>)"),
                ),
                encoding="utf-8",
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "Supersedes target", "specs/archive/superseded/missing.md", "does not exist")
            self.assertFalse(any("icon.png" in error for error in errors), errors)

    # keep: (b) unconsumed trailing clauses and semicolon qualifications fail while documented non-spec forms pass.
    def test_rejects_unconsumed_trailing_clauses_and_accepts_paper_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        self._INDEX_HEAD.rstrip()
                        + "\n| [b.md](b.md) | `current` | B | — |\n\n"
                        + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        + self._SUPERSEDED_TABLE
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            "`specs/archive/superseded/old.md` (whole draft), "
                            "the two-slot parts of `specs/b.md` §13.1, "
                            "and paper §5.5 and §9.2 where they describe Xgf128",
                        ),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current")),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            bad_cells = {
                "`specs/archive/superseded/old.md`; §2 remains in force": ("unrecognized text", "; §2 remains in force"),
                "`specs/archive/superseded/old.md`, §2 remains in force": ("unrecognized or unconsumed clause", "§2 remains in force"),
                "`specs/archive/superseded/old.md`. Its native sections stay as they are.": ("unrecognized or unconsumed clause", "Its native sections stay as they are"),
                "Amends `specs/b.md` §2; §3 remains in force": ("unrecognized text", "; §3 remains in force"),
            }
            for cell, expected in bad_cells.items():
                with self.subTest(cell=cell):
                    (root / "specs/a.md").write_text(
                        _spec("A", ("Status", "current"), ("Supersedes", cell)),
                        encoding="utf-8",
                    )
                    errors = check_specs_index.check_specs_index(root)
                    self._assert_diagnostic(errors, "specs/a.md", *expected)

    # keep: (b) link reference definitions before --- are not Setext headings and HTML comments keep emphasis boundaries.
    def test_distinguishes_link_ref_defs_from_setext_and_preserves_comment_emphasis_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_body = (
                "[definition]: /path\n"
                "---\n\n"
                "[other]: /other\n"
                "Real Setext\n"
                "---\n\n"
                "## API<!-- note -->_v2_\n"
            )
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        ("Supersedes", "[s](b.md#real-setext), [v](b.md#apiv2)"),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current"), body=target_body),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            for bad_frag in ("definition-path", "api_v2_"):
                with self.subTest(bad_frag=bad_frag):
                    (root / "specs/a.md").write_text(
                        _spec("A", ("Status", "current"), ("Supersedes", f"[bad](b.md#{bad_frag})")),
                        encoding="utf-8",
                    )
                    errors = check_specs_index.check_specs_index(root)
                    self.assertEqual(1, len(errors))
                    self.assertIn("specs/a.md", errors[0])
                    self.assertIn(f"specs/b.md#{bad_frag}", errors[0])

    # keep: (b) open GFM tables terminate on ASCII ordered lists, type-7 HTML, and indented code, not Unicode digits.
    def test_terminates_open_tables_on_gfm_block_starts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                        "2. Follow-up note directly after index table\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "[b.md](b.md#hidden)")),
                    "specs/b.md": (
                        "# Example\n\n"
                        "| Field | Value |\n"
                        "|---|---|\n"
                        "<widget>\n"
                        "| Status | current |\n"
                        "## Hidden\n"
                    ),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self._assert_diagnostic(errors, "specs/b.md", "missing", "Status", "metadata row")
            self._assert_diagnostic(errors, "specs/a.md", "specs/b.md#hidden")
            self.assertFalse(any("table row has 1 columns" in error for error in errors), errors)

            (root / "specs/a.md").write_text(
                "# A\n\n| Field | Value |\n|---|---|\n| Status | current |\n    indented_code()\n",
                encoding="utf-8",
            )
            (root / "specs/b.md").write_text(_spec("B", ("Status", "current")), encoding="utf-8")
            self.assertEqual([], check_specs_index.check_specs_index(root))

            (root / "specs/a.md").write_text(
                "# A\n\n| Field | Value |\n|---|---|\n| Status | current |\n"
                "٢. Follow-up\n| Supersedes | [missing](does-not-exist.md) |\n",
                encoding="utf-8",
            )
            unicode_errors = check_specs_index.check_specs_index(root)
            self.assertTrue(
                any("specs/a.md" in err and "specs/does-not-exist.md" in err for err in unicode_errors),
                unicode_errors,
            )

    # keep: (b) dated notes only accept explicit metadata fields and semicolons fail outside opaque link spans.
    def test_enforces_dated_note_fields_and_semicolons_in_prose_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        self._INDEX_HEAD.rstrip()
                        + "\n| [b.md](b.md) | `current` | B | — |\n\n"
                        + "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                        + self._SUPERSEDED_TABLE
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            '`specs/archive/superseded/old.md` (Nov 30, design frozen), '
                            '[ext](https://example.com/a;b "Title; ok")',
                        ),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current")),
                    "specs/archive/superseded/old.md": _spec("Old", ("Status", "superseded-by: specs/a.md")),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            (root / "specs/a.md").write_text(
                _spec(
                    "A",
                    ("Status", "current"),
                    ("Supersedes", '[old](archive/superseded/old.md "Title; note")'),
                ),
                encoding="utf-8",
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            bad_cells = {
                "`specs/archive/superseded/old.md` (Nov 30, design frozen; the decoder remains in force)": (
                    ("disallowed semicolon", ";"),
                    ("disallowed scope qualification in dated note",),
                ),
                "`specs/archive/superseded/old.md` (Nov 30, the decoder remains in force)": (
                    ("disallowed scope qualification in dated note",),
                ),
                "`specs/archive/superseded/old.md` (Nov 30, custom prose note)": (
                    ("unrecognized dated note field", "custom prose note"),
                ),
                "Amends `specs/b.md` (weekly epochs; tag table)": (
                    ("disallowed semicolon", ";"),
                ),
            }
            for cell, expected_parts in bad_cells.items():
                with self.subTest(cell=cell):
                    (root / "specs/a.md").write_text(
                        _spec("A", ("Status", "current"), ("Supersedes", cell)),
                        encoding="utf-8",
                    )
                    errors = check_specs_index.check_specs_index(root)
                    for expected in expected_parts:
                        self._assert_diagnostic(errors, "specs/a.md", *expected)

    # keep: (b) heading/HTML anchors cover tables and post-comment HTML while excluding lookalikes and image alt text.
    def test_resolves_heading_reference_links_and_rejects_lookalike_html_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_body = (
                "## [API][ref]\n\n"
                "## [Shortcut]\n\n"
                "See `<a id=\"ghost-code\">` and <div data-id=\"ghost-data\"></div> "
                "and <a title=\"id='ghost-title'\">x</a> and <a id=\"real-anchor\"></a>.\n\n"
                "| Col |\n"
                "|---|\n"
                "| <a name=\"real-table-anchor\"></a> |\n\n"
                "<!-- note --><a name=\"after-comment\"></a>\n\n"
                "<!--\n<a name=\"ghost-in-comment\"></a>\n-->\n\n"
                "![<a name=\"ghost-image-anchor\"></a>](pic.png)\n\n"
                "![<a name=\"ghost-ref-image\"></a>][img]\n\n"
                "[ref]: /path\n"
                "[shortcut]: /shortcut\n"
                "[img]: pic.png\n"
            )
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            "[r](b.md#api), [s](b.md#shortcut), [h](b.md#real-anchor), "
                            "[t](b.md#real-table-anchor), [c](b.md#after-comment)",
                        ),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current"), body=target_body),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            for bad_frag in (
                "apiref",
                "ghost-code",
                "ghost-data",
                "ghost-title",
                "ghost-in-comment",
                "ghost-image-anchor",
                "ghost-ref-image",
            ):
                with self.subTest(bad_frag=bad_frag):
                    (root / "specs/a.md").write_text(
                        _spec("A", ("Status", "current"), ("Supersedes", f"[bad](b.md#{bad_frag})")),
                        encoding="utf-8",
                    )
                    errors = check_specs_index.check_specs_index(root)
                    self.assertEqual(1, len(errors))
                    self.assertIn("specs/a.md", errors[0])
                    self.assertIn(f"specs/b.md#{bad_frag}", errors[0])

    # keep: (b) whole-replacement edges must be acyclic and reject self-replacements and multi-spec cycles.
    def test_rejects_whole_replacement_self_loops_and_cycles(self) -> None:
        def make_index(active_sup: str, sup_rows: list[tuple[str, str]]) -> str:
            sup_lines = [
                f"| [archive/superseded/{name}](archive/superseded/{name}) "
                f"| `superseded-by: specs/{target}` | [{Path(target).name}]({target}) |"
                for name, target in sup_rows
            ]
            return (
                "## Active Specifications (`specs/`)\n\n"
                "| Spec | Status | Scope | Supersession |\n|---|---|---|---|\n"
                f"| [a.md](a.md) | `current` | A | {active_sup} |\n\n"
                "### Superseded Binary Jolt Specs (`specs/archive/superseded/`)\n\n"
                "| Spec | Status | Target |\n|---|---|---|\n"
                + "\n".join(sup_lines)
                + "\n"
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": make_index("—", [("self.md", "archive/superseded/self.md")]),
                    "specs/a.md": _spec("A", ("Status", "current")),
                    "specs/archive/superseded/self.md": _spec(
                        "Self",
                        ("Status", "superseded-by: specs/archive/superseded/self.md"),
                        ("Supersedes", "`specs/archive/superseded/self.md`"),
                    ),
                },
            )
            self_errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(self_errors))
            self.assertIn("self-replacement", self_errors[0])
            self.assertIn("specs/archive/superseded/self.md", self_errors[0])

            (root / "specs/archive/superseded/self.md").unlink()
            self._write_files(
                root,
                {
                    "specs/INDEX.md": make_index(
                        "—",
                        [("x.md", "archive/superseded/y.md"), ("y.md", "archive/superseded/x.md")],
                    ),
                    "specs/archive/superseded/x.md": _spec(
                        "X",
                        ("Status", "superseded-by: specs/archive/superseded/y.md"),
                        ("Supersedes", "`specs/archive/superseded/y.md`"),
                    ),
                    "specs/archive/superseded/y.md": _spec(
                        "Y",
                        ("Status", "superseded-by: specs/archive/superseded/x.md"),
                        ("Supersedes", "`specs/archive/superseded/x.md`"),
                    ),
                },
            )
            cycle_errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(cycle_errors))
            self.assertIn("cycle", cycle_errors[0])
            self.assertIn("specs/archive/superseded/x.md", cycle_errors[0])
            self.assertIn("specs/archive/superseded/y.md", cycle_errors[0])

            self._write_files(
                root,
                {
                    "specs/INDEX.md": make_index(
                        "Supersedes [y.md](archive/superseded/y.md)",
                        [("x.md", "archive/superseded/y.md"), ("y.md", "a.md")],
                    ),
                    "specs/a.md": _spec("A", ("Status", "current"), ("Supersedes", "`specs/archive/superseded/y.md`")),
                    "specs/archive/superseded/x.md": _spec("X", ("Status", "superseded-by: specs/archive/superseded/y.md")),
                    "specs/archive/superseded/y.md": _spec(
                        "Y",
                        ("Status", "superseded-by: specs/a.md"),
                        ("Supersedes", "`specs/archive/superseded/x.md`"),
                    ),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

    # keep: (b) U+00A0 and U+2028 rows are not GFM blank lines or line breaks and do not close metadata tables.
    def test_unicode_spaces_and_line_separators_do_not_close_gfm_tables(self) -> None:
        for sep_name, sep_row in (("nbsp", "\u00a0"), ("line_sep", "\u2028"), ("para_sep", "\u2029"), ("nel", "\u0085")):
            with self.subTest(sep=sep_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_files(
                    root,
                    {
                        "specs/INDEX.md": (
                            "## Active Specifications (`specs/`)\n\n"
                            "| Spec | Status | Scope | Supersession |\n"
                            "|---|---|---|---|\n"
                            "| [a.md](a.md) | `current` | A | — |\n"
                        ),
                        "specs/a.md": (
                            "# Trace\n\n"
                            "| Field | Value |\n"
                            "| --- | --- |\n"
                            "| Status | current |\n"
                            f"{sep_row}\n"
                            "| Supersedes | [missing](does-not-exist.md) |\n"
                        ),
                    },
                )
                errors = check_specs_index.check_specs_index(root)
                self.assertTrue(
                    any("specs/a.md" in err and "specs/does-not-exist.md" in err for err in errors),
                    errors,
                )

    # keep: (b) type-1 HTML blocks preserve rendered child and trailing anchors while GFM tag filtering strips disallowed tag IDs.
    def test_collects_type1_html_anchors_with_gfm_tag_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_body = (
                '<pre>literal</pre><a name="after-pre"></a>\n\n'
                '<pre>\n<a name="in-pre"></a>\n</pre><a id="after-multiline-pre"></a>\n\n'
                '<script id="ghost-script"><a name="in-script"></a></script><a name="after-script"></a>\n\n'
                '<style id="ghost-style"><a name="in-style"></a></style><a name="after-style"></a>\n\n'
                '<textarea id="ghost-textarea"><a name="in-textarea"></a></textarea><a name="after-textarea"></a>\n'
            )
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            "[p](b.md#after-pre), [ip](b.md#in-pre), [m](b.md#after-multiline-pre), "
                            "[isc](b.md#in-script), [sc](b.md#after-script), "
                            "[inside-style](b.md#in-style), [st](b.md#after-style), "
                            "[ita](b.md#in-textarea), [ta](b.md#after-textarea)",
                        ),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current"), body=target_body),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            for ghost in ("ghost-script", "ghost-style", "ghost-textarea"):
                with self.subTest(ghost=ghost):
                    (root / "specs/a.md").write_text(
                        _spec("A", ("Status", "current"), ("Supersedes", f"[bad](b.md#{ghost})")),
                        encoding="utf-8",
                    )
                    errors = check_specs_index.check_specs_index(root)
                    self.assertEqual(1, len(errors))
                    self.assertIn("specs/a.md", errors[0])
                    self.assertIn(f"specs/b.md#{ghost}", errors[0])

    # keep: (b) <pre>/escaped-<script> anchors resolve across block types, while <select>, <template>, <svg>, and <math> nested anchors are excluded.
    def test_collects_pre_opening_and_child_ids_while_filtering_disallowed_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_body = (
                'Paragraph with <pre id="para-pre"><span id="in-para-pre">literal</span></pre><a name="after-para-pre"></a>\n\n'
                '<!-- note --><pre id="type2-pre"><span id="in-type2-pre">literal</span></pre><a name="after-type2-pre"></a>\n\n'
                '<pre id="type1-pre"><span id="in-type1-pre">literal</span></pre><a name="after-type1-pre"></a>\n\n'
                '<script id="ghost-script-open"><a name="in-script-open"></a>literal</script><a name="after-script-open"></a>\n\n'
                '<script><select id="ghost-select"><a name="inside-select"></a></select><a name="after-select"></a></script>\n\n'
                '<script><svg><a name="kept-anchor"></a></svg></script>\n\n'
                '<script><svg><select></svg><a name="after-svg"></a></script>\n\n'
                '<script><math><select></math><a name="after-math"></a></script>\n\n'
                '<template><a name="nested-template"></a></template><a name="after-closed-template"></a>\n\n'
                '<script><select><template><keygen></template><a name="after-template"></a></select></script>\n\n'
                '<script><select><template><select></template><a name="after-inner-select"></a></select></script>\n\n'
                '<math><annotation-xml encoding="text&#47;html"><select><a name="encoded">x</a></select></annotation-xml></math>\n\n'
                '<math><annotation-xml><svg><desc><select><a name="nested-svg">x</a></select></desc></svg></annotation-xml></math>\n\n'
                '<svg><text><![CDATA[Type <select> tag]]></text></svg><a name="after-cdata"></a>\n\n'
                '<svg><g></g><select/></svg><a name="after-g-select"></a>\n\n'
                '<svg><foreignObject><select></foreignObject></svg><a name="r16-probe"></a></select>\n'
            )
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [b.md](b.md) | `current` | B | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            "[p](b.md#para-pre), [pc](b.md#in-para-pre), [pa](b.md#after-para-pre), "
                            "[t2](b.md#type2-pre), [t2c](b.md#in-type2-pre), [t2a](b.md#after-type2-pre), "
                            "[t1](b.md#type1-pre), [t1c](b.md#in-type1-pre), [t1a](b.md#after-type1-pre), "
                            "[sc](b.md#in-script-open), [sa](b.md#after-script-open), "
                            "[after-select](b.md#after-select), [after-svg](b.md#after-svg), "
                            "[after-math](b.md#after-math), [after-closed-template](b.md#after-closed-template), "
                            "[after-cdata](b.md#after-cdata), [after-g-select](b.md#after-g-select)",
                        ),
                    ),
                    "specs/b.md": _spec("B", ("Status", "current"), body=target_body),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            for omitted in (
                "ghost-script-open",
                "ghost-select",
                "inside-select",
                "kept-anchor",
                "nested-template",
                "after-template",
                "after-inner-select",
                "encoded",
                "nested-svg",
                "r16-probe",
            ):
                with self.subTest(omitted=omitted):
                    (root / "specs/a.md").write_text(
                        _spec("A", ("Status", "current"), ("Supersedes", f"[bad](b.md#{omitted})")),
                        encoding="utf-8",
                    )
                    errors = check_specs_index.check_specs_index(root)
                    self.assertEqual(1, len(errors))
                    self.assertIn("specs/a.md", errors[0])
                    self.assertIn(f"specs/b.md#{omitted}", errors[0])

    # keep: (b) docs/ Status: superseded-by validates target existence and reciprocity while keeping free-form draft statuses.
    def test_validates_doc_superseded_by_status_target_and_reciprocity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                    ),
                    "specs/a.md": _spec("A", ("Status", "current")),
                    "docs/freeform.md": _spec("Freeform", ("Status", "epoch-4 draft")),
                    "docs/dangling.md": _spec("Dangling", ("Status", "superseded-by: docs/does-not-exist.md")),
                    "docs/one_way.md": _spec("One Way", ("Status", "superseded-by: docs/freeform.md")),
                    "docs/old_valid.md": _spec("Old Valid", ("Status", "superseded-by: docs/new_valid.md")),
                    "docs/new_valid.md": _spec("New Valid", ("Status", "epoch-4 draft"), ("Supersedes", "`docs/old_valid.md`")),
                },
            )
            errors = check_specs_index.check_specs_index(root)
            self.assertEqual(2, len(errors), errors)
            self.assertTrue(
                any(
                    "docs/dangling.md" in err
                    and "docs/does-not-exist.md" in err
                    and "does not exist" in err
                    for err in errors
                ),
                errors,
            )
            self.assertTrue(
                any(
                    "docs/one_way.md" in err
                    and "docs/freeform.md" in err
                    and "Supersedes" in err
                    for err in errors
                ),
                errors,
            )

    # keep: (b) GFM entity decoding accepts uppercase hex references and requires a trailing semicolon in links and headings.
    def test_unifies_gfm_entity_decoding_for_links_and_headings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_files(
                root,
                {
                    "specs/INDEX.md": (
                        "## Active Specifications (`specs/`)\n\n"
                        "| Spec | Status | Scope | Supersession |\n"
                        "|---|---|---|---|\n"
                        "| [a.md](a.md) | `current` | A | — |\n"
                        "| [binary-jolt-bigint.md](binary-jolt-bigint.md) | `current` | Bigint | — |\n"
                    ),
                    "specs/a.md": _spec(
                        "A",
                        ("Status", "current"),
                        (
                            "Supersedes",
                            "[hex](binary-jolt-bigint&#X2E;md#after-comment), "
                            "[lit](binary-jolt-bigint.md#re97l-anchor), "
                            "[semi](binary-jolt-bigint.md#semicolon-a-a)",
                        ),
                    ),
                    "specs/binary-jolt-bigint.md": _spec(
                        "Bigint",
                        ("Status", "current"),
                        body=(
                            '<!-- comment --><a name="after-comment"></a>\n\n'
                            "## Re&#97l Anchor\n\n"
                            "## Semicolon &#97; &#X41;\n"
                        ),
                    ),
                },
            )
            self.assertEqual([], check_specs_index.check_specs_index(root))

            (root / "specs/a.md").write_text(
                _spec("A", ("Status", "current"), ("Supersedes", "[bad](binary-jolt-bigint.md#real-anchor)")),
                encoding="utf-8",
            )
            errors = check_specs_index.check_specs_index(root)
            self.assertEqual(1, len(errors), errors)
            self.assertIn("specs/a.md", errors[0])
            self.assertIn("specs/binary-jolt-bigint.md#real-anchor", errors[0])


if __name__ == "__main__":
    unittest.main()
