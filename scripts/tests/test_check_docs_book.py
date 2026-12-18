"""Unit tests for scripts/ci/check_docs_book.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.ci.check_docs_book import check_book, main


def _write_book(root: Path, files: dict[str, str]) -> Path:
    book_dir = root / "book"
    src_dir = book_dir / "src"
    src_dir.mkdir(parents=True)
    (book_dir / "book.toml").write_text('[book]\ntitle = "Test"\nsrc = "src"\n', encoding="utf-8")
    for rel_path, content in files.items():
        path = src_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return book_dir


class CheckDocsBookTests(unittest.TestCase):
    # keep: (b) Markdown ate math: `}_` and `*` paired into emphasis, and `\,` lost its backslash
    def test_math_rejects_markdown_sensitive_characters(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [One](01-one.md)\n",
                    "01-one.md": (
                        "# One\n\n"
                        "Over \\\\(\\mathbb{F}_2\\\\) with \\\\(s_{l+1} = a\\,b\\\\) and \\\\(x^*\\\\).\n\n"
                        "Fine: \\\\(\\mathbb{F}\\_2\\\\), \\\\(x_1 \\\\, y\\\\), \\\\(x^\\*\\\\) and `\\\\(a}_b\\\\)`.\n"
                    ),
                },
            )
            errors = check_book(book_dir, check_fragments=False)
            self.assertEqual(len(errors), 3, errors)
            self.assertTrue(any("01-one.md:3: '_' in" in e for e in errors), errors)
            self.assertTrue(any("01-one.md:3: '*' in" in e for e in errors), errors)
            self.assertTrue(any("01-one.md:3: Markdown turns '\\,'" in e for e in errors), errors)

    # keep: (b) a display-math line starting with '+' became a list item, and '\\|' split a table cell
    def test_math_rejects_block_markers_and_table_pipes(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [One](01-one.md)\n",
                    "01-one.md": (
                        "# One\n\n\\\\[\na = b\n+ c\n\\\\]\n\n"
                        "\\\\[\na = b +\nc\n\\\\]\n\n"
                        "| A | B |\n| --- | --- |\n| \\\\(a \\\\| b\\\\) | \\\\(a \\Vert b\\\\) |\n"
                    ),
                },
            )
            errors = check_book(book_dir, check_fragments=False)
            self.assertEqual(len(errors), 2, errors)
            self.assertTrue(any("01-one.md:5: a display-math line that starts with '+'" in e for e in errors), errors)
            self.assertTrue(any("01-one.md:15: '|' in" in e for e in errors), errors)

    # keep: (a) the book names code only in a short closing "In the code" section
    def test_design_level_rejects_code_paths_outside_closing_section(self) -> None:
        item_paths = " ".join(f"`A{i}::f`" for i in range(7))
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [One](01-one.md)\n- [Two](02-two.md)\n",
                    "01-one.md": (
                        "# One\n\nSee `crates/x/src/y.rs::Z` and <https://example.com/crates/a.rs>.\n\n"
                        "```\ncargo run --manifest-path crates/x/Cargo.toml\n```\n\n"
                        "## In the code\n\nThe entry point is `crates/x/src/lib.rs`.\n"
                    ),
                    "02-two.md": (
                        f"# Two\n\n{item_paths}\n\n## In the code\n\n"
                        + "word " * 121
                        + "\n\n## Later\n"
                    ),
                },
            )
            errors = check_book(book_dir, check_fragments=False)
            path_errors = [e for e in errors if "file path" in e]
            self.assertEqual(len(path_errors), 1, errors)
            self.assertIn("01-one.md:3: file path 'crates/x/src/y.rs'", path_errors[0])
            self.assertTrue(any("02-two.md: 7 Rust item paths" in e for e in errors), errors)
            self.assertTrue(any("02-two.md:5: 'In the code' section has 121" in e for e in errors), errors)
            self.assertTrue(any("02-two.md:9: heading after the 'In the code'" in e for e in errors), errors)
            self.assertEqual(len(errors), 4, errors)

    # keep: (b) linked headings in SUMMARY.md are rejected rather than counted as chapters
    def test_summary_rejects_linked_part_heading(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "# [Chapter One](01-one.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "01-one.md": "# Chapter One\n\nBody.\n",
                    "decisions.md": "# Decisions\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("linked heading is not a valid mdBook chapter" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("orphan chapter not listed in SUMMARY.md: 01-one.md" in e for e in errors),
                errors,
            )

    # keep: (b) HTML comments cannot define decisions or headings
    def test_commented_out_decision_and_anchor_are_not_defined(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Families](04-families.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "04-families.md": (
                        "# Families\n\n"
                        "See [D36](decisions.md#d36) and [Ghost](04-families.md#hidden-anchor).\n"
                        "<!-- [ignored broken link](missing.md) and D999 -->\n"
                        "<!--\n## Hidden anchor\n-->\n"
                    ),
                    "decisions.md": (
                        "# Decisions\n\n"
                        "<!--\n### D36\n\nReserved wire IDs.\n-->\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("undefined decision citation 'D36'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("missing anchor '#d36'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("missing anchor '#hidden-anchor'" in e for e in errors),
                errors,
            )
            self.assertFalse(
                any("missing.md" in e or "D999" in e for e in errors),
                errors,
            )

    # keep: (b) reference-style links are checked for undefined labels, broken files, and anchors
    def test_reference_links_validate_targets_anchors_and_labels(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Intro](00-intro.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-intro.md": (
                        "# Intro\n\n"
                        "Good [dec][good-dec] and `[fake][not-a-link]`.\n"
                        "Broken file [bad][missing-file].\n"
                        "Broken anchor [bad-a][missing-anchor].\n"
                        "Undefined [undef][no-such-ref] and [collapsed-missing][].\n"
                        "Shortcut [bad-short].\n\n"
                        "[good-dec]: decisions.md#d36\n"
                        "[missing-file]: nope.md\n"
                        "[missing-anchor]: decisions.md#missing-heading\n"
                        "[bad-short]: absent.md\n"
                    ),
                    "decisions.md": "# Decisions\n\n### D36\n\nReserved.\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("broken link 'nope.md'" in e for e in errors), errors)
            self.assertTrue(
                any("missing anchor '#missing-heading' in 'decisions.md'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("undefined reference link 'no-such-ref'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("undefined reference link 'collapsed-missing'" in e for e in errors),
                errors,
            )
            self.assertTrue(any("broken link 'absent.md'" in e for e in errors), errors)
            self.assertFalse(any("not-a-link" in e or "good-dec" in e for e in errors), errors)

    # keep: (b) 4-space indented SUMMARY entries are indented code blocks, while nested list items stay valid
    def test_summary_rejects_indented_code_block_entries_and_accepts_nested_lists(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "    - [Scope](00-scope.md)\n"
                        "- [Parent](01-parent.md)\n"
                        "    - [Child](02-child.md)\n\n"
                        "          - [TooDeep](03-deep.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-scope.md": "# Scope\n\nBody.\n",
                    "01-parent.md": "# Parent\n\nBody.\n",
                    "02-child.md": "# Child\n\nBody.\n",
                    "03-deep.md": "# Too Deep\n\nBody.\n",
                    "decisions.md": "# Decisions\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("SUMMARY.md:3: indented code block" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("orphan chapter not listed in SUMMARY.md: 00-scope.md" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("SUMMARY.md:7: indented code block" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("orphan chapter not listed in SUMMARY.md: 03-deep.md" in e for e in errors),
                errors,
            )
            self.assertFalse(
                any("02-child.md" in e for e in errors),
                errors,
            )

    # keep: (b) SUMMARY.md chapter paths with #fragment fail mdBook builds and must be rejected
    def test_summary_rejects_fragment_in_chapter_target(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Commitment](02-commitment.md#missing)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "02-commitment.md": "# Commitment\n\nBody.\n",
                    "decisions.md": "# Decisions\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("must not contain a fragment '02-commitment.md#missing'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("orphan chapter not listed in SUMMARY.md: 02-commitment.md" in e for e in errors),
                errors,
            )

    # keep: (b) raw HTML blocks cannot define Markdown headings or decisions
    def test_raw_html_div_cannot_define_heading_or_decision(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Families](04-families.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "04-families.md": (
                        "# Families\n\n"
                        "See [D36](decisions.md#d36).\n"
                    ),
                    "decisions.md": (
                        "# Decisions\n\n"
                        "<div>\n### D36\n\nReserved wire IDs.\n</div>\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("decisions.md:3: raw HTML block" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("undefined decision citation 'D36'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("missing anchor '#d36' in 'decisions.md'" in e for e in errors),
                errors,
            )

    # keep: (b) multi-line inline links and multi-line reference definitions are validated
    def test_multiline_links_and_reference_definitions_are_validated(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Intro](00-intro.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-intro.md": (
                        "# Intro\n\n"
                        "Valid [good\nlink](\ndecisions.md#d36).\n\n"
                        "Interval [L, U) before [broken example](\n"
                        "missing-review-target.md).\n\n"
                        "Shortcut [bad-short] here.\n\n"
                        "[bad-short]:\n"
                        "    missing-shortcut.md\n"
                    ),
                    "decisions.md": "# Decisions\n\n### D36\n\nReserved.\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("broken link 'missing-review-target.md'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("broken link 'missing-shortcut.md'" in e for e in errors),
                errors,
            )
            self.assertFalse(
                any("decisions.md#d36" in e or "d36" in e for e in errors),
                errors,
            )


    # keep: (b) a root-level comment ends the list, so a following indented bullet is an orphaned code block
    def test_summary_comment_ends_list_and_nested_chapter_stays_valid(self) -> None:
        pages = {
            "00-scope.md": "# Scope\n\nBody.\n",
            "01-transcript.md": "# Transcript\n\nBody.\n",
            "decisions.md": "# Decisions\n",
        }
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](00-scope.md)\n\n"
                        "<!-- separate lists -->\n\n"
                        "    - [Transcript](01-transcript.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    **pages,
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("SUMMARY.md:7: indented code block" in e for e in errors), errors)
            self.assertTrue(
                any("orphan chapter not listed in SUMMARY.md: 01-transcript.md" in e for e in errors),
                errors,
            )
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](00-scope.md)\n\n"
                        "    - [Transcript](01-transcript.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    **pages,
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) an HTML block opened inside a list item cannot define a decision or anchor
    def test_html_block_inside_list_item_cannot_define_decision(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](00-scope.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-scope.md": "# Scope\n\nSee [D999](decisions.md#d999).\n",
                    "decisions.md": (
                        "# Decisions\n\n- <div>\n  ### D999\n  Content </div>\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("decisions.md:3: raw HTML block" in e for e in errors), errors)
            self.assertTrue(any("undefined decision citation 'D999'" in e for e in errors), errors)
            self.assertTrue(any("missing anchor '#d999'" in e for e in errors), errors)

    # keep: (b) a comment opener inside a multi-line code span does not hide a broken link
    def test_comment_opener_in_multiline_code_span_does_not_hide_links(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Scope](00-scope.md)\n",
                    "00-scope.md": (
                        "# Scope\n\n"
                        "This is code `example\nliteral <!--` and then [missing](\nabsent.md).\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("broken link 'absent.md'" in e for e in errors), errors)

    # keep: (b) a reference definition title on the next line is part of the definition
    def test_reference_title_on_next_line_is_not_prose(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](00-scope.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-scope.md": (
                        "# Scope\n\nSee [ref].\n\n"
                        "[ref]: decisions.md\n"
                        '"[literal](absent.md) D999"\n'
                    ),
                    "decisions.md": "# Decisions\n",
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) a SUMMARY chapter link wrapped across lines is one chapter entry
    def test_summary_accepts_wrapped_chapter_link(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](\n      00-scope.md)\n"
                        "  - [Transcript](\n    01-transcript.md (Transcript guide))\n"
                    ),
                    "00-scope.md": "# Scope\n\nBody.\n",
                    "01-transcript.md": "# Transcript\n\nBody.\n",
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) an ordered-list sibling item opening an HTML block cannot define a decision or anchor
    def test_ordered_list_sibling_html_block_cannot_define_decision(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](00-scope.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-scope.md": "# Scope\n\nSee [D999](decisions.md#d999).\n",
                    "decisions.md": (
                        "# Decisions\n\n"
                        "1. Prose\n"
                        "2. <div>\n"
                        "   ### D999\n"
                        "   Content </div>\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("decisions.md:4: raw HTML block" in e for e in errors), errors)
            self.assertTrue(any("undefined decision citation 'D999'" in e for e in errors), errors)
            self.assertTrue(
                any("missing anchor '#d999' in 'decisions.md'" in e for e in errors), errors
            )

    # keep: (b) an empty list item ends before a blank line, so a following root comment hides its heading
    def test_empty_list_item_closes_before_root_html_comment(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Scope](00-scope.md)\n"
                        "- [Decisions](decisions.md)\n"
                    ),
                    "00-scope.md": "# Scope\n\nSee [D999](decisions.md#d999).\n",
                    "decisions.md": (
                        "# Decisions\n\n"
                        "-\n\n"
                        "  <!--\n"
                        " ### D999\n"
                        " -->\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("undefined decision citation 'D999'" in e for e in errors), errors)
            self.assertTrue(
                any("missing anchor '#d999' in 'decisions.md'" in e for e in errors), errors
            )
            self.assertFalse(any("raw HTML block" in e for e in errors), errors)

    # keep: (b) a reference definition at the start of a list item is collected and validated
    def test_reference_definition_inside_list_item_is_validated(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Scope](00-scope.md)\n",
                    "00-scope.md": "# Scope\n\n- [ref]: absent.md\n\nSee [ref].\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("broken link 'absent.md'" in e for e in errors), errors)

    # keep: (b) pulldown-cmark 0.7.2 list padding, standalone ref-defs, and quote-paragraph list interruption
    def test_pulldown_cmark_0_7_2_list_padding_ref_def_and_interruption(self) -> None:
        summary = "# Summary\n\n- [Scope](00-scope.md)\n- [Decisions](decisions.md)\n"
        scope = "# Scope\n\nSee [D999](decisions.md#d999).\n"
        for decisions_body in (
            "# Decisions\n\n1. Item\n  2)\n    ### D999\n",
            "# Decisions\n\n[ref]: 00-scope.md\n-\n    ### D999\n",
        ):
            with self.subTest(decisions_body=decisions_body), TemporaryDirectory() as tmp:
                book_dir = _write_book(
                    Path(tmp),
                    {
                        "SUMMARY.md": summary,
                        "00-scope.md": scope,
                        "decisions.md": decisions_body,
                    },
                )
                self.assertEqual(check_book(book_dir), [])

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-scope.md": scope,
                    "decisions.md": "# Decisions\n\n> Item\n2.\n    ### D999\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("undefined decision citation 'D999'" in e for e in errors), errors
            )
            self.assertTrue(
                any("missing anchor '#d999' in 'decisions.md'" in e for e in errors), errors
            )

    # keep: (b) heading anchors strip inline formatting/entities and use ASCII-only lowercasing like mdBook 0.4.10
    def test_heading_anchor_matches_mdbook_inline_rendering_and_ascii_case(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Page](00-page.md)\n",
                    "00-page.md": (
                        "# Page\n\n"
                        "## _Scope_\n\n"
                        "## RAM &amp; layout\n\n"
                        "## État\n\n"
                        "Bad [s](#_scope_), [r](#ram-amp-layout), [e](#état).\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("missing anchor '#_scope_' in '00-page.md'" in e for e in errors), errors
            )
            self.assertTrue(
                any("missing anchor '#ram-amp-layout' in '00-page.md'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("missing anchor '#état' in '00-page.md'" in e for e in errors), errors
            )

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Page](00-page.md)\n",
                    "00-page.md": (
                        "# Page\n\n"
                        "## _Scope_\n\n"
                        "## RAM &amp; layout\n\n"
                        "## État\n\n"
                        "Good [s](#scope), [r](#ram--layout), [e](#État).\n"
                    ),
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) SUMMARY.md rejects multiple nested sibling lists under one parent chapter
    def test_summary_rejects_multiple_nested_lists_under_one_parent(self) -> None:
        pages = {
            "parent.md": "# Parent\n\nBody.\n",
            "first.md": "# First\n\nBody.\n",
            "second.md": "# Second\n\nBody.\n",
        }
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Parent](parent.md)\n"
                        "  - [First](first.md)\n"
                        "  + [Second](second.md)\n"
                    ),
                    **pages,
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("SUMMARY.md:5: multiple nested lists under one parent" in e for e in errors),
                errors,
            )

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Parent](parent.md)\n"
                        "  - [First](first.md)\n"
                        "  - [Second](second.md)\n"
                    ),
                    **pages,
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) heading anchor normalization emits one hyphen per whitespace character like mdBook
    def test_heading_anchor_matches_mdbook_whitespace_normalization(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Scope](00-scope.md)\n",
                    "00-scope.md": "# Scope\n\n## RAM  layout\n\nSee [RAM layout](#ram-layout).\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("missing anchor '#ram-layout' in '00-scope.md'" in e for e in errors), errors
            )

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Scope](00-scope.md)\n",
                    "00-scope.md": "# Scope\n\n## RAM  layout\n\nSee [RAM layout](#ram--layout).\n",
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) SUMMARY.md rejects ref-def-only items and accepts ordered and '+' list items
    def test_summary_rejects_ref_def_item_and_accepts_ordered_and_plus_lists(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [ref]: intro.md\n- [Intro][ref]\n",
                    "intro.md": "# Intro\n\nBody.\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("SUMMARY.md:3: invalid chapter entry ''" in e for e in errors), errors
            )

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n1. [Intro](intro.md)\n   + [Scope](scope.md)\n",
                    "intro.md": "# Intro\n\nBody.\n",
                    "scope.md": "# Scope\n\nBody.\n",
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) pulldown-cmark 0.7.2 list interruption (root `+` vs in-list `2.`) and empty-bullet padding
    def test_pulldown_cmark_0_7_2_list_interruption_and_empty_bullet_padding(self) -> None:
        summary = "# Summary\n\n- [Scope](00-scope.md)\n- [Decisions](decisions.md)\n"
        scope = "# Scope\n\nSee [D999](decisions.md#d999).\n"
        for decisions_body in (
            "# Decisions\n\n- Item\n  > Quoted\n  2. inner\n      ### D999\n",
            "# Decisions\n\n  -\n       ### D999\n",
            "# Decisions\n\n  - \n       ### D999\n",
        ):
            with self.subTest(accept=decisions_body), TemporaryDirectory() as tmp:
                book_dir = _write_book(
                    Path(tmp),
                    {
                        "SUMMARY.md": summary,
                        "00-scope.md": scope,
                        "decisions.md": decisions_body,
                    },
                )
                self.assertEqual(check_book(book_dir), [])

        for decisions_body in (
            "# Decisions\n\nParagraph\n+ Item\n    ### D999\n",
            "# Decisions\n\n  -\n        ### D999\n",
        ):
            with self.subTest(reject=decisions_body), TemporaryDirectory() as tmp:
                book_dir = _write_book(
                    Path(tmp),
                    {
                        "SUMMARY.md": summary,
                        "00-scope.md": scope,
                        "decisions.md": decisions_body,
                    },
                )
                errors = check_book(book_dir)
                self.assertTrue(
                    any("undefined decision citation 'D999'" in e for e in errors), errors
                )
                self.assertTrue(
                    any("missing anchor '#d999' in 'decisions.md'" in e for e in errors), errors
                )

    # keep: (b) heading anchors follow mdBook 0.4.10 rendered-HTML normalization for `<del>` and `<a>`
    def test_heading_anchor_matches_mdbook_rendered_html_for_del_and_links(self) -> None:
        summary = "# Summary\n\n- [Scope](00-scope.md)\n- [Other](01-other.md)\n"
        for heading, expected_anchor in (
            ("## ~~Scope~~", "delscopedel"),
            ("## [Scope](00-scope.md)", "a-href00-scopehtmlscopea"),
        ):
            with self.subTest(reject=heading), TemporaryDirectory() as tmp:
                book_dir = _write_book(
                    Path(tmp),
                    {
                        "SUMMARY.md": summary,
                        "00-scope.md": "# Scope\n\nBody.\n",
                        "01-other.md": f"# Other\n\n{heading}\n\nBad [Scope](#scope).\n",
                    },
                )
                errors = check_book(book_dir)
                self.assertTrue(
                    any("missing anchor '#scope' in '01-other.md'" in e for e in errors), errors
                )
            with self.subTest(accept=heading), TemporaryDirectory() as tmp:
                book_dir = _write_book(
                    Path(tmp),
                    {
                        "SUMMARY.md": summary,
                        "00-scope.md": "# Scope\n\nBody.\n",
                        "01-other.md": (
                            f"# Other\n\n{heading}\n\nGood [Scope](#{expected_anchor}).\n"
                        ),
                    },
                )
                self.assertEqual(check_book(book_dir), [])

    # keep: (b) SUMMARY.md rejects lists after suffix chapters and decodes `%20` in chapter paths
    def test_summary_enforces_suffix_ordering_and_decodes_percent_spaces(self) -> None:
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [A](a.md)\n\n"
                        "[B](b.md)\n\n"
                        "- [C](c.md)\n"
                    ),
                    "a.md": "# A\n\nBody.\n",
                    "b.md": "# B\n\nBody.\n",
                    "c.md": "# C\n\nBody.\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("SUMMARY.md:7: suffix chapters cannot be followed by a list" in e for e in errors),
                errors,
            )

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "[Prefix](prefix.md)\n\n"
                        "- [Chapter One](chapter%20one.md)\n\n"
                        "[Suffix](suffix.md)\n"
                    ),
                    "prefix.md": "# Prefix\n\nSee [Chapter One](chapter%20one.md#chapter-one).\n",
                    "chapter one.md": "# Chapter One\n\nBody.\n",
                    "suffix.md": "# Suffix\n\nBody.\n",
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) heading anchors percent-encode UTF-8 URLs, keep inline comments, and omit multiline setext IDs
    def test_heading_anchor_matches_mdbook_utf8_urls_comments_and_multiline_setext(self) -> None:
        summary = "# Summary\n\n- [Page](00-page.md)\n"
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-page.md": (
                        "First\n"
                        "Second [bad](absent.md)\n"
                        "======\n\n"
                        "## [Scope](https://example.com/café)\n\n"
                        "## A<!-- note -->B\n\n"
                        "Bad [u](#a-hrefhttpsexamplecomcaféscopea), [c1](#ab), "
                        "[c2](#a-note-b), [s](#first-second).\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            for needle in (
                "00-page.md:2: broken link 'absent.md'",
                "missing anchor '#a-hrefhttpsexamplecomcaféscopea'",
                "missing anchor '#ab'",
                "missing anchor '#a-note-b'",
                "missing anchor '#first-second'",
            ):
                self.assertTrue(any(needle in e for e in errors), (needle, errors))

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-page.md": (
                        "Single\n"
                        "======\n\n"
                        "## [Scope](https://example.com/café)\n\n"
                        "## A<!-- note -->B\n\n"
                        "Good [s](#single), [u](#a-hrefhttpsexamplecomcafc3a9scopea), "
                        "[c](#a---note---b).\n"
                    ),
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) pulldown-cmark 0.7.2 list_nesting persists after a closed quoted list but decrements on root finish_list
    def test_pulldown_cmark_0_7_2_list_nesting_across_quoted_and_root_lists(self) -> None:
        summary = "# Summary\n\n- [Scope](00-scope.md)\n- [Decisions](decisions.md)\n"
        scope = "# Scope\n\nSee [D999](decisions.md#d999).\n"
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-scope.md": scope,
                    "decisions.md": "# Decisions\n\n> - Item\n\nParagraph\n+ Item\n    ### D999\n",
                },
            )
            self.assertEqual(check_book(book_dir), [])

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-scope.md": scope,
                    "decisions.md": "# Decisions\n\n- Item\n\nParagraph\n+ Item\n    ### D999\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("undefined decision citation 'D999'" in e for e in errors), errors)
            self.assertTrue(any("missing anchor '#d999' in 'decisions.md'" in e for e in errors), errors)

    # keep: (b) SUMMARY.md clears in_numbered_first after a comment or fenced code block before a suffix chapter
    def test_summary_accepts_suffix_chapter_after_comment_or_fenced_code(self) -> None:
        for separator in ("<!-- comment -->", "```text\ncode\n```"):
            with self.subTest(separator=separator), TemporaryDirectory() as tmp:
                book_dir = _write_book(
                    Path(tmp),
                    {
                        "SUMMARY.md": f"# Summary\n\n# Part\n\n{separator}\n\n[Suffix](suffix.md)\n",
                        "suffix.md": "# Suffix\n\nBody.\n",
                    },
                )
                self.assertEqual(check_book(book_dir), [])

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n# Part\n\n[Ignored](ignored.md)\n",
                    "ignored.md": "# Ignored\n\nBody.\n",
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any("unbulleted chapter directly after a part heading is ignored" in e for e in errors),
                errors,
            )

    # keep: (a) --rendered-dir resolves whole-document anchors (plus #top), scans <main> links, and checks <main> heading parity
    def test_rendered_dir_verifies_html_anchors_and_heading_agreement(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            book_dir = _write_book(
                root,
                {
                    "SUMMARY.md": "# Summary\n\n- [Scope](00-scope.md)\n",
                    "00-scope.md": (
                        "# Scope\n\n"
                        "See [Scope](#scope), [Named](#named-target), "
                        "[Chrome](#sidebar), and [Top](#top).\n"
                    ),
                },
            )
            rendered = root / "rendered"
            rendered.mkdir()
            (rendered / "00-scope.html").write_text(
                '<html><body><nav id="sidebar">'
                '<h1 id="menu-title">Book</h1><a href="chrome-only.html">Nav</a>'
                "</nav><main>"
                '<h1 id="scope"><a class="header" href="#scope">Scope</a></h1>'
                '<a name="named-target"></a>'
                '<p><a href="#sidebar">the contents</a> <a href="#top">the top</a> '
                '<a href="#TOP">TOP</a></p>'
                "</main></body></html>",
                encoding="utf-8",
            )
            self.assertEqual(check_book(book_dir, rendered_dir=rendered), [])
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["--book-dir", str(book_dir), "--rendered-dir", str(rendered)]), 0
                )

            (book_dir / "src" / "00-scope.md").write_text(
                "# Scope\n\nSee [Missing](#missing) and [Scope](#scope).\n",
                encoding="utf-8",
            )
            (rendered / "00-scope.html").write_text(
                '<html><body><nav id="sidebar"></nav><main><h1>Scope</h1></main></body></html>',
                encoding="utf-8",
            )
            errors = check_book(book_dir, rendered_dir=rendered)
            self.assertTrue(any("missing anchor '#missing'" in e for e in errors), errors)
            self.assertTrue(any("missing anchor '#scope'" in e for e in errors), errors)
            self.assertTrue(
                any("static heading anchors disagree with rendered HTML" in e for e in errors),
                errors,
            )
            with redirect_stderr(StringIO()):
                self.assertEqual(
                    main(["--book-dir", str(book_dir), "--rendered-dir", str(rendered)]), 1
                )

            (rendered / "00-scope.html").unlink()
            missing_file_errors = check_book(book_dir, rendered_dir=rendered)
            self.assertTrue(
                any("missing rendered HTML for '00-scope.md'" in e for e in missing_file_errors),
                missing_file_errors,
            )
            missing_dir_errors = check_book(book_dir, rendered_dir=root / "absent-rendered")
            self.assertTrue(
                any("missing rendered HTML directory" in e for e in missing_dir_errors),
                missing_dir_errors,
            )

    # keep: (b) multiline image alt breaks render as spaces in setext heading IDs while plain text breaks omit IDs
    def test_multiline_image_alt_in_setext_heading_keeps_mdbook_id(self) -> None:
        summary = "# Summary\n\n- [Page](00-page.md)\n"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            book_dir = _write_book(
                root,
                {
                    "SUMMARY.md": summary,
                    "00-page.md": (
                        "![First\n"
                        "Second](https://example.com/p.png)\n"
                        "======\n\n"
                        "[Image](#img-srchttpsexamplecomppng-altfirst-second-).\n"
                    ),
                },
            )
            self.assertEqual(check_book(book_dir), [])
            rendered = root / "rendered"
            rendered.mkdir()
            (rendered / "00-page.html").write_text(
                '<html><body><main>'
                '<h1 id="img-srchttpsexamplecomppng-altfirst-second-">'
                '<a class="header" href="#img-srchttpsexamplecomppng-altfirst-second-">'
                '<img src="https://example.com/p.png" alt="First Second" /></a></h1>'
                "</main></body></html>",
                encoding="utf-8",
            )
            self.assertEqual(check_book(book_dir, rendered_dir=rendered), [])

        for alt_lines, good_anchor, bad_anchor, rendered_alt in (
            (
                "First \nSecond",
                "img-srchttpsexamplecomppng-altfirst--second-",
                "img-srchttpsexamplecomppng-altfirst-second-",
                "First  Second",
            ),
            (
                "First  \nSecond",
                "img-srchttpsexamplecomppng-altfirst-second-",
                "img-srchttpsexamplecomppng-altfirst--second-",
                "First Second",
            ),
            (
                "First \t\nSecond",
                "img-srchttpsexamplecomppng-altfirst-second-",
                "img-srchttpsexamplecomppng-altfirst---second-",
                "First Second",
            ),
        ):
            with self.subTest(alt_lines=alt_lines), TemporaryDirectory() as tmp:
                root = Path(tmp)
                book_dir = _write_book(
                    root,
                    {
                        "SUMMARY.md": summary,
                        "00-page.md": (
                            f"![{alt_lines}](https://example.com/p.png)\n"
                            "======\n\n"
                            f"[Image](#{good_anchor}).\n"
                        ),
                    },
                )
                self.assertEqual(check_book(book_dir), [])
                rendered = root / "rendered"
                rendered.mkdir()
                (rendered / "00-page.html").write_text(
                    "<html><body><main>"
                    f'<h1 id="{good_anchor}">'
                    f'<a class="header" href="#{good_anchor}">'
                    f'<img src="https://example.com/p.png" alt="{rendered_alt}" /></a></h1>'
                    f'<p><a href="#{good_anchor}">Image</a>.</p>'
                    "</main></body></html>",
                    encoding="utf-8",
                )
                self.assertEqual(check_book(book_dir, rendered_dir=rendered), [])

                (book_dir / "src" / "00-page.md").write_text(
                    f"![{alt_lines}](https://example.com/p.png)\n"
                    "======\n\n"
                    f"[Wrong](#{bad_anchor}).\n",
                    encoding="utf-8",
                )
                wrong_errors = check_book(book_dir)
                self.assertTrue(
                    any(f"missing anchor '#{bad_anchor}'" in e for e in wrong_errors),
                    wrong_errors,
                )

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-page.md": (
                        "Lead\n"
                        "![First\n"
                        "Second](https://example.com/p.png)\n"
                        "======\n\n"
                        "[Bad](#lead-img-srchttpsexamplecomppng-altfirst-second-).\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(
                any(
                    "missing anchor '#lead-img-srchttpsexamplecomppng-altfirst-second-'" in e
                    for e in errors
                ),
                errors,
            )

    # keep: (b) pulldown-cmark 0.7.2 requires "> " to interrupt a paragraph so ">- Item" does not persist list_nesting
    def test_blockquote_without_space_does_not_interrupt_paragraph(self) -> None:
        summary = "# Summary\n\n- [Example](00-example.md)\n- [Decisions](decisions.md)\n"
        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": summary,
                    "00-example.md": (
                        "# Example\n\n"
                        "Paragraph\n"
                        ">- Item\n\n"
                        "Following paragraph\n"
                        "+ Item\n"
                        "    ### Topic\n\n"
                        "See [Topic](#topic) and D999.\n"
                    ),
                    "decisions.md": (
                        "# Decisions\n\n"
                        "Paragraph\n"
                        ">- Item\n\n"
                        "Following paragraph\n"
                        "+ Item\n"
                        "    ### D999\n"
                    ),
                },
            )
            errors = check_book(book_dir)
            self.assertTrue(any("missing anchor '#topic'" in e for e in errors), errors)
            self.assertTrue(any("undefined decision citation 'D999'" in e for e in errors), errors)

        with TemporaryDirectory() as tmp:
            book_dir = _write_book(
                Path(tmp),
                {
                    "SUMMARY.md": "# Summary\n\n- [Example](00-example.md)\n",
                    "00-example.md": (
                        "# Example\n\n"
                        "Paragraph\n"
                        "> - Item\n\n"
                        "Following paragraph\n"
                        "+ Item\n"
                        "    ### Topic\n\n"
                        "See [Topic](#topic).\n"
                    ),
                },
            )
            self.assertEqual(check_book(book_dir), [])

    # keep: (b) CI preflight (--no-fragment-checks) defers HTML named targets to --rendered-dir while keeping source checks
    def test_preflight_defers_fragment_checks_to_rendered_dir(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            book_dir = _write_book(
                root,
                {
                    "SUMMARY.md": "# Summary\n\n- [Scope](00-scope.md)\n",
                    "00-scope.md": (
                        "# Scope\n\n"
                        'Text <a name="named-target"></a>.\n\n'
                        "See [Named](#named-target).\n"
                    ),
                },
            )
            static_errors = check_book(book_dir)
            self.assertTrue(
                any("missing anchor '#named-target'" in e for e in static_errors), static_errors
            )

            self.assertEqual(check_book(book_dir, check_fragments=False), [])
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["--book-dir", str(book_dir), "--no-fragment-checks"]), 0
                )

            rendered = root / "rendered"
            rendered.mkdir()
            (rendered / "00-scope.html").write_text(
                '<html><body><main>'
                '<h1 id="scope"><a class="header" href="#scope">Scope</a></h1>'
                '<p>Text <a name="named-target"></a>.</p>'
                "</main></body></html>",
                encoding="utf-8",
            )
            self.assertEqual(check_book(book_dir, rendered_dir=rendered), [])
            with self.assertRaises(ValueError):
                check_book(book_dir, rendered_dir=rendered, check_fragments=False)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as cm:
                main(
                    [
                        "--book-dir",
                        str(book_dir),
                        "--rendered-dir",
                        str(rendered),
                        "--no-fragment-checks",
                    ]
                )
            self.assertNotEqual(cm.exception.code, 0)

            (book_dir / "src" / "orphan.md").write_text("# Orphan\n", encoding="utf-8")
            (book_dir / "src" / "00-scope.md").write_text(
                "# Scope\n\n"
                "See [Broken](absent.md#named-target), [Missing][undef], and D999.\n",
                encoding="utf-8",
            )
            preflight_errors = check_book(book_dir, check_fragments=False)
            for needle in (
                "orphan chapter not listed in SUMMARY.md: orphan.md",
                "broken link 'absent.md#named-target'",
                "undefined reference link 'undef'",
                "undefined decision citation 'D999'",
            ):
                self.assertTrue(
                    any(needle in e for e in preflight_errors), (needle, preflight_errors)
                )

    # keep: (b) --rendered-dir maps README.md to index.html, matches empty id="", and validates rendered <a href> and README cross-links
    def test_rendered_dir_maps_readme_to_index_and_matches_empty_heading_id(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            book_dir = _write_book(
                root,
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Intro](README.md)\n"
                        "- [Chapter](chapter/README.md)\n"
                    ),
                    "README.md": (
                        "# !!!\n\n"
                        "See [Second](#-1).\n\n"
                        "## ???\n"
                    ),
                    "chapter/README.md": "# Overview\n\nSee [Overview](#overview).\n",
                },
            )
            rendered = root / "rendered"
            (rendered / "chapter").mkdir(parents=True)
            (rendered / "index.html").write_text(
                '<html><body><nav><a href="chrome-only.html">Nav</a></nav><main>'
                '<h1 id=""><a class="header" href="#">!!!</a></h1>'
                '<p>See <a href="#-1">Second</a> and '
                '<a href="chapter/index.html#overview">Chapter</a>.</p>'
                '<h2 id="-1"><a class="header" href="#-1">???</a></h2>'
                "</main></body></html>",
                encoding="utf-8",
            )
            (rendered / "chapter" / "index.html").write_text(
                '<html><body><main>'
                '<h1 id="overview"><a class="header" href="#overview">Overview</a></h1>'
                '<p>See <a href="#overview">Overview</a>.</p>'
                "</main></body></html>",
                encoding="utf-8",
            )
            self.assertEqual(check_book(book_dir, rendered_dir=rendered), [])

            (rendered / "index.html").write_text(
                '<html><body><main>'
                '<h1 id=""><a class="header" href="#">!!!</a></h1>'
                '<p><a href="chapter/README.html#overview">Broken</a> '
                '<a href="chapter/index.html#missing">Missing</a></p>'
                '<h2 id="-1"><a class="header" href="#-1">???</a></h2>'
                "</main></body></html>",
                encoding="utf-8",
            )
            rendered_href_errors = check_book(book_dir, rendered_dir=rendered)
            self.assertTrue(
                any("broken rendered link 'chapter/README.html#overview'" in e for e in rendered_href_errors),
                rendered_href_errors,
            )
            self.assertTrue(
                any(
                    "missing rendered anchor '#missing' in 'chapter/index.html'" in e
                    for e in rendered_href_errors
                ),
                rendered_href_errors,
            )

            (book_dir / "src" / "README.md").write_text(
                "# !!!\n\n"
                "See [Chapter](chapter/README.md#overview) and [Second](#-1).\n\n"
                "## ???\n",
                encoding="utf-8",
            )
            for readme_errors in (
                check_book(book_dir),
                check_book(book_dir, check_fragments=False),
                check_book(book_dir, rendered_dir=rendered),
            ):
                self.assertTrue(
                    any("broken mdBook README link 'chapter/README.md#overview'" in e for e in readme_errors),
                    readme_errors,
                )

            (book_dir / "src" / "README.md").write_text(
                "# !!!\n\nSee [Second](#-1).\n\n## ???\n",
                encoding="utf-8",
            )
            (rendered / "index.html").write_text(
                '<html><body><main>'
                "<h1>!!!</h1>"
                '<h2 id="-1"><a class="header" href="#-1">???</a></h2>'
                "</main></body></html>",
                encoding="utf-8",
            )
            errors = check_book(book_dir, rendered_dir=rendered)
            self.assertTrue(
                any("static heading anchors disagree with rendered HTML" in e for e in errors),
                errors,
            )

    # keep: (b) rendered link resolver rejects file URLs with a trailing slash while keeping real directory URLs and cross-page chrome/#top fragments
    def test_rendered_links_enforce_trailing_slash_directory_and_whole_doc_fragments(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            book_dir = _write_book(
                root,
                {
                    "SUMMARY.md": (
                        "# Summary\n\n"
                        "- [Intro](intro.md)\n"
                        "- [Section](section.md)\n"
                        "- [Dir](dir/README.md)\n"
                    ),
                    "intro.md": "# Intro\n\nBody.\n",
                    "section.md": "# Section\n\nBody.\n",
                    "dir/README.md": "# Dir\n\nBody.\n",
                },
            )
            rendered = root / "rendered"
            (rendered / "dir").mkdir(parents=True)
            (rendered / "section.html").write_text(
                '<html><body><nav id="sidebar"></nav><main>'
                '<h1 id="section"><a class="header" href="#section">Section</a></h1>'
                "</main></body></html>",
                encoding="utf-8",
            )
            (rendered / "dir" / "index.html").write_text(
                '<html><body><nav id="sidebar"></nav><main>'
                '<h1 id="dir"><a class="header" href="#dir">Dir</a></h1>'
                "</main></body></html>",
                encoding="utf-8",
            )
            (rendered / "intro.html").write_text(
                '<html><body><nav id="sidebar"><a href="missing-chrome.html">Nav</a></nav><main>'
                '<h1 id="intro"><a class="header" href="#intro">Intro</a></h1>'
                '<p><a href="dir/">Dir</a> <a href="dir/#dir">Dir heading</a> '
                '<a href="section.html#sidebar">Section sidebar</a> '
                '<a href="section.html#top">Section top</a></p>'
                "</main></body></html>",
                encoding="utf-8",
            )
            self.assertEqual(check_book(book_dir, rendered_dir=rendered), [])

            (rendered / "intro.html").write_text(
                '<html><body><nav id="sidebar"></nav><main>'
                '<h1 id="intro"><a class="header" href="#intro">Intro</a></h1>'
                '<p><a href="section.html/">Bad file slash</a> '
                '<a href="section.html/#section">Bad file slash anchor</a></p>'
                "</main></body></html>",
                encoding="utf-8",
            )
            errors = check_book(book_dir, rendered_dir=rendered)
            self.assertTrue(
                any("broken rendered link 'section.html/'" in e for e in errors),
                errors,
            )
            self.assertTrue(
                any("broken rendered link 'section.html/#section'" in e for e in errors),
                errors,
            )


if __name__ == "__main__":
    unittest.main()
