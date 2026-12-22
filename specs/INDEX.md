# Binary Jolt Specifications Index

This index lists every active specification directly under `specs/`. A spec proposes a major change before it is implemented. When the change lands, its design and rationale move into the [Binary Jolt book](../docs/book/src/00-scope.md), and the spec and its row here are deleted.

## Status Values

Every specification directly under `specs/` uses a closed status vocabulary:

- `current` describes an implemented feature or a rule that governs the current codebase.
- `proposed` describes an accepted or draft design awaiting implementation.
- `superseded-by: <path>` points to the replacement, which records a matching `Supersedes` entry.
- `retired` marks a specification without a direct replacement.

## Supersession Grammar

`scripts/check_specs_index.py` parses every `Supersedes` and `Superseded by` metadata row and the `Supersession` column below as a sequence of complete clauses separated by `,` or sentence-ending `. `. Semicolons in prose outside opaque Markdown link spans (destinations, titles, and link labels) and unconsumed trailing qualifications (such as `; §2 remains in force`) fail the check.

- **Empty entry**: leave the cell blank or write `—`.
- **Spec reference (`<ref>`)**: write a relative Markdown link (`[label](path.md)` or `[label](path.md#heading)`) or a repo-root path (`` `specs/...md` `` or `` `docs/...md` ``, optionally without backticks). Local fragment links (`#heading`) must target a rendered Markdown heading or a plain top-level HTML anchor (such as `<a id="...">` or `<a name="...">`) outside raw `<select>`, `<template>`, `<svg>`, and `<math>` HTML tree-construction nesting; `scripts/check_specs_index.py` enforces this narrowed fragment grammar rather than full WHATWG HTML5 parsing.
- **Whole-spec replacement**: write `[Supersedes [and] | and] <ref>`, optionally followed by `(whole spec)`, `(whole draft)`, or a dated note such as `(Nov 30)` or `(2026-11-30, <fields>)` whose comma-separated metadata fields use only `status <current|proposed|draft|retired|frozen>`, `design frozen`, or `written against [the] <baseline>` and contain no scope or exception terms. Whole-spec replacements must form an acyclic graph (no self-replacements or cycles) and require reciprocal `superseded-by: <path>` status and matching `Supersedes` and `specs/INDEX.md` entries.
- **Partial amendment**: write `Amends <ref>`, `the <parts> of|in <ref>` (without whole-scope words), `<ref> §<num>[–§<num>] ["Title"]`, `<ref> (lines ...)` / `(sections ...)`, or a `<ref>` with a `#heading` fragment. Partial clauses may include a descriptive parenthetical without scope-exception words, comma-separated `its ...` sub-part continuations after `Amends`, a leading `No earlier <...> draft.` sentence, and (when the cell has no whole-spec replacement) a trailing `Its <...> stay as they are.` or `remain unchanged.` sentence.
- **Non-spec citations**: write `[and] [the] paper §<num>[...]` (optionally followed by `where ...` without scope terms) or an external `http://` / `https://` Markdown link.

## Active Specifications (`specs/`)

| Spec | Status | Scope | Supersession |
|---|---|---|---|
| [One size law for every registration row](general-admission-rows.md) | `proposed` | Registration catalogue, record law, soundness certificate and continuation profiles | — |
