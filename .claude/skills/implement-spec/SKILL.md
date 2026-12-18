---
name: implement-spec
description: One-shot implementation of an approved spec, ending with the spec folded into the book and deleted
argument-hint: "[spec file path]"
---

<Purpose>
Take an approved spec and implement it: plan the work, execute in parallel where possible, run checks until they pass, and validate the result. Then fold the spec's content into the Binary Jolt book (`docs/book/src/`) and delete the spec, so the pull request lands the code and its documentation together.

This skill needs write access to a checkout of the repository, because it creates commits on the pull request branch.
</Purpose>

<Execution_Policy>
- The spec is the source of truth. Implement what it says, not more.
- Read CLAUDE.md for project conventions, testing requirements, and architecture.
- Each phase must complete before the next begins.
- Run independent work in parallel within a phase where possible.
- Resolve routine implementation choices from the spec and repository conventions. For ambiguity affecting correctness, scope, or acceptance criteria, ask the user one focused question (on the pull request if the user asked you to work there) and continue unaffected work.
- Do not add features, refactor code, or make improvements beyond the spec.
- If maintainers have not approved the spec, say so. An explicit user instruction to implement it is sufficient authorization; otherwise ask for approval.
- Keep the verifier's trust boundary: treat every proof byte as untrusted, and enforce public-boundary invariants in release builds with typed errors.
</Execution_Policy>

<Steps>

## Phase 1: Plan

1. **Read the spec**: If a path is provided in `{{ARGUMENTS}}`, use that. Otherwise find the spec this branch adds: `git diff --name-only $(git merge-base HEAD origin/HEAD) -- specs/`, excluding `TEMPLATE.md` and `INDEX.md`. If there is none or more than one, ask the user.
2. **Read CLAUDE.md**: Understand architecture, conventions, and testing requirements.
3. **Read the book**: Read the chapters that cover the area the spec changes, and the chapter its Documentation section names (`docs/book/src/SUMMARY.md` lists them).
4. **Explore relevant code**: Use search subagents, if available, to understand the modules, types, and patterns the implementation will touch.
5. **Map the evaluation**: For each acceptance criterion, name the test, fixture, or benchmark that will check it. For each new test, note its keep class from `.claude/skills/test-policy/SKILL.md`. Note whether proof or key bytes change.
6. **Create the implementation plan**: Based on the spec's Intent and Execution sections, determine:
   - Files to create, modify, or remove
   - Order of changes (dependencies first)
   - How existing patterns and abstractions should be extended
   - Which tasks can run in parallel and which must run in sequence
7. **Show the plan** to the user before editing (post it on the pull request only if the user asks):

```
**Implementation plan for: {spec title}**

**Changes:**
1. {file/module}: {what changes and why}
2. ...

**Order:** {dependency chain}
**Parallel tasks:** {which can run simultaneously}
**Estimated scope:** {number of files, rough line count}
```

## Phase 2: Execute

1. **Implement** all changes from the plan.
   - Run independent tasks in parallel using subagents where beneficial.
   - Follow the code style, lint policy, and comment policy in CLAUDE.md.
   - Start each new test with `// keep: (x) <reason>`, and keep added test lines below added production lines.
   - Performance is critical: avoid regressions in hot paths.
   - If proof or key bytes change, regenerate the fixtures as the book's Formats and epochs chapter (`docs/book/src/08-formats.md`) describes.
2. **Commit** with clear, well-scoped Conventional Commits messages as logical units complete.

## Phase 3: QA

Run Cargo on a machine with enough memory (see CLAUDE.md). Run the checks in sequence until all pass (up to 5 cycles). Repeat a check only when a failure or a later change requires it; complete the full set before handoff.

1. **Format**: `cargo fmt -q`, then `taplo fmt` if TOML files changed.
2. **Lint**: `just clippy`, which runs Clippy on the feature sets that CI checks.
3. **Test**: Run the spec's evaluation criteria, plus `cargo nextest run --locked -p <crate> --cargo-quiet` for each touched crate, with the features its tests need (for example `--features test-utils` for `binary-jolt-prover` and `binary-jolt-verifier`). Never use `cargo test`, except `cargo test --doc`.
4. **Fast CI checks**: `QUICK_LINTS_BASE=$(git merge-base HEAD origin/HEAD) QUICK_LINTS_HEAD=$(git rev-parse HEAD) bash scripts/ci/quick-lints.sh`.
5. **Fix** any failures and repeat.

If the same error persists 3 times, stop and describe the fundamental issue to the user.

## Phase 4: Validate

Validate the result, reusing Phase 3 results unless later changes invalidate them:

1. **Correctness**: All spec evaluation criteria pass.
2. **Performance**: For each expectation in the spec's Performance section, compare a base build with the head build using paired runs of `crates/binary-jolt-bench-prod` (`cargo bench --locked -p binary-jolt-bench-prod --bench real_programs -- --against <base executable>`; its `README.md` describes the options). Confirm that each measure moved in the declared direction or stayed within the declared tolerance.
3. **Code review**: Self-review for consistency with existing patterns, missing edge cases, and unnecessary changes beyond the spec. Check the diff against the comment and test policies in CLAUDE.md.
4. **Soundness**: If the change touches the verifier, the transcript, or the wire format, check that the verifier checks every new input before using it, that each new rejection returns a typed error and has a soundness test (class (e)), and that the wire fixtures match the new bytes.

Fix any issues found and re-validate.

## Phase 5: Finalize

1. **Fold the spec into the book**: Add the spec's design to the chapter its Documentation section names, or to a new chapter that you add to `docs/book/src/SUMMARY.md`. Write for a reader who never saw the spec, at the book's level of detail (CLAUDE.md, Docs and specs): what the change does and why, with the math, and no file paths, `path.rs::Symbol` citations, internal constants or byte layouts in the prose. Name at most a few entry points in the chapter's "In the code" paragraph. Keep the design rationale from Alternatives Considered in the chapter, or add it to Appendix C (`docs/book/src/decisions.md`). Leave out the process sections (Acceptance Criteria, Testing Strategy, Execution) unless they state facts the book needs.
2. **Delete the spec**: Remove `specs/<feature-name>.md` and its row in `specs/INDEX.md`, and remove any links to it (`rg -n '<feature-name>\.md'`).
3. **Check the docs**: Run `python3 -B scripts/check_specs_index.py`, `python3 -B scripts/ci/check_docs_book.py --no-fragment-checks`, and `python3 -B scripts/check_doc_citations.py`. If mdBook is installed, also run `mdbook build docs/book`.
4. **Push** the commits to the pull request branch if the user asked you to; otherwise ask first.
5. **Summarize** for the user (post on the pull request only if the user asks):

```
**Implementation complete for: {spec title}**

**Changes made:**
- {file}: {summary}
- ...

**Evaluation results:**
- {criterion 1}: PASS
- {criterion 2}: PASS
- ...

**Tests:** {crates and features run}: all passing
**Lint:** Clean
**Book:** {chapters updated}; spec folded in and deleted
```

</Steps>

Task: Implement the spec. {{ARGUMENTS}}
