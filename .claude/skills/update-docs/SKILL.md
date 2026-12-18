---
name: update-docs
description: Analyze code changes since a base commit and update the Binary Jolt book (docs/book/src/) to match
argument-hint: <base-commit>
allowed-tools: Bash, Read, Edit, Write, Glob, Grep, Task
---

You are updating the Binary Jolt book in `docs/book/src/` to match the code changes since a base commit. The book describes the protocol, the security argument and the verifier contract at the design level (CLAUDE.md, Docs and specs). It must agree with the code, but it does not mirror it: most code changes need no book update. Where the book and the code disagree, the code wins and the book changes.

This skill edits book chapters and `docs/book/src/SUMMARY.md`. It does not edit `specs/`: a spec is a proposal, and `/implement-spec` folds it into the book when its change lands.

The base commit is: $ARGUMENTS

If no base commit was provided, ask the user for one before proceeding.

## Step 1: Gather the diff

Run:
```
git diff --stat $ARGUMENTS..HEAD
git diff $ARGUMENTS..HEAD -- '*.rs'
```

Also read changed CUDA sources (`*.cu`, `*.cuh`), Lean files, and generated tables if the book cites them.

Read the diff carefully. Focus on understanding:
- What functionality changed or was added
- Whether proof or key bytes, the transcript order, or the admitted parameter rows changed
- Whether the verifier now accepts or rejects different inputs, or returns different errors
- Whether public APIs changed (new types, renamed functions, changed signatures)
- Whether new instructions, precompile families, configurations, or subsystems were introduced

## Step 2: Read the book outline

Read `docs/book/src/SUMMARY.md` to understand the current structure and what each chapter covers. Changes usually map to chapters as follows:

| Code area | Chapter |
|---|---|
| Fiat-Shamir transcript, hash suites, proof of work (`binary-jolt-transcript`, the verifier's `transcript/` and `grinding/`) | `01-transcript.md` |
| Bit-table commitment and WHIR openings (`binary-jolt-pcs`, the verifier's `whir/`) | `02-commitment.md` |
| Execution relation: registers, bytecode, memory layout, advice (`binary-jolt-arith`, `binary-jolt-isa`) | `03-execution.md` |
| Polynomial relations and sumcheck stages (the verifier's `claims/` and `stages/`) | `protocol/piop.md`, `protocol/architecture.md` |
| Precompile families (`binary-jolt-keccak*`, `binary-jolt-secp256k1`, `binary-jolt-xbigint`, the arith crate's `family/`) | `04-families.md` |
| BitZ integer arithmetic (the verifier's `bitz/`) | `protocol/bitz.md`, `a-bitz-tables.md` |
| Batch order, `Bits` layout, descriptor rows | `05-layout.md` |
| Continuations and recursion (`binary-jolt-recursion`, the verifier's `continuation/`) | `06-continuations.md` |
| Soundness parameters, admission, certificates (the verifier's `admission/`, `binary-jolt-planner`) | `07-soundness.md`, `implementation/planners.md`, `appendix/planner-tables.md` |
| Proof and key bytes, registration, fixtures (`format.rs`, the verifier's `proof/`) | `08-formats.md` |
| Supported ISA, configurations, program modes | `guide/guests.md`, `guide/configurations.md` |
| Prover kernels and adapters (`binary-jolt-kernels`, `binary-jolt-prover`) | `implementation/prover.md` |
| Tracing and chunk planning (`binary-jolt-tracer`, `binary-jolt-trace`) | `implementation/tracing.md` |
| CUDA backend (`binary-jolt-cuda`) | `implementation/cuda.md` |
| Crate structure and data flow | `implementation/crates.md` |
| Lean development (`BinaryJoltQed/`, `binary-jolt-lean-gen`) | `security/formal-verification.md` |
| Benchmarks (`binary-jolt-bench-prod`) | `guide/benchmarks.md` |

Search the book for the symbols and paths the diff touches (`rg -n '<symbol>' docs/book/src`): every chapter that cites a changed or removed symbol needs a check.

## Step 3: Triage: decide what needs updating

Not every code change requires a book update. Apply this decision framework:

### Changes that DO NOT need book updates:
- Internal refactors, renames and moves that don't change the design, the format's structure or a public API
- Performance optimizations that don't change proof bytes, options, or documented costs
- Test changes
- CI changes
- Dependency bumps that don't move the locked upstream `a16z/jolt` revision the book links to
- Code style and formatting changes

### Changes that DO need book updates:
- Any change to proof or key bytes, the transcript order, or the admitted parameter rows
- Any change to what the verifier accepts or rejects, including bug fixes: a fix that changes what the verifier accepts changes its documented contract
- Changes to the public prover or verifier API
- New or changed instructions, configurations, precompile families, or program modes
- Changes to soundness parameters, grinding, or certified profiles
- Renamed or removed crates or entry points that a chapter's "In the code" paragraph names
- New optimizations or techniques novel enough to explain in the Implementation part

### Changes that may warrant a NEW chapter:
- A major new subsystem (e.g. a new precompile family or a new commitment scheme)
- A new user-facing workflow (e.g. a new way to prove, profile, or benchmark)

## Step 4: Report your findings

Before making any changes, present a summary to the user:

1. **Overview of code changes**: Brief description of what changed
2. **Book verdict**: One of:
   - **No book update needed**: explain why the changes don't affect the book
   - **Existing chapters need updates**: list which chapters and what needs changing
   - **New chapter(s) warranted**: describe what each would cover and where it fits in `SUMMARY.md`
3. **Proposed changes**: For each chapter you plan to modify or create, describe specifically what you'll change

If the user requested book edits, proceed to Step 5. If they requested only analysis or asked to approve edits first, stop after the findings and wait.

## Step 5: Make the changes

For each update:

1. Read the full current content of the chapter
2. Make targeted edits: preserve the existing style, tone, and structure
3. For new chapters:
   - Create the Markdown file in the appropriate subdirectory under `docs/book/src/`
   - Add the entry to `docs/book/src/SUMMARY.md` in the correct part
4. Keep the book accurate and concise, and match its existing style

### Writing rules (match the existing book):
- Write for a cryptographer or engineer who knows the paper's background but not this code base. Open a new chapter with what it covers and why it matters.
- State the design as the code implements it, not the history of how it changed.
- Stay at the design level: no file paths, `path.rs::Symbol` citations, internal constants, counts or byte layouts in prose. A chapter may end with one "In the code" paragraph naming crates and a few entry points.
- Where you do cite local Rust, use `path.rs::Symbol`, never a line number. Cite upstream `a16z/jolt` code with commit-pinned blob links at the revision locked in `Cargo.lock`; `scripts/check_doc_citations.py` documents the allowed forms.
- Link other chapters with relative paths. Do not link to `specs/`.
- Use LaTeX math as the existing chapters do, and standard mdBook conventions.

## Step 6: Check

Run:
```
python3 -B scripts/ci/check_docs_book.py --no-fragment-checks
python3 -B scripts/check_doc_citations.py
typos docs/book
```

If mdBook is installed, also run `mdbook build docs/book`. Fix every failure in the chapters you changed.
