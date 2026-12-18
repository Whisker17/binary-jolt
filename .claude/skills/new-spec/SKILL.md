---
name: new-spec
description: Create a new spec through a Socratic interview, filling each section of specs/TEMPLATE.md until no ambiguity remains
arguments: "<feature-name>"
---

Create a spec file in `specs/` by interviewing the user to fill each section of the template. The goal is a spec that passes `/analyze-spec` with no open questions on the first try.

A spec proposes a change before it is implemented. When the change lands, `/implement-spec` folds the spec's content into the book (`docs/book/src/`) and deletes the spec. Write each section so that it can become book text: state behaviour and rationale, not history.

## Steps

### 1. Initialize

1. Validate the argument: lowercase letters, digits, and dashes only (e.g. `streaming-prover`). Reject anything else, and reject a name that `specs/` already uses.
2. Get the GitHub username: run `gh api user --jq .login`. If `gh` is unavailable, ask the user.
3. Get today's date in `YYYY-MM-DD` format.
4. Read `specs/TEMPLATE.md` for the required sections and `specs/INDEX.md` for the status values.
5. Read `CLAUDE.md` for the crate codemap, the protocol pipeline, the trust boundary, and the test policy.
6. Read `docs/book/src/SUMMARY.md` and the chapters that cover the area the feature name suggests, then explore the code there (use a search subagent if one is available). These facts inform your questions.

### 2. Interview, section by section

Walk through each template section with the user. For each section, ask targeted questions until you can write it without ambiguity. Do NOT move to the next section until the current one is clear.

**One question at a time. Never batch.**

#### Summary
Ask: "In one paragraph, what problem does this solve and why does it matter?"

#### Intent: Goal
Ask: "What are we building? Can you state the primary objective in one sentence?" Follow up on abstractions, types, and boundaries if they are unclear.

#### Intent: Invariants

Before asking the user anything, form a hypothesis from the Summary and Goal:
1. List the existing invariants the feature is likely to touch, and for each whether the feature should *preserve* it or *change* it. Candidates in this repository: the proof and key bytes (book chapter Formats and epochs), the transcript order, the verifier's trust boundary (every proof byte is untrusted), the admitted parameter rows and soundness certificate, the grinding sites, and the consistency of prover and verifier on stage order and public values.
2. For each, find the check that guards it today: the verifier function or typed error that enforces it, and the tests or fixtures that pin it (`rg` the crate's `tests/` and the wire fixtures).
3. Independently, list the properties that would have to hold for the Goal to be correct and that no existing check covers. Each is a candidate for a new test.

Present the hypothesis to the user in one pass:
```
Based on the Summary and Goal, I think this feature likely:
- Preserves: {invariant X, checked by ...}
- Changes: {invariant Y, because ...}
- Needs new checks: {A: "...", B: "..."}

Does this match your intent? What would you add, remove, or change?
```

Then follow up with the open-ended prompt: "What other properties must always hold? What would break if the implementation is wrong?"

For each invariant, record where it will be enforced: a verifier check with a typed error, a type, or a test. Record the result in the Invariants section.

#### Intent: Non-Goals
Ask: "What is explicitly out of scope?" Push back if non-goals are vague: "you said 'not performance-critical', but the round kernels in `crates/binary-jolt-kernels/src/round/` run in every sumcheck round. Is there a concrete budget?"

#### Evaluation: Acceptance Criteria
Ask: "What check would prove this works? Give me concrete, checkable criteria." Each criterion must be a checkbox item. Name the behaviour and the evidence required; reuse existing coverage when it suffices, and add tests only for distinct gaps.

#### Evaluation: Testing Strategy
Ask: "Which existing tests must keep passing? Which new tests are needed?" For each new test, record its keep class from `.claude/skills/test-policy/SKILL.md`: (a) public contract, (b) bug regression, (c) ground-truth invariant, (d) wire or format compatibility, (e) soundness rejection. Ask whether the change alters proof or key bytes, so that the wire fixtures must be regenerated, and whether it needs CUDA coverage as well as CPU coverage.

#### Evaluation: Performance

Before asking the user anything, form a hypothesis from the information collected so far:
1. Which prover stages, kernels, or verifier paths the feature touches, and in which direction it is likely to move prover time, verifier time, proof size, and peak memory.
2. Which benchmark measures that: `crates/binary-jolt-bench-prod` reports timings, peak RSS, and proof size, and compares two builds with paired runs (its `README.md` describes them).

Present the hypothesis to the user in one pass:
```
Based on the Summary, Goal, and Invariants, I think this feature likely:
- Moves: {prover time: direction, rough magnitude}, {proof size: ...}
- Is measured by: {benchmark profile and options}

Does this match your expectations? What would you add, remove, or change?
```

Then follow up with the open-ended prompt: "Beyond these, are there other performance expectations, such as memory budgets or throughput targets? Or is 'no regression' sufficient, and if so, which benchmark verifies it?"

Record the expectations and the benchmarks that check them in the Performance section.

#### Design: Architecture
Ask: "How does this fit into the existing system?" Use the codemap and your exploration to suggest which crates and modules are affected, and on which side of the verifier's trust boundary the change sits. Ask about type parameters, trait implementations, and module boundaries.

#### Design: Alternatives Considered
Ask: "What other approaches did you consider? Why this one?" If the user says "none", probe: "What's the simplest approach that could work? Why isn't that sufficient?"

#### Documentation
Ask: "Which chapter of the Binary Jolt book (`docs/book/src/`) will absorb this spec when it lands? Does it need a new chapter in `SUMMARY.md`, new sections, or diagrams?"

#### Execution (optional)
Ask: "Any implementation direction you want to capture? Algorithmic approach, optimizations, modules to touch? Or should the implementer derive this from intent and evaluation?"

#### References
Ask: "Any papers, issues, pull requests, or prior art to link?"

### 3. Write the spec

Once all sections are filled, create `specs/<feature-name>.md` with the template fully populated:
- `[Feature Name]`: the feature name from the interview
- `Author(s)`: `@<github-username>`
- `Created`: today's date
- `Status`: `proposed` (from the closed vocabulary in `specs/INDEX.md`: `current`, `proposed`, `superseded-by: <path>`, `retired`; never `implemented`)
- `PR`: empty until the pull request exists
- All sections filled from the interview answers

Cite Rust as `path.rs::Symbol`, never by line number.

Then add a row for `specs/<feature-name>.md` to the `Active Specifications` table in `specs/INDEX.md`, in alphabetical order, with status `` `proposed` ``. Verify with `python3 -B scripts/check_specs_index.py`.

### 4. Review with the user

Show the complete spec to the user. Ask: "Does this capture everything? Anything to add or change?" Make edits until the user is satisfied.

### 5. Next steps

Print:
```
Spec created: specs/<feature-name>.md (registered in specs/INDEX.md)

Next steps:
1. Review the spec above
2. Run `/analyze-spec specs/<feature-name>.md` to check it for ambiguity
3. Open a pull request with the spec and its index row for maintainers to review
4. Once maintainers approve it, run `/implement-spec specs/<feature-name>.md`
```

Do NOT modify `TEMPLATE.md` itself.
