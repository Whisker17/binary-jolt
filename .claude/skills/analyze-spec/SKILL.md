---
name: analyze-spec
description: Spec analysis with ambiguity scoring, as an interactive interview or a single-pass written report
argument-hint: "[spec file path]"
---

<Purpose>
Analyze a spec file using ambiguity scoring. The goal: make the spec clear enough for a one-shot implementation with zero clarifying questions.

This skill operates in two modes:
- **Interactive mode** (the default): a Socratic interview with the spec author, one question at a time, refining the spec until it is clear.
- **Single-pass mode**: one written report with every question at once, for example to post on the spec's pull request. If the pull request already has comments, read them first so that you do not re-ask answered questions.

Specification quality limits implementation quality: an implementer, human or agent, can only build what the spec makes unambiguous.
</Purpose>

<Execution_Policy>
- Gather codebase facts by exploring the code BEFORE asking about them
- Cite repository evidence (file path, symbol, or pattern) instead of asking the spec author to rediscover it
- Score ambiguity transparently
- Do not approve until ambiguity ≤ threshold (default 0.2)
- Allow early approval with a clear warning if ambiguity is still high
</Execution_Policy>

<Mode_Detection>
Detect which mode to use:
- **Single-pass mode**: the session is non-interactive (no TTY), or the user asks for a written report.
- **Interactive mode**: the user runs `/analyze-spec` in an interactive session.

When in doubt, default to interactive mode.
</Mode_Detection>

<Steps>

## Phase 1: Initialize

1. **Locate the spec**:
   - If a path is provided in `{{ARGUMENTS}}`, use that directly.
   - Otherwise, list the specs this branch adds or changes: `git diff --name-only $(git merge-base HEAD origin/HEAD) -- specs/`, excluding `TEMPLATE.md` and `INDEX.md`.
   - If exactly one matches, use it. If none or several match, list `specs/` and ask the user which one.
2. **Read the spec** thoroughly: understand all sections (Summary, Intent, Evaluation, Design, Documentation, Execution).
3. **Read the context**: `CLAUDE.md` for the codemap, the trust boundary, and the test policy, and the book chapters (`docs/book/src/`) that cover the area the spec changes.
4. **Explore the codebase**: Map the code relevant to the spec's intent, using a search subagent if one is available.
5. **Read prior comments (single-pass mode)**: If the spec has a pull request, read its comments with `gh pr view --json comments` to identify questions already asked and answered. Account for these when scoring; don't re-ask answered questions.

## Phase 2: Analyze

Score clarity across four dimensions (0.0–1.0 each):

| Dimension | Weight | What to assess |
|-----------|--------|---------------|
| Goal Clarity | 0.35 | Is the primary objective unambiguous? Can you state it in one sentence? Are key entities and relationships clear? |
| Constraint Clarity | 0.20 | Are boundaries, limitations, and non-goals clear? Does the spec say whether it changes proof or key bytes, the transcript, or the admitted parameter rows? |
| Success Criteria | 0.30 | Could you write a test that verifies success? Are acceptance criteria concrete? Does each invariant name the check that enforces it, and each new test its keep class from the test policy? |
| Context Clarity | 0.15 | Do we understand the existing system well enough to modify it safely? Does the spec say which side of the verifier's trust boundary it changes and which book chapter will absorb it? |

**Calculate ambiguity:**
`ambiguity = 1 - (goal × 0.35 + constraints × 0.20 + criteria × 0.30 + context × 0.15)`

For each dimension below 0.9, generate a targeted question that would improve it:
- Questions should expose ASSUMPTIONS, not gather feature lists
- If the scope is conceptually fuzzy, ask an ontology-style question about what the thing fundamentally IS
- Cite specific codebase context (files, types, patterns) when relevant

## Phase 3: Output (mode-dependent)

- **Single-pass mode**: one report with all findings. Follow `references/single-pass.md` (in this skill's directory) for the template.
- **Interactive mode**: Socratic interview. Follow `references/interactive.md` for the round protocol, challenge modes, and stop conditions.

</Steps>

<Examples>
<Good>
Probing how an invariant is checked:
```
The Intent → Invariants section says "the verifier rejects a chunk whose live
count exceeds its declared capacity." That is a soundness property, so it needs a
rejection test (class (e) in the test policy), but the Testing Strategy lists only
end-to-end proofs of honest traces. Which tampered input should the new test give
the verifier, and which typed error should it expect?
```
Why good: Names the test class the property needs, asks for the concrete input and
the observable failure, and doesn't force a design.
</Good>

<Good>
Citing codebase context:
```
I found that `DescriptorPolicy::release` in
`crates/binary-jolt-verifier/src/admission/descriptor/policy.rs` admits only rows
inside the soundness certificate, and that `DescriptorPolicy::with_continuations` is
the capped opt-in for uncertified continuations. The spec adds a continuation
profile but does not say which policy admits it. Should release verifiers accept
it, or only verifiers that opt in?
```
Why good: Explored first, cited specific types and files.
</Good>
</Examples>

Task: Analyze the spec. {{ARGUMENTS}}
