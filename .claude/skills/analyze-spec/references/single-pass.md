# Single-pass mode

Write **one report** with all findings. Print it for the user; post it as one pull-request comment only if the user asks.

```
**Spec Analysis: {spec title}**

| Dimension | Score | Gap |
|-----------|-------|-----|
| Goal | {s} | {gap or "Clear"} |
| Constraints | {s} | {gap or "Clear"} |
| Success Criteria | {s} | {gap or "Clear"} |
| Context | {s} | {gap or "Clear"} |
| **Ambiguity** | | **{score}%** |

{If ambiguity ≤ 20%:}
**Status: Approved.** The spec is clear enough for one-shot implementation.

**Summary:**
- {what will be built}
- {key invariants}
- {critical evaluation criteria}

**Next step:** Once maintainers approve the spec, run `/implement-spec {spec path}`.

{If ambiguity > 20%:}
**Status: Questions remain.** {n} ambiguities to resolve before implementation.

**Questions:**

**1. [{dimension}]** {question}

**2. [{dimension}]** {question}

...

> After addressing these questions, update the spec and run `/analyze-spec {spec path}` again.
```

Single pass, no follow-up rounds: either approve or list the remaining questions.
