# Appendix B: Planner tables

The offline planners search WHIR schedules and soundness levels once and write the results into
generated files, which the verifier only looks up. [Planners](../implementation/planners.md)
explains the searches, and [Commitment](../02-commitment.md) explains what a schedule fixes.

## What the tables contain

- The schedule manifest: for each parameter set, table role and size, the selected
  Johnson-regime schedule and the decisions that rebuild it.
- The verifier's schedules for the trace, the static program table and RAM snapshots, rendered
  from the manifest.
- For a committed program, whether the trace and static tables open separately or as one slice
  join.
- The precompile families' grinding inputs, rendered from proof replays.
- The release certificate: the descriptor domains that the release admission policy admits.
- The certified continuation profiles.

## Regenerating and checking

Each step reads the output of earlier steps. The search writes the manifest, and the schedule
files are rendered from it. Proof replays then give the families' grinding inputs, which the
certificate uses, and the continuation profiles come last. The family step rejects any phase whose
error stays above \\(2^{-128}\\) after grinding. After a change to the planner's cost model or
search, regenerate the manifest and the schedule files together. The BitZ tables of
[Appendix A](../a-bitz-tables.md) also read the manifest.

The full check re-searches every row, checks every bound exactly, compares every generated file,
and checks the composed security level and the family envelope. These steps build Rust and run
prover tests. CI runs the schedule check daily and on pull requests that touch the planner or the
schedules.

## In the code

The searches live in `binary-jolt-planner`, whose README lists the generated files and the
commands that regenerate and check them. The verifier reads the schedules in its `whir` module and
the certificate through `Admission::admit`.
