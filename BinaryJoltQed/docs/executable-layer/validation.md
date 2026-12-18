# Checking the Rust examples

Run the [commands in the README](../../README.md#check-it-yourself) from the
repository root. A fixture records inputs and expected values for a test.
Use the failing command to locate the disagreement.

| Check | Inspect |
| --- | --- |
| `binary-jolt-lean-gen` tests | Compare the generated Lean tables with the Rust definitions. The [module index](../../MODULES.md) identifies generated files. |
| `fixtures.sh --check` | The [generator](../../scripts/fixtures/README.md) rebuilds examples against the locked sources. Compare the family, values and `provenance.values_sha256`. |
| `test-fixtures` and `test-route-fixtures` | Compare [fetched values](../../FixtureMain.lean) and [routing weights](../../RouteFixtureMain.lean) with the saved Rust examples. |
| `verify-fixtures` | The [acceptance tests](../../VerifierFixtures/Main.lean) check public RV64I proofs, tampered sections and mutations of the encoding. |
| `check-routes` | Compare the lane coefficients from [`ExportRoutes.lean`](../../ExportRoutes.lean) with Rust at the selected layouts. |

## WHIR examples

[Eight files](../../fixtures/whir/) cover arithmetic, the preamble, errors,
rejections, sites, the stream, the tree and wire encodings.
`BinaryJoltQed/scripts/fixtures/generator/src/whir.rs::files` writes
`schema`, `epoch`, `seed` and `cases` inside `fixtures`. Each envelope
records the family, generator and value digest. There is no revision field.
Check the upstream dependency in [Cargo.lock](../../../Cargo.lock).
For these files the wrapper also compares the complete rendered bytes.

The five [compiled WHIR checks](../../Tests/Verifier/Whir/) exercise schedules,
arithmetic, the bridge, trees and wire formats. Compare a failing case with
its recorded Rust result before regenerating any values. A passing case
establishes agreement on that input only.
