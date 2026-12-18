# Misaligned accesses and memory protection

An access that crosses an eight-byte boundary needs both the prior word and
its neighbor. A record stores both. A memory port lets the record read or update
the words in the cycle of the instruction. Compare the book’s
[Zicclsm](../../../docs/book/src/04-families.md#zicclsm) and
[Port calls](../../../docs/book/src/04-families.md#port-calls) sections with
the [Lean statements](../../BinaryJoltQed/Piop/Straddle/Statements.lean).

This page describes the epoch-5 records that Lean models. In format epoch 1,
which the Rust verifier implements, a crossing record commits no old RAM words.
The verifier reads them through one folded virtual read target in `memory.read`
and draws no comparison weights, so the comparison in item 3 has no counterpart
in epoch 1 (see the [format caveat](../trust.md#the-main-caveats)).

## Crossing records

1. **Coverage.** A record that points to a matching cycle does not by itself
   prove that every crossing has a record. At each cycle the sum of the record
   counts must equal the crossing indicator in characteristic two. A crossing
   therefore requires an odd number of records. The link compares the count
   at the router point `r₃` with the sum of the selected pointer weights.
   Compare [`LinkCountSumEq`](../../BinaryJoltQed/Piop/Reduce/Ports/Statements.lean)
   with `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddlePoint::Link`.

## Memory identities

2. **History.** In [`portRamVal`](../../BinaryJoltQed/Piop/Memory/Read/Defs/PortTables.lean)
   the value before cycle `j` is the initial word plus the native and port
   increments at cycles strictly below `j`. Addition here is bitwise XOR.
   Both halves of a split store become visible in the next cycle.
3. **Comparison.** `comparisonValue` combines the old words of a record using
   random weights for the ports and a random point over lanes and records.
   See the [order of draws](../executable-layer/mask3-events.md#ram). The Rust
   verifier instead folds the virtual reads into one target
   (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamMemoryRead`).
4. **Reads.** The read check uses the same memory history for native and
   port reads. Follow `portRamRead`, `portProtectedRamVal` and `portOutputResidual`
   in the [read tables](../../BinaryJoltQed/Piop/Memory/Read/Defs/PortTables.lean).
   Check the [output equations](../../BinaryJoltQed/Piop/Memory/Read/Defs/PortLanguages.lean)
   at the RAM address and cycle points.
5. **Protection.** The native increment vanishes for a crossing store.
   The port check needs an address variable to separate the two writes.
   Otherwise identical changes at two protected addresses could cancel.
   Inspect `portWriteResidual` and `combinedProtectionResidual`. Rewriting a
   word with its existing value gives zero increment.
6. **Values.** The verifier reconstructs the intermediate and final memory values
   from the initial value and all increments. Even with port writers, the terminal
   equation keeps the native protection term
   `γᵥ · w · eq(r₄, r₅) · Store · Inc`. Here `γᵥ` weights the intermediate value,
   `w` is the protection weight and `eq` is the multilinear equality polynomial
   at the read and value cycle points. Compare
   [`portAwareValueExpected`](../../BinaryJoltQed/Piop/Straddle/Defs/Executable.lean)
   with `crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression`.
