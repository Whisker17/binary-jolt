# From cycle claims to the opening

[`reduce.cycles`](../../../BinaryJoltQed/Verifier/Stages/Reduce/Cycles.lean)
combines four checks on the public RV64I path. All four use the full sequence
of cycle challenges. The prover reports 256 column values at the final cycle
point. Compare `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`.

Read [`run_sound` and `run_chunks`](../../../BinaryJoltQed/Verifier/Stages/Reduce/Sound.lean)
in that order. The first theorem assumes an accepting replay and agreement
of the inputs and evaluation context. It gives the chain of round claims,
the weighted endpoint equations, equalities for repeated openings and the
evaluation points. The second theorem shows that the derived chunk values
are correct **if every column value is correct** for the same table.
Look for the additional argument `hcol`.

## What the opening receives

The transcript includes the column values before the verifier draws the
eight column coordinates. [`Transparent.checkOpening_ok`](../../../BinaryJoltQed/Verifier/Commitment/Transparent.lean)
checks the digest and 128 folded values. For a coordinate `c` each pair
`u, v` contributes `(1 + c)u + cv` in characteristic two. At fixed `c`,
adding `c` to `u` and `1 + c` to `v` leaves this expression unchanged.
Thus equality of the folded values alone cannot give `hcol`.
This calculation concerns a fixed point. The prover must send its claims
before the draw. The [interactive argument](../../reader-path.md) instead
uses exact oracle answers.
