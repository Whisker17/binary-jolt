# From polynomial checks to a machine run

Start at [`identitiesRelation`](../../BinaryJoltQed/Piop/Composition/Defs/Witness.lean).
For arbitrary committed sheets, check the lane equations, selection of exactly one
value per index digit, M arithmetic, crossing records, entry PC, outputs, memory
protection and the final halt. [`replay_of_identities`](../../BinaryJoltQed/Piop/Composition/Proofs/Machine.lean)
turns these facts into the required Sail run. The [interactive argument](../reader-path.md)
explains the probability of missing a false identity.

## Deferred residuals

A residual is the difference between the two sides of an equation. A later batch
may test it at a point from an earlier challenge. An equality at that one point
does not imply a polynomial identity. Check which variables the verifier fixes
and which remain free.

| Check | Follow the variable through the proof |
| --- | --- |
| Entry and public output | [`DeferredResidualsVanish`](../../BinaryJoltQed/Piop/Router/Slots/Defs/Residuals.lean) includes the bit positions. The first six slot coordinates select a bit point. The [bytecode check](../../BinaryJoltQed/Piop/Memory/Bytecode/Defs/Language.lean) uses that same point for the entry PC. |
| Protected writes | [`protectedWriteResidual`](../../BinaryJoltQed/Piop/Router/Cycles/Defs/Residuals.lean) restricts the native write equation to the bit point, then the cycle router fixes the cycle point. The [configured proof](../../BinaryJoltQed/Piop/Composition/Configured/Proofs/Base/Residuals.lean) keeps native and port increments together for each address. See `AtPoint`, `initial_iff` and `protection_polynomial`. |
| `reduceCycles.chunksOneHot` | The [mirror identity](../../BinaryJoltQed/Protocol/Tables/OneHotMirror.lean) tests that each digit selects exactly one entry. The slot router fixes the position digits. RAM and bytecode digits stay free until their address draws. [`chunksOneHot_of_mirrorResiduals`](../../BinaryJoltQed/Piop/Reduce/Cycles/Proofs/Mirror.lean) also handles one-bit digits, where Booleanity suffices. |

## Register zero stays zero

A store can read a register through the destination field. Its memory increment
must never change that register. The register update contains the factor
`1 + Store`, which vanishes on a store in characteristic two. For a non-store
targeting `x0`, the lane relation forces the written word to zero. Starting from
zero, [`registerZero_stays_zero`](../../BinaryJoltQed/Piop/Router/Cycles/Proofs/Entries.lean)
proves the invariant by induction. Compare the [statement](../../BinaryJoltQed/Piop/Router/Cycles/Statements.lean)
with the update in the proof.
