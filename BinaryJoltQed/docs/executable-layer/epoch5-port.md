# Reading the bytecode catalogue for public and committed programs

The [catalogue](../../CATALOGUE.md) lists static columns used in the final
equation of `memory.bytecode`. A column can occur in that equation without
appearing in a proof or entering the transcript. The verifier absorbs every column only for committed programs.

| Step | Public program | Committed program |
| --- | --- | --- |
| Read the address claim | Read one field element | Read one field element |
| Obtain 256 columns | Evaluate the public rows locally | Read the column values from the proof |
| Absorb the native outputs | Address claim alone | Address claim followed by the columns |

Check `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`
for the source of the column values and
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs`
for the choice of outputs. The committed case uses
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::value_refs`.
Other members of this batch can append [additional outputs](mask3-events.md#public-bytecode-and-hosted-records).

In Lean, follow [`verifyPrepared`](../../BinaryJoltQed/Verifier/Stages/Memory/Bytecode.lean)
on the public RV64I route. It computes `columnsAt`, checks the last claim with
those values and calls `absorbValues [m.addressClaim]`. The columns remain
available to `foldsFromColumns`. See the [decoder guide](verifier.md) for the
order of messages and the [trust review](../trust.md#executable-differences-by-module)
for the limits of this comparison.
