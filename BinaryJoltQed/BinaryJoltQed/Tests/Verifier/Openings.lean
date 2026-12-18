import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Protocol.Catalogue.Flow
import BinaryJoltQed.Tests.Protocol.OpeningPoints
import BinaryJoltQed.Tests.Protocol.Samples
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode
import BinaryJoltQed.Verifier.Stages.Reduce.Cycles
import BinaryJoltQed.Verifier.Stages.Router.Cycles

/-!
# The opening inventory

`openingPoint_arity` (`Exec/OpeningPoints.lean`) covers the openings of `baseOpenings`. The
guard compares `baseOpenings` with the IDs from the Rust fixture `Tests/Protocol/OpeningPoints.lean`
at each of the nine layouts in `Tests/Protocol/Samples.lean`. The fixture includes all 256 static
bytecode columns that Rust registers
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::wire_output_openings`).
The guard also checks that the inventory covers the claim flow and both sides of every alias.
`Tests/Protocol/Flow.lean` checks the flow lists against Rust, and `Tests/Protocol/Batches.lean`
checks the alias lists against Rust. At every sample layout, a member produces each of the twelve
aliased sides, so the flow already lists them in `aliasedOutputs`. The rejection checks cover
unrelated router pairs and out-of-range columns in the inventory and the three stage accessors.
-/

namespace BinaryJoltQed.Tests.Verifier.Openings

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Flow BinaryJoltQed.Tests.Protocol.Samples
open BinaryJoltQed.Tests.Protocol.OpeningPoints
open BinaryJoltQed.Exec

/-- The openings that the claim flow of `batches logT widths` names. For `n` factor and alias
mentions, this takes $O(n^2)$ ID comparisons and $O(n)$ space. -/
def flowOpenings (logT : Nat) (widths : Layout.ChunkWidths) : List OpeningId :=
  let bs := batches logT widths
  (edges bs).map (·.opening) ++ externalInputs bs ++ aliasedOutputs bs ++ staticOpenings bs ++
    projectedOpenings bs ++ committedOpenings bs

/-- Both sides of every alias of the members of `batches logT widths`. The traversal takes time
linear in the number of members and aliases. -/
def aliasOpenings (logT : Nat) (widths : Layout.ChunkWidths) : List OpeningId :=
  (batches logT widths).flatMap fun b => b.members.flatMap fun m =>
    m.aliases.flatMap fun (a, c) => [a, c]

/-- Check both inclusions against Rust's point inventory and check coverage of claim flow and
aliases. For `n` opening mentions and IDs across the input and generated lists this takes
$O(n^2)$ ID comparisons. -/
def agrees (logT : Nat) (widths : Layout.ChunkWidths) (rust : List OpeningId) : Bool :=
  let base := baseOpenings logT widths
  let flow := flowOpenings logT widths
  let aliases := aliasOpenings logT widths
  rust.all base.contains && base.all rust.contains &&
    flow.all base.contains && aliases.all base.contains

-- keep: (c) the inventory covers every Rust opening at every sample layout
#guard decide (rustPointSamples.map (fun (t, w, _) => (t, w)) =
  [(trace1, layout1), (trace2, layout2), (trace3, layout3), (trace4, layout4),
    (trace5, layout5), (trace6, layout6), (trace7, layout7), (trace8, layout8), (trace9, layout9)]) &&
  rustPointSamples.all fun (t, w, groups) => agrees t w (groups.flatMap Prod.fst)

-- keep: (c) unrelated router openings and out-of-range columns are outside the inventory
#guard [(trace1, layout1), (trace4, layout4)].all fun (t, w) =>
  let base := baseOpenings t w
  !base.contains ⟨.virtual .pc, .routerCycleShift⟩ &&
    !base.contains ⟨.static (.bytecodeColumn Layout.width), .bytecodeReadAddress⟩ &&
    !base.contains ⟨.committed (.column Layout.width), .bitsReduction⟩

open BinaryJoltQed.Verifier.Stages in
-- keep: (b) stage accessors used to give points to unregistered columns and router pairs
#guard (Memory.Bytecode.pointMap ⟨.static (.bytecodeColumn 256), .bytecodeReadAddress⟩ #v[]).isNone &&
  (Reduce.Cycles.pointAt layout1 [] ⟨.committed (.column Layout.width), .bitsReduction⟩ #[]).isNone &&
  (Router.Cycles.pointMap (Vector.replicate 17 0) ⟨.virtual .pc, .routerCycleShift⟩ #v[]).isNone

end BinaryJoltQed.Tests.Verifier.Openings
