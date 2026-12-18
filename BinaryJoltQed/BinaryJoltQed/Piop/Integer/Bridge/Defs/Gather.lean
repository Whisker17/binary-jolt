import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Openings
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables

/-!
# The gather members

Each registered source $j$ has a gather claim $v_j = \sum_{b, t} W_j(b, t) \, S_j(b, t)$, the
pushed weight times the native source over word bits and cycles
(`docs/book/src/protocol/bitz.md`). The bridge proves it in two hosted pieces:
1. In the prefix of the second router batch (`router.slots`), the gather polynomial
   $G_j(b) = \sum_t W_j(b, t) \, S_j(b, t)$ is a member over the six word-bit variables, degree
   two in each. The prefix ends at the word-bit point $r_{\mathrm{bit}}$, the first six
   coordinates of the native point, and leaves the residual
   $c_{\mathrm{prefix}} - c_{\mathrm{native}} = \sum_j \alpha_j G_j(r_{\mathrm{bit}})$ pending.
2. In the third router batch (`router.cycles`), the cycle gather is one member over the
   $\log T$ cycle variables, degree two in each, whose input claim is that residual. At the
   native cycle point $r_3$ it outputs the pushed weights $W_j(r_{\mathrm{bit}}, r_3)$ and the
   authenticated column reads, and its terminal is
   $\sum_j \alpha_j W_j(r_{\mathrm{bit}}, r_3) \, S_j(r_{\mathrm{bit}}, r_3)$.

Without a gather, the router batch runs without a prefix and nothing is pending.

## Main definitions

* `prefixGatherSummand`, `prefixGatherMember`, `gatherMembers`: the prefix members.
* `slotsPrefixInput`, `slotsPrefixProtocol`: the prefix of `router.slots` with the gathers.
* `PendingCycleClaim`, `pendingOfPrefix`, `pendingLanguage`: the claim the prefix leaves.
* `BridgeRead`, `readPlan`, `readValue` describe the authenticated column reads.
* `SourceId.nativeClaim` reconstructs each source from native openings and its own reads.
* `CycleNativeInterface` specifies the opening order and common point of the cycle host.
* `cycleGatherSummand`, `cycleGatherMember`, `cycleGatherMembers`: the cycle gather.

## Main results

None here; see `BinaryJoltQed.Piop.Integer.Bridge.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript Piop.Hosted

variable {O : OracleBundle} {shape : NativeShape}

/-- The restriction $t \mapsto \tilde T(r_{\mathrm{bit}}, t)$ of a word-by-cycle table at the
word-bit point $r_{\mathrm{bit}}$: $\sum_b \mathrm{eq}(r_{\mathrm{bit}}, b) \, T(b, t)$. -/
def atBitPoint {logT : ℕ} (bitPoint : Fin wordBits → F128)
    (table : Fin (2 ^ wordBits) → Fin (2 ^ logT) → F128) : Fin (2 ^ logT) → F128 :=
  fun cycle => ∑ bit : Fin (2 ^ wordBits), cubeWeight bitPoint bit * table bit cycle

/-- **The prefix gather polynomial** of source `source` for the gather weights `gatherWeights`:
$G_j(X) = \sum_t \tilde W_j(X, t) \, \tilde S_j(X, t)$ over the word-bit variables $X$, with the
cycle $t$ on the Boolean cube. It sums over the word-bit cube to the gather claim. -/
def prefixGatherSummand (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (source : Fin view.sourceCount) (data : O.Data) : MvPolynomial (Fin wordBits) F128 :=
  ∑ cycle : Fin (2 ^ view.logT),
    tableExtension (fun bit => pushedWeightTable view (gatherWeights source) data bit cycle) *
      tableExtension (fun bit => view.sourceTable source data bit cycle)

/-- Each gather runs over the six word bits and defers its claim without sending outputs.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES` -/
def prefixGatherShape : MemberShape where
  windowLength := wordBits
  degrees := fun _ => 2
  degrees_pos := fun _ => by decide
  outputCount := 0
  defers := true

/-- **The prefix member of a gather**: six word-bit rounds of degree two over
`prefixGatherSummand`. It defers: its weighted value at the prefix point joins the residual,
which `cycleGatherMember` proves, so it sends no output claim.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixGatherMember (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (source : Fin view.sourceCount) : HostedMember O prefixGatherShape where
  summand := fun data => boundedPolynomial 2 (prefixGatherSummand view gatherWeights source data)
  degreeOf_summand_le := fun data round =>
    degreeOf_boundedPolynomial_le 2 (prefixGatherSummand view gatherWeights source data) round
  outputs := fun _ _ => Fin.elim0
  expectedFinalClaim := fun _ => 0

/-- One six-round window for each registered source. -/
def gatherShapes (sourceCount : ℕ) : List MemberShape :=
  List.replicate sourceCount prefixGatherShape

/-- The prefix members, one per registered source in source-code order.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def gatherMembers (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128) :
    HostedMembers O (gatherShapes view.sourceCount) :=
  fun source => by
    have hShape : (gatherShapes view.sourceCount).get source = prefixGatherShape := by
      unfold gatherShapes at source ⊢
      change (List.replicate view.sourceCount prefixGatherShape)[source.val]'source.isLt = _
      simp
    rw [hShape]
    exact prefixGatherMember view gatherWeights (Fin.cast (by simp [gatherShapes]) source)

/-- The input claims of the prefix: the native claims of `router.slots`, then the gather values
in source-code order. -/
def slotsPrefixInput (shape : NativeShape) (sourceCount : ℕ)
    (nativeClaims : Fin shape.claimCount → F128) (gatherValues : Fin sourceCount → F128) :
    Fin (shape.claimCount + (gatherShapes sourceCount).length) → F128 :=
  Fin.append nativeClaims (gatherValues ∘ Fin.cast (by simp [gatherShapes]))

/-- **The prefix of `router.slots` with the gathers**: `Hosted.prefixProtocol` with the gather
members and the exit after the six word-bit rounds. The prover sends the absorbed native exit
$c_{\mathrm{native}}$, and the output carries the residual.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def slotsPrefixProtocol (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128) :=
  prefixProtocol native (gatherMembers view gatherWeights) wordBits

/-- **The pending cycle claim** that the prefix leaves for `router.cycles`: the word-bit point
$r_{\mathrm{bit}}$, the gather coefficients $\alpha_j$, and the residual
$c_{\mathrm{prefix}} - c_{\mathrm{native}}$.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::PendingCycleClaim` -/
structure PendingCycleClaim (sourceCount : ℕ) where
  /-- The word-bit point $r_{\mathrm{bit}}$. -/
  bitPoint : Fin wordBits → F128
  /-- The gather coefficients $\alpha_j$, one per registered source. -/
  alphas : Fin sourceCount → F128
  /-- The residual $c_{\mathrm{prefix}} - c_{\mathrm{native}}$. -/
  residual : F128

/-- **The pending claim of a prefix output**: the word-bit point is the first six coordinates of
the native point, the coefficients are the members' weights, and the residual is the output's.
-- NOTE: Rust also checks that the prefix point equals the native word-bit point `x[0..6)`; in
-- `Hosted.prefixProtocol` the native point extends the prefix point, so the check holds by
-- construction.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def pendingOfPrefix (shape : NativeShape) (sourceCount : ℕ)
    (output : PrefixOutput shape (gatherShapes sourceCount)) :
    PendingCycleClaim sourceCount where
  bitPoint := prefixHead wordBits output.1
  alphas := fun source => memberWeight output.2.1 (Fin.cast (by simp [gatherShapes]) source)
  residual := output.2.2.2.2

/-- **The cycle gather polynomial** over the cycle variables:
$\sum_j \alpha_j \, \tilde W_j(r_{\mathrm{bit}}, X) \, \tilde S_j(r_{\mathrm{bit}}, X)$. It sums
over the cycle cube to $\sum_j \alpha_j G_j(r_{\mathrm{bit}})$.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather` -/
def cycleGatherSummand (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (data : O.Data) :
    MvPolynomial (Fin view.logT) F128 :=
  ∑ source : Fin view.sourceCount, MvPolynomial.C (pending.alphas source) *
    tableExtension (atBitPoint pending.bitPoint
      (pushedWeightTable view (gatherWeights source) data)) *
    tableExtension (atBitPoint pending.bitPoint (view.sourceTable source data))

/-- **The true pending claims**: the residual is the sum of the cycle gather polynomial over the
cycle cube, the claim that `router.cycles` must prove. -/
def pendingLanguage (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128) :
    Set (PendingCycleClaim view.sourceCount × O.Data) :=
  {pending | pending.1.residual = cubeSum (cycleGatherSummand view gatherWeights pending.1 pending.2)}

/-- **An authenticated read** of committed `Bits` columns at the native cycle point $r_3$.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::Read` -/
inductive BridgeRead where
  /-- The increment word at the word-bit point:
  $\sum_{y < 64} \mathrm{eq}(r_{\mathrm{bit}}, y) \, \mathrm{Bits}[y](r_3)$, over the columns
  `INC_COLUMNS`. -/
  | increment
  /-- One committed column, $\mathrm{Bits}[c](r_3)$. -/
  | column (index : Fin 256)
  deriving DecidableEq

/-- The columns for one source, in the order in which its terminal consumes them.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads` -/
def SourceId.reads : SourceId → List BridgeRead
  | .rdOut | .ramPost => [.increment]
  | .jalrLowBit => [.column ⟨Protocol.Layout.jalrLowBitColumn, by decide⟩]
  | .keysDiffer => [.column ⟨Protocol.Layout.keysDifferColumn, by decide⟩]
  | .position chunk | .positionOneHot chunk =>
      (List.finRange 7).map fun entry =>
        .column ⟨Protocol.Layout.posColumn chunk entry, by unfold Protocol.Layout.posColumn; omega⟩
  | .rs1 | .rs2 | .rdPre | .branch | .shouldBranch | .advice | .imm | .ramPre => []

/-- The read plan concatenates the reads of the distinct sources in source-code order.
Repeated reads of the same column have separate positions.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new` -/
def readPlan (view : BridgeView O) : List BridgeRead :=
  (List.finRange view.sourceCount).flatMap fun source => (view.registration.source source).reads

/-- The transmitted read vector has exactly the plan's length and order. -/
def ReadPlanMatches (view : BridgeView O) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) : Prop :=
  List.ofFn reads = readPlan view

/-- The first read of a source follows all the reads of earlier sources.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::of` -/
def readStart (view : BridgeView O) (source : Fin view.sourceCount) : ℕ :=
  ∑ earlier ∈ Finset.Iio source, (view.registration.source earlier).reads.length

/-- The value of a source at the common word-bit and cycle points. The seven stored
indicators of a position digit give its binary expansion or its one-hot expansion,
including the affine term for zero. Affine word sources add the authenticated increment
read to the native opening.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def SourceId.nativeClaim (source : SourceId) (native : GatherSources)
    (read : ℕ → F128) (bitPoint : Fin wordBits → F128) : F128 :=
  match source with
  | .rs1 => native.rs1
  | .rs2 => native.rs2
  | .rdPre => native.rdPre
  | .imm => native.imm
  | .advice => native.advice
  | .ramPre => native.ramRead
  | .branch => native.branch
  | .shouldBranch => native.shouldBranch
  | .rdOut => native.rdPre + read 0
  | .ramPost => native.ramRead + read 0
  | .jalrLowBit | .keysDiffer => read 0
  | .position _ => ∑ entry : Fin 7, read entry.val *
      ∑ bit : Fin 3, if (entry.val + 1).testBit bit.val then cubeWeight bitPoint bit.val else 0
  | .positionOneHot _ => cubeWeight bitPoint 0 + ∑ entry : Fin 7, read entry.val *
      (cubeWeight bitPoint (entry.val + 1) + cubeWeight bitPoint 0)

/-- The native list is the expansion of the configured cells. The sources selected
from those cells are the extensions of the trace tables at the common points.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::expand` -/
def NativeValuesAgree (view : BridgeView O) (data : O.Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin view.logT → F128) (values : List F128) : Prop :=
  let opening := fun source => multilinearAt cyclePoint
    (atBitPoint bitPoint (view.nativeSource source data))
  ∃ cells : CycleValues true view.straddleLoad view.straddleStore,
    values = cells.expanded ∧ cells.sources =
      ⟨opening .rs1, opening .rs2, opening .rdPre, opening .imm, opening .advice,
        opening .ramPre, opening .branch, opening .shouldBranch⟩

/-- The cycle host runs one round per cycle coordinate.
Its native openings use the word-bit point from the prefix, and the member's read plan
matches the sources of that same registration. -/
def CycleNativeInterface (native : NativePart O shape) (view : BridgeView O)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) : Prop :=
  ReadPlanMatches view reads ∧
  ∃ hRounds : shape.rounds = view.logT, ∀ data point,
    NativeValuesAgree view data pending.bitPoint (point ∘ Fin.cast hRounds.symm)
      (List.ofFn (native.values data point))

/-- The true value of an authenticated read at the word-bit point and the cycle point.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def readValue (view : BridgeView O) (data : O.Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin view.logT → F128) : BridgeRead → F128
  | .increment => ∑ column : Fin (2 ^ wordBits),
      cubeWeight bitPoint column * view.bitsColumnAt data column cyclePoint
  | .column index => view.bitsColumnAt data index cyclePoint

/-- The cycle gather reports one pushed weight per source followed by the column reads.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new` -/
def cycleGatherShape (view : BridgeView O) (readCount : ℕ) : MemberShape where
  windowLength := view.logT
  degrees := fun _ => 2
  degrees_pos := fun _ => by decide
  outputCount := view.sourceCount + readCount
  defers := false

/-- **The cycle gather member** runs over the cycle variables at degree two. Its terminal
multiplies each pushed weight by the source reconstructed from the native openings and the
source's own range of column reads at the same point.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new`,
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
def cycleGatherMember (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) : HostedMember O (cycleGatherShape view readCount) where
  summand := fun data => boundedPolynomial 2 (cycleGatherSummand view gatherWeights pending data)
  degreeOf_summand_le := fun data round =>
    degreeOf_boundedPolynomial_le 2 (cycleGatherSummand view gatherWeights pending data) round
  outputs := fun data point => Fin.append
    (fun source => multilinearAt point
      (atBitPoint pending.bitPoint (pushedWeightTable view (gatherWeights source) data)))
    (fun read => readValue view data pending.bitPoint point (reads read))
  expectedFinalClaim := fun host =>
    let readValues := List.ofFn fun read : Fin readCount =>
      host.ownOutputs (Fin.natAdd view.sourceCount read)
    let native := GatherSources.ofExpanded view.straddleLoad view.straddleStore host.nativeValues
    ∑ source : Fin view.sourceCount,
      pending.alphas source * host.ownOutputs (Fin.castAdd readCount source) *
        (view.registration.source source).nativeClaim native
          (fun offset => readValues.getD (readStart view source + offset) 0) pending.bitPoint

/-- A single member with its own window and outputs, as a list indexed by its shape. -/
def singleMember {memberShape : MemberShape} (member : HostedMember O memberShape) :
    HostedMembers O [memberShape] :=
  fun index => by
    have hIndex : index = (0 : Fin 1) := Fin.eq_zero index
    subst index
    exact member

/-- The members that the bridge adds to `router.cycles`: the cycle gather when the prefix left
a pending claim, and none otherwise.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def cycleGatherMembers (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : Option (PendingCycleClaim view.sourceCount)) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) :
    HostedMembers O (pending.toList.map fun _ => cycleGatherShape view readCount) :=
  match pending with
  | some claim => singleMember (cycleGatherMember view gatherWeights claim reads)
  | none => noMembers

end BinaryJoltQed.Piop.Integer.Bridge
