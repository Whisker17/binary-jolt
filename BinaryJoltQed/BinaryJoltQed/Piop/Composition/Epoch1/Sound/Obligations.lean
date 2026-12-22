import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ExtractionRate

/-!
# The sheet identities as one obligation per batch group

`ExtractionRate.LocalIdentities` asks for one soundness tree on the whole wire after the sheets.
The tree must reject, except with small probability, whenever the sheets break
`SheetExtraction.identitiesRelation`. This module splits that relation into groups of conjuncts.
Each group gets a separate soundness tree on the same wire, at the same price.

A soundness tree here is `Router.Slots.Checked` on `RunSlots.run`. Its state is a statement about
the sheets. If the state is false, the verifier accepts with probability at most the price.
All groups use the same script, the same uniform challenges and the same price, `localRate`.
The trees therefore combine by a case split on which group fails first.

Each group may assume the facts of the groups before it. The order follows the logical
dependencies, not the order of the batches on the wire.

* The outer batch: every lane residual of the routed witness is zero.
* The reduction and opening batches: the chunk columns are one-hot.
* The bytecode batch: the entry PC and the halting final row.
* The slot and cycle batches: the key links, the crossing values and the coverage identity.
* The memory read and value batches: the outputs, the protected words and the base words.
* The integer clause: with no M reservation, an enabled M needs zero Advice fetches.

The lane rows (`LaneRowsHold`) do not form a separate group. They follow from the first four
groups by `lanesHold_of_residual`, and the memory group may assume them.

## Main definitions

* `LaneResidualZero`, `ChunksHold`, `BytecodeHolds`, `SlotCycleHolds`, `LanesHold`,
  `MemoryHolds`, `IntegerClauseHolds`: the groups of conjuncts, as statements about the sheets.
* `LocalChecked`: a soundness tree on the whole wire after the sheets, at `localRate`.
* `ExchangeChecked`: a soundness tree on the exchange after each passing outer transcript.
* `OuterBlock`, `ReductionBlock`, `BytecodeBlock`, `SlotCycleBlock`, `MemoryBlock`,
  `IntegerBlock`: the obligation of each batch group.

`Proofs/Obligations.lean` states `lanesHold_of_residual` and proves `localIdentities_of_blocks`,
which assembles `ExtractionRate.LocalIdentities` from the six blocks. It also proves
`outerBlock_of_continuation`, which obtains the outer block from `OuterLaneRecovery.checked_run`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Obligations

open Interactive Interaction PFunctor.FreeM Verifier Verifier.Transcript
open Constraints.Run.Epoch1 (scanPairs OutputsAgree ProtectionHolds LaneRowsHold)
open Integer (IntegerEquationsHold)
open Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds ParityCoverage)
open Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open Straddle (TableKeyLinkAt ValueReads ValueHolds CoverageHolds)
open Protocol.Layout (balancedWidths)
open Protocol.Tables (logKRam ofBool)
open Rv64i (Window)
open Spec (pointerIndicators ramWindow)
open Spec.Epoch1 (Instance Shape)
open Commitment (Bundle)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open Router.Slots (Checked)
open SheetExtraction (selectedRows rowAt)

variable {s : Shape}

/-! ### The groups of conjuncts -/

/-- **The outer batch's conclusion.** Every lane residual of the routed witness is zero.

The routed witness `IndexedOuter.witness i d` is the one the outer batch evaluates. It routes
the trace sheet and the decoded crossing rows into the 448 lane columns. The residual of lane
row `row` at cycle `cycle` is $A \cdot B + C$ for the three lane factors.

This is what the outer batch's checks establish. It is not yet `LaneRowsHold`.
`lanesHold_of_residual` makes that step.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def LaneResidualZero (i : Instance s) (d : (Bundle s).Data) : Prop :=
  ∀ row cycle,
    Protocol.Tables.laneResidual Protocol.Encoding.theta (IndexedOuter.witness i d) row cycle = 0

/-- **The chunk columns are one-hot.** In the trace sheet, each chunk of every cycle selects
exactly one value.

This is the first conjunct of `SheetExtraction.identitiesRelation`. The trace sheet is sheet 0.
Its bits enter as the field elements 0 and 1.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def ChunksHold (i : Instance s) (sheets : s.Sheets) : Prop :=
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  Protocol.ChunksOneHot i.frame.widths fun j c => (ofBool (B j c) : F128)

/-- **The bytecode conclusions.** The first cycle starts at the entry PC, and the final public
row is a valid halt.

These are the second and third conjuncts of `SheetExtraction.identitiesRelation`. The final-row
clause reads only public rows. If the program has a final row `k`, then `k` is valid.
It selects the halt variant for the panic flag. Its immediate is zero in the low 32 bits.
Its two register reads name the same register.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
def BytecodeHolds (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  Protocol.EntryPc f.widths (fun j c => (ofBool (B j c) : F128)) P ∧
  (∀ k, P.finalRow = some k → P.valid k = true ∧
    Protocol.Configured.SelectsVariant f.registration.configuration f.widths P k
      (Protocol.haltVariant i.statement.panic) ∧
    (P.imm k).setWidth 32 = 0#32 ∧
    Protocol.registerXor (P.rs1Ra k) = Protocol.registerXor (P.rs2Ra k))

/-- **The slot and cycle conclusions.** The crossing records agree with the trace in their keys
and values, and every crossing cycle is covered exactly once.

These are the eighth to tenth conjuncts of `SheetExtraction.identitiesRelation`. In order:

* the key link of each decoded family table, at every coefficient and point;
* for each family, some value witness that reads the trace and satisfies the value identity;
* the coverage identity: at every cycle, the crossing selector plus the record counts is zero.

`cycles` and `selector` are the link cycle and crossing bit of each native row
(`SheetExtraction.rowAt`).
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def SlotCycleHolds (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let tables := f.decodeTable sheets
  let rows := (tables .load).live ++ (tables .store).live
  let cycles := fun n => (rowAt i sheets (Fin.ofNat _ n)).1
  let selector := fun n => (rowAt i sheets (Fin.ofNat _ n)).2
  (∀ family α x u, TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) ∧
  (∀ family, ∃ view v,
    ValueReads (tables family) view cycles (scanPairs B f.widths P rows (tables family)) v ∧
    ValueHolds (tables family) view v) ∧
  CoverageHolds F128 f.logT selector [(tables .load).records, (tables .store).records]

/-- **The lane rows hold.** Every cycle's lane witness, built from the trace sheet and the
decoded crossing rows, satisfies all 64 lane rows.

This is the sixth conjunct of `SheetExtraction.identitiesRelation`. `W` is the RAM window of the
instance, reindexed to the selected widths. Its lowest address anchors the base words.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def LanesHold (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let W := cast (congrArg (fun a => Window (2 ^ a)) i.selectedLayout.2.2.1.symm)
    (ramWindow s.configuration i.base)
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let tables := f.decodeTable sheets
  let rows := (tables .load).live ++ (tables .store).live
  LaneRowsHold f.registration.configuration f.widths (fun j c => (ofBool (B j c) : F128)) rows P
    W.lowestAddress

/-- **The memory conclusions.** The final RAM matches the public outputs. No store changes a
protected word. Every crossing row's base word lies below the RAM bound.

These are the fourth, fifth and seventh conjuncts of `SheetExtraction.identitiesRelation`.
The base bound $b + 1 < 2^{\log K}$ leaves room for the second word of a crossing access.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def MemoryHolds (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let bits := fun j c => (ofBool (B j c) : F128)
  let tables := f.decodeTable sheets
  let rows := (tables .load).live ++ (tables .store).live
  OutputsAgree f.widths bits rows P ∧
  ProtectionHolds f.widths bits rows P i.base.protectedWords ∧
  (∀ family, ∀ g < (tables family).census.live,
    ((tables family).row g).baseWord + 1 < 2 ^ logKRam f.widths)

/-- **The integer clause**, the last conjunct of `SheetExtraction.identitiesRelation`.

With an M reservation, one bridge datum must satisfy the arithmetic, pointer and membership
relations of the reserved table. With no reservation and M enabled, every Advice fetch of the
native trace is zero. The text is that of `SheetExtraction.identitiesRelation`. The
reserved and unreserved proofs can then each state their branch.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def IntegerClauseHolds (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  match f.placement.integer with
  | some m =>
    ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data)
        (witness : ArithmeticWitness v) (input : PrologueInput witness.sparse),
      v.logT = f.logT ∧ v.admitted.widths = f.widths ∧
      v.bytecode.configuration = f.registration.configuration ∧ HEq v.bytecode.pub P ∧
      v.pointer.committedSheetsLog = f.placement.logSheets ∧
      (∀ j c, v.pointer.cell d j c = Original.cell f sheets j.val c.val) ∧
      v.registration.placement.counts = (fun op => f.header.integerCount (MOpcode.index op)) ∧
      (∀ op, witness.layout.capacities op = f.placement.integerCapacity (MOpcode.index op)) ∧
      IntegerEquationsHold (witness.layout.toIntegerSystem
        (mLayout_residualBounded _ witness.admitted))
        (witness.layout.logicalVector (witness.live d)) ∧
      witness.sparse.SparseRelationsHold input (witness.sources d) ∧
      v.registration.placement.ranks = m.ranks ∧
      List.ofFn v.pointer.width = balancedWidths f.logT m.pointerChunks ∧
      v.pointer.OneHot v.live d ∧ ParityCoverage v d ∧ MembershipHolds v d ∧
      let ws := balancedWidths f.logT m.pointerChunks
      let spans := Piop.Integer.Records.recordSpans m.ranks (pointerIndicators ws).flatten.length
      let rects := f.placement.rects.drop (f.placement.rects.length - spans.length)
      v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
        ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩)
  | none =>
    f.registration.configuration.m = true →
    ∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
        (dim : a.logT = f.logT),
      a.widths = f.widths ∧ native.configuration = f.registration.configuration ∧
      HEq native.pub P ∧
      let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
      ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
        (Piop.Memory.Bytecode.adviceRowTable native) j = 0

/-! ### Soundness trees on the wire after the sheets -/

variable (off : s.placement.integer = none) (aux : Auxiliary)

/-- **A soundness tree on the whole wire after the sheets.** If `state` is false, the verifier
of `RunSlots.run` rarely accepts. Each challenge adds at most its price.

The script, the uniform challenges and the price `localRate i aux` are those of
`ExtractionRate.LocalIdentities`. The route is read from the decoded tables of the sheets
(`RunSlots.routeAt`). The output test is `True`. Only the checks decide acceptance.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def LocalChecked (i : Instance s) (d : (Bundle s).Data) (state : Prop) : Prop :=
  @Checked (Bundle s) .empty Unit (RunSlots.localWire i) (RunSlots.uniform i)
    (RunSlots.run off i (RunSlots.routeAt i d.2)) d state (fun _ _ => True)
    (CompressedBudget.localRate i aux)

/-- **A soundness tree on the exchange after each passing outer transcript.** Take any outer
transcript whose checks pass. The slot exchange and the later batches then reject a false `state`.

The exchange starts from the slot statement that the outer batch returns. Its price is
`CompressedBudget.exchangeRate`, the part of `localRate` after the outer batch. A proof of a
block may start here and lift the tree with `localChecked_of_exchange`. Only passing outer
transcripts need a tree, because a failed outer check already rejects.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
def ExchangeChecked (i : Instance s) (d : (Bundle s).Data) (state : Prop) : Prop :=
  letI : Choreo.HasUniformChallenges (RunSlots.exchangeWire i) :=
    @GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
      ⟨(ResumeCycles.localTail i).uniform⟩
  ∀ tr : OracleTranscript (IndexedOuter.spec s),
    let out := (IndexedOuter.run off i).eval d tr
    (∀ chk ∈ out.1, chk.holds = true) →
      Checked (RunSlots.exchange off i (RunSlots.routeAt i d.2) (OuterBind.forward i out.2.1))
        d.2 state (fun _ _ => True) (CompressedBudget.exchangeRate i aux)

/-! ### The six blocks -/

/-- **The outer block.** Sheets with a nonzero lane residual are rejected.

`outerBlock_of_continuation` proves this block from `OuterLaneRecovery.checked_run`. That proof
needs a tree for the exchange whose state is the slot input language.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def OuterBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LocalChecked off aux i d (LaneResidualZero i d)

/-- **The reduction and opening block.** Sheets whose chunk columns are not one-hot are
rejected.

The zero residuals are a premise because the outer block comes first.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def ReductionBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → LocalChecked off aux i d (ChunksHold i d.2)

/-- **The bytecode block.** Sheets with a wrong entry PC or a final row that does not halt are
rejected.

The premises are the conclusions of the outer and reduction blocks.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
def BytecodeBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → LocalChecked off aux i d (BytecodeHolds i d.2)

/-- **The slot and cycle block.** Sheets whose crossing records break the key link, the value
identity or the coverage identity are rejected.

The premises are the conclusions of the outer, reduction and bytecode blocks.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def SlotCycleBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → BytecodeHolds i d.2 →
    LocalChecked off aux i d (SlotCycleHolds i d.2)

/-- **The memory block.** Sheets with wrong outputs, a changed protected word or a base word out
of range are rejected.

The premises are the conclusions of the earlier blocks, and the lane rows. The memory read
proofs of the composition take `LaneRowsHold` and the one-hot chunks as hypotheses.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def MemoryBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → BytecodeHolds i d.2 → SlotCycleHolds i d.2 →
    LanesHold i d.2 → LocalChecked off aux i d (MemoryHolds i d.2)

/-- **The integer block.** Sheets that break the integer clause are rejected.

Here no M table is reserved. The clause then asks for zero Advice fetches when M is enabled.
The premises are the conclusions of every other block.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def IntegerBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → BytecodeHolds i d.2 → SlotCycleHolds i d.2 →
    LanesHold i d.2 → MemoryHolds i d.2 → LocalChecked off aux i d (IntegerClauseHolds i d.2)

end BinaryJoltQed.Piop.Composition.Epoch1.Obligations
