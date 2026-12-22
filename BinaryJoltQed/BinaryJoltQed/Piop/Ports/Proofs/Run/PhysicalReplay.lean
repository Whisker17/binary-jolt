import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PointerSpans
import BinaryJoltQed.Piop.Ports.Proofs.Run.BoundReplay

/-!
# First halt and capacity on the selected M placement

The bridge's committed table supplies the sheets for the native trace, both
crossing tables and the M decoder. The reservation fixes the pointer suffix
even when every live count is zero.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (NativeRows machineWindow publicRows)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Piop.Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Tables (logKRam ofBool)
open BinaryJoltQed.Rv64i (Halted Represents)
open BinaryJoltQed.Spec (AdmissibleRun Instance Shape fetchedInstruction haltPc ramImage sailInit
  selectedPlan)
open BinaryJoltQed.Spec.Epoch1 (FitsCapacity)
open BinaryJoltQed.Verifier.Transcript (F128)
open private epoch1Replay from BinaryJoltQed.Piop.Ports.Proofs.Run.FirstHalt
open private IntegerLayout.rankDimensions from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PointerSpans

variable {O : OracleBundle} {v : BridgeView O}

/-- Splitting a committed column at bit eight and reading the resulting sheet
recovers the bridge bit, including on growth sheets.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorRead::lifted` -/
private theorem placedCells (placed : Placement (committedTable v)) (d : O.Data) :
    ∀ j c, v.pointer.cell d j c = Original.cell placed.frame (placed.witness d) j.val c.val := by
  intro j c
  let row := Fin.ofNat (2 ^ placed.frame.logT) j.val
  let col := Fin.cast (congrArg (fun n => 256 * 2 ^ n) placed.sheets) c
  have read : Original.cell placed.frame (placed.witness d) j.val c.val =
      placed.bit d row col := by
    unfold Original.cell Placement.witness
    apply congrArg (placed.bit d row)
    apply Fin.ext
    change c.val / 256 % (2 ^ placed.frame.placement.logSheets) * 256 + c.val % 256 = c.val
    have bound : c.val < 256 * 2 ^ placed.frame.placement.logSheets := col.isLt
    have inside : c.val / 256 < 2 ^ placed.frame.placement.logSheets := by omega
    rw [Nat.mod_eq_of_lt inside]
    exact Nat.div_add_mod' c.val 256
  have cycle : Fin.cast (congrArg (2 ^ ·) placed.trace) row = j := by
    apply Fin.ext
    change j.val % (2 ^ placed.frame.logT) = j.val
    rw [placed.trace, Nat.mod_eq_of_lt j.isLt]
  have column : Fin.cast (congrArg (fun n => 256 * 2 ^ n) placed.sheets.symm) col = c :=
    Fin.ext rfl
  rw [read, Placement.bit, Placement.field, cycle, column]
  change v.pointer.cell d j c = decide ((if v.pointer.cell d j c then (1 : F128) else 0) = 1)
  cases v.pointer.cell d j c <;> simp

variable {shape : Shape} {placed : Placement (committedTable v)}

/-- The first halt of the selected sheets gives a Sail execution within the
epoch-1 capacities. Each M step has a decoded record with the matching cycle,
opcode and register result. The dense and sparse checks use one live vector
on the same datum as the pointer, membership and parity checks.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem physicalReplay_of_liveTables (inst : Instance shape) (layout : IntegerLayout placed)
    (d : O.Data) (native : NativeRows inst v.bytecode)
    (cfg : placed.frame.registration.configuration = shape.configuration)
    (finish : placed.frame.header.finalPc = inst.finalPc)
    (witness : ArithmeticWitness v) (input : PrologueInput witness.sparse)
    (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool) :
    let frame := placed.frame
    let sheets := placed.witness d
    let time := placed.trace.trans native.1
    let B := fun j : Fin (2 ^ shape.logT) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := frame.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    let rs := frame.decodeInteger sheets
    Protocol.ChunksOneHot frame.widths bits →
    Protocol.EntryPc inst.admitted.widths bits (publicRows inst) →
    FinalRowHalts shape.configuration inst.admitted.widths (publicRows inst)
      inst.statement.panic →
    OutputsAgree inst.admitted.widths bits rows (publicRows inst) →
    ProtectionHolds inst.admitted.widths bits rows (publicRows inst)
      inst.base.protectedWords →
    LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec →
    (∀ j : Fin (2 ^ shape.logT), cycles j.val =
      linkCycleOf shape.configuration (laneRow shape.configuration B inst.admitted.widths
        (publicRows inst) j) (laneBase rows B inst.admitted.widths (publicRows inst) j)
        (laneParts B inst.admitted.widths j)) →
    (∀ f, (tables f).Valid) →
    (∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam inst.admitted.widths) →
    (∀ f α b u, TableKeyLinkAt shape.logT (tables f) (fun n => (cycles n).key) α b u) →
    (∀ f, ∃ view v,
      ValueReads (tables f) view cycles
        (scanPairs B inst.admitted.widths (publicRows inst) rows (tables f)) v ∧
      ValueHolds (tables f) view v) →
    (∀ j : Fin (2 ^ shape.logT), selector j.val =
      (laneRow shape.configuration B inst.admitted.widths (publicRows inst) j).crossesWord
        shape.configuration ((laneParts B inst.admitted.widths j).pos.toNat % 8)) →
    CoverageHolds F128 shape.logT selector
      [(tables .load).records, (tables .store).records] →
    IntegerEquationsHold (witness.layout.toIntegerSystem
      (mLayout_residualBounded _ witness.admitted))
      (witness.layout.logicalVector (witness.live d)) →
    witness.sparse.SparseRelationsHold input (witness.sources d) →
    v.pointer.OneHot v.live d →
    ParityCoverage v d →
    MembershipHolds v d →
    let σ := extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
    let steps := epoch1Replay frame inst.source inst.admitted.widths (publicRows inst) sheets
    (steps ≤ 2 ^ frame.logT ∧
      ∃ states, AdmissibleRun inst steps states ∧
        FitsCapacity frame.header (selectedPlan frame.header.integerCapacity) inst.source states ∧
        (∀ j : Fin (steps + 1), WholeRun.sailRun j.val (sailInit inst) = .ok () (states j)) ∧
        ∃ hn : steps ≤ 2 ^ shape.logT,
          (∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
            (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) ∧
          Halted inst.source (σ ⟨steps, Nat.lt_succ_of_le hn⟩) ∧
          (∀ j : Fin (steps + 1), j.val < steps →
            ¬ Halted inst.source (σ (Fin.castLE (Nat.succ_le_succ hn) j))) ∧
          σ ⟨steps, Nat.lt_succ_of_le hn⟩ = σ (Fin.last _) ∧
          ∀ (j : Fin steps) cls,
            (fetchedInstruction inst.source (states j.castSucc)).bind Spec.Instr.mClass = some cls →
            ∃ r ∈ rs, r.cycle = j.val ∧ MOpcode.index r.op = cls ∧
              let base := laneBase rows B inst.admitted.widths (publicRows inst) (Fin.castLE hn j)
              base.rdWriteValue = MOpcode.eval r.op base.rs1Value base.rs2Value) ∧
    haltPc inst steps = frame.header.finalPc := by
  intro frame sheets time B bits tables rows rs chunks entry final outputs protect laneRows
    decoded valid inside key values control coverage equations sparse hot parity member
  refine boundReplay_of_liveTables inst frame sheets time cfg (placed.widths.trans native.2.1)
    finish F cycles selector chunks entry final outputs protect laneRows decoded valid inside
    key values control coverage ?_
  have reserved : frame.placement.integer.isSome = true :=
    Option.isSome_iff_exists.mpr ⟨layout.reservation, layout.selected⟩
  have selected : frame.placement.integer.get reserved = layout.reservation :=
    Option.some.inj ((Option.some_get reserved).trans layout.selected)
  rw [dite_eq_left reserved, selected]
  obtain ⟨_, depth, counts, ranks, widths⟩ := IntegerLayout.rankDimensions layout
  exact ⟨O, v, d, witness, input, native, depth, placedCells placed d, counts, equations,
    sparse, hot, parity, member, ranks, widths, layout.pointer_spans_suffix⟩

end BinaryJoltQed.Constraints.Run.Epoch1
