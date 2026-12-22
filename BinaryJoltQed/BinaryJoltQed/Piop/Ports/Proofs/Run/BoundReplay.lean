import BinaryJoltQed.Piop.Ports.Proofs.Run.BridgeReplay
import BinaryJoltQed.Piop.Ports.Proofs.Run.FirstHalt
import BinaryJoltQed.Piop.Ports.Proofs.Run.RankBinding

/-!
# First halt and capacity from the placed M pointer

The pointer suffix spans all reserved ranks. The live tiles determine which of
those ranks have an opcode. The bridge checks and the first-halt search read the
same committed sheets, including the live rows of both crossing tables.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (NativeRows machineWindow nativeConfiguration nativeContext
  native_rows publicRows)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Piop.Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Tables (logKRam ofBool)
open BinaryJoltQed.Rv64i (Halted Represents)
open BinaryJoltQed.Spec (AdmissibleRun Instance Shape fetchedInstruction haltPc pointerIndicators
  ramImage sailInit selectedPlan)
open BinaryJoltQed.Spec.Epoch1 (FitsCapacity PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)
open private epoch1Replay firstHaltOrBound_eq search_eq from
  BinaryJoltQed.Piop.Ports.Proofs.Run.FirstHalt

variable {shape : Shape}

/-- The first halt of the sheets bounds one Sail execution with the frame's
final PC, class census and shared slot bound. Every active M step has a matching
decoded record. A reserved but idle table still requires the full bridge. Without
a reservation, only an enabled M extension requires the zero ADVICE identity.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects`,
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::new`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem boundReplay_of_liveTables (inst : Instance shape) (frame : PlacedHeader)
    (sheets : frame.Sheets) (time : frame.logT = shape.logT)
    (cfg : frame.registration.configuration = shape.configuration)
    (widths : frame.widths = inst.admitted.widths) (finish : frame.header.finalPc = inst.finalPc)
    (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool) :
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
    (if reserved : frame.placement.integer.isSome then
      let layout := frame.placement.integer.get reserved
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data)
          (witness : ArithmeticWitness v) (input : PrologueInput witness.sparse),
        NativeRows inst v.bytecode ∧
        v.pointer.committedSheetsLog = frame.placement.logSheets ∧
        (∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val) ∧
        v.registration.placement.counts = (fun op => frame.header.integerCount (MOpcode.index op)) ∧
        IntegerEquationsHold (witness.layout.toIntegerSystem
          (mLayout_residualBounded _ witness.admitted))
          (witness.layout.logicalVector (witness.live d)) ∧
        witness.sparse.SparseRelationsHold input (witness.sources d) ∧
        v.pointer.OneHot v.live d ∧
        ParityCoverage v d ∧ MembershipHolds v d ∧
        v.registration.placement.ranks = layout.ranks ∧
        List.ofFn v.pointer.width = Protocol.Layout.balancedWidths frame.logT layout.pointerChunks ∧
        let ws := Protocol.Layout.balancedWidths frame.logT layout.pointerChunks
        let spans := Piop.Integer.Records.recordSpans layout.ranks (pointerIndicators ws).flatten.length
        let rects := frame.placement.rects.drop (frame.placement.rects.length - spans.length)
        v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
          ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩)
    else
      let trace : Piop.BitTable (nativeContext inst) := fun j =>
        B (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) j)
      shape.configuration.m = true → ∀ j,
        Protocol.Tables.fetch (nativeContext inst).widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable (nativeConfiguration inst)) j = 0) →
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
  intro B bits tables rows rs chunks entry final outputs protect laneRows decoded valid inside
    key values control coverage checked σ steps
  obtain ⟨n, hn, states, run, _, pc, prefixes, reps, halted, before, same, fits, matched, _⟩ :=
    bridgeReplay_of_liveTables inst frame sheets time cfg widths finish F cycles selector
      chunks entry final outputs protect laneRows decoded valid inside key values control coverage (by
        by_cases reserved : frame.placement.integer.isSome = true
        · rw [dite_eq_left reserved] at checked
          rw [ite_eq_left reserved]
          obtain ⟨O, v, d, witness, input, native, depth, cells, counts, equations, sparse,
            hot, parity, member, ranks, digits, aligned⟩ := checked
          have binding := integerRanks_of_placed frame sheets (Option.some_get reserved).symm
            v d (native.1.trans time.symm) depth cells counts ranks digits hot aligned
          exact ⟨O, v, d, witness, input, native, depth, cells, counts, equations, sparse,
            hot, parity, member, binding.2.1⟩
        · rw [dite_eq_right reserved] at checked
          rw [ite_eq_right reserved]
          exact checked)
  have count : steps = n := by
    refine Eq.trans ?_ (firstHaltOrBound_eq inst.source σ hn halted before)
    unfold steps epoch1Replay
    rw [cfg]
    exact search_eq inst F time (sheets ⟨0, Nat.two_pow_pos _⟩) rows
  subst n
  have bound : steps ≤ 2 ^ frame.logT := hn.trans_eq (congrArg (2 ^ ·) time.symm)
  exact ⟨⟨bound, states, run, fits, prefixes, hn, reps, halted, before, same, matched⟩, pc⟩

end BinaryJoltQed.Constraints.Run.Epoch1
