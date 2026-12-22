import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Ports.Proofs.Run.CrossingCensus
import BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerCensus
import BinaryJoltQed.Spec.Proofs.RunHeader.Epoch1
import BinaryJoltQed.Spec.Proofs.SharedPlan

/-!
# Capacity of the epoch-1 Sail replay

The crossing and M tables share the placed header and all committed sheets. The
crossing proof produces the execution. Its representation at the retired pre-states
lets the integer proof count exactly that prefix. The header selects the BitZ plan
from reservations even if some reserved classes have no live records.

The configured instance still uses the older family header. Only the final implication
to `Spec.HaltingSailRun` needs agreement with its M live counts and crossing reservations.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (NativeRows machineWindow publicRows)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Piop.Integer.Records (MOpcode)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Tables (logKRam ofBool)
open BinaryJoltQed.Rv64i (Halted Represents)
open BinaryJoltQed.Spec (AdmissibleRun Instance Shape bitzPlanAdmitted fetchedInstruction haltPc
  ramImage sailInit selectedPlan)
open BinaryJoltQed.Spec.Epoch1 (FitsCapacity PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)
open private rankCount from BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

variable {shape : Shape}

/-- The reservation checked at admission suffices for the selected plan, including
the shared fallback and the empty reservation.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
private theorem framePlan (frame : PlacedHeader) :
    bitzPlanAdmitted frame.header.integerCapacity
      (selectedPlan frame.header.integerCapacity) = true := by
  obtain ⟨valid, admitted⟩ := Bool.and_eq_true_iff.mp frame.records
  have budget := Full.Epoch1.mCapacity_le_of_admitted admitted
  have classes : Full.Epoch1.familyTypes .integerM =
      (List.finRange 13).map Full.Epoch1.RecordType.m :=
    Full.Epoch1.familyTypes_eq .integerM
  rw [Full.Epoch1.familyCapacity_eq_sum valid, classes, List.map_map] at budget
  change ((List.finRange Verifier.mClassCount).map frame.header.integerCapacity).sum ≤ 2 ^ 27 at budget
  rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange] at budget
  exact Spec.planAccepted _ budget

/-- Changing the two indices of the header leaves the public record block unchanged. -/
private theorem records_cast {a b : Bytecode.Configuration} {s t : ℕ}
    (h : Spec.Epoch1.Header a s) (cfg : a = b) (time : s = t) :
    (cast (congrArg₂ Spec.Epoch1.Header cfg time) h).records = h.records := by
  cases cfg
  cases time
  rfl

/-- On a reserved layout the decoder enumerates the live ranks, even if that list is empty.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles` -/
private theorem bridgeLength (frame : PlacedHeader) (sheets : frame.Sheets)
    (reserved : frame.placement.integer.isSome = true)
    {O : OracleBundle} (v : BridgeView O)
    (counts : v.registration.placement.counts =
      fun op => frame.header.integerCount (MOpcode.index op)) :
    (frame.decodeInteger sheets).length = v.live := by
  have len : (frame.decodeInteger sheets).length = frame.integerRanks.length := by
    unfold PlacedHeader.decodeInteger
    cases h : frame.placement.integer with
    | none => simp [h] at reserved
    | some layout => simp
  rw [len, rankCount frame, ← Spec.catalogueSum, v.live_eq, counts]

/-- On sheet zero the bridge and the replay fetch the same bytecode row. -/
private theorem bridgeFetch (inst : Instance shape) (frame : PlacedHeader)
    (sheets : frame.Sheets) (time : frame.logT = shape.logT)
    {O : OracleBundle} (v : BridgeView O) (d : O.Data)
    (native : NativeRows inst v.bytecode)
    (cells : ∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val) :
    let B := fun j : Fin (2 ^ shape.logT) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)
    ∀ (j : Fin (2 ^ v.logT)) (k : Fin (2 ^ shape.logT)), j.val = k.val →
      v.fetchedRow d j = laneRow shape.configuration B inst.admitted.widths (publicRows inst) k := by
  intro B j k cycle
  obtain ⟨dim, widths, cfg, pub, _⟩ := native
  have transfer (t : ℕ) (u : Protocol.Layout.ChunkWidths)
      (p : Protocol.Tables.PublicRows (logKRam u) (Protocol.Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) (i : Fin (2 ^ t))
      (ht : t = shape.logT) (hu : u = inst.admitted.widths) (hp : HEq p (publicRows inst))
      (hi : i.val = k.val)
      (read : ∀ x c, b x c = Original.cell frame sheets x.val c.val) :
      laneRow shape.configuration b u p i =
        laneRow shape.configuration B inst.admitted.widths (publicRows inst) k := by
    subst t u
    obtain rfl := eq_of_heq hp
    have trace : b = B := by
      funext x c
      rw [read]
      change sheets (Fin.ofNat _ (c.val / 256)) (Fin.ofNat _ x.val) (Fin.ofNat 256 c.val) =
        sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) x) c
      congr 1 <;> apply Fin.ext
      · change c.val / 256 % _ = 0
        rw [Nat.div_eq_of_lt c.isLt, Nat.zero_mod]
      · change x.val % (2 ^ frame.logT) = x.val
        rw [time, Nat.mod_eq_of_lt x.isLt]
      · exact Nat.mod_eq_of_lt c.isLt
    rw [trace, Fin.ext hi]
  rw [BridgeView.fetchedRow, cfg]
  exact transfer _ _ _ _ j dim widths (pub.trans (cast_heq _ _).symm) cycle
    (fun x c => cells x (Fin.castLE (Nat.mul_le_mul_left 256
      (Nat.two_pow_pos v.pointer.committedSheetsLog)) c))

/-- The existing configured halting relation reads the family slots of its own
header. Transfer the execution using its M live counts and crossing reservations.
Its own plan check suffices even if it reserves more or fewer unused M slots.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_table` -/
private theorem configuredHalt (inst : Instance shape) (frame : PlacedHeader)
    {n : ℕ} {states : Fin (n + 1) → SailState} (hn : n ≤ 2 ^ shape.logT)
    (run : AdmissibleRun inst n states) (pc : haltPc inst n = inst.finalPc)
    (fits : FitsCapacity frame.header (selectedPlan frame.header.integerCapacity) inst.source states)
    (live : inst.admitted.header.integerCount = frame.header.integerCount)
    (families : ∀ f, inst.admitted.header.familySlots f = frame.header.familyReserved f.kind) :
    Spec.HaltingSailRun inst n := by
  have counts (i) : Spec.integerCount inst.source states i ≤ inst.admitted.header.integerCount i := by
    rw [live]
    exact fits.integer i
  refine ⟨⟨hn, states, run, counts, ?_, ?_⟩, pc⟩
  · intro p hp
    have check := inst.admitted.bitzPlanValid
    rw [show inst.admitted.bitzPlan = some p from hp] at check
    have chosen : selectedPlan inst.admitted.header.integerCapacity = some p :=
      of_decide_eq_true check
    have valid : inst.admitted.header.records.valid = true := by
      have admitted := inst.admitted.recordsValid
      simp only [Spec.recordsAdmitted, Bool.and_eq_true] at admitted
      exact admitted.1.1.1
    exact (Finset.sum_le_sum fun i _ =>
      (counts i).trans (Spec.headerLive _ valid i)).trans (Spec.selectedSlots chosen)
  · intro f
    rw [families]
    exact fits.straddle_le_reserved (Bool.and_eq_true_iff.mp frame.records).1 f

/-- The first halting prefix in the decoded sheets satisfies the epoch-1 census
and the shared slot bound. Every active M step also has a matching live record.
The bridge must read these sheets and satisfy the pointwise checks, including
membership. A missing M reservation instead requires zero advice on every row.

The last implication connects the two header formats by public data alone.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::draw_membership` -/
theorem capacityReplay_of_liveTables (inst : Instance shape) (frame : PlacedHeader)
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
    let row := laneRow shape.configuration B inst.admitted.widths (publicRows inst)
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
    IntegerRecordsHold shape.configuration inst.admitted.widths bits rows
      (publicRows inst) →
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
    (if frame.placement.integer.isSome then
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data),
        NativeRows inst v.bytecode ∧
        v.pointer.committedSheetsLog = frame.placement.logSheets ∧
        (∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val) ∧
        v.registration.placement.counts = (fun op => frame.header.integerCount (MOpcode.index op)) ∧
        BytecodeSelected v d ∧ v.pointer.OneHot v.live d ∧
        ParityCoverage v d ∧ MembershipHolds v d ∧
        ∀ (i : Fin rs.length) (rank : Fin (2 ^ v.logRecords)), rank.val = i.val →
          let r := rs.get i
          ∃ (j : Fin (2 ^ v.logT)) (localIndex : ℕ), j.val = r.cycle ∧ PointsTo v d rank j ∧
            v.registration.placement.recordAt rank = some (r.op, localIndex)
    else ∀ j, (row j).variant ≠ some .ADVICE) →
    let σ := extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
    ∃ (n : ℕ) (hn : n ≤ 2 ^ shape.logT) (states : Fin (n + 1) → SailState),
      AdmissibleRun inst n states ∧ haltPc inst n = inst.finalPc ∧
      haltPc inst n = frame.header.finalPc ∧
      (∀ j : Fin (n + 1), WholeRun.sailRun j.val (sailInit inst) = .ok () (states j)) ∧
      (∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
        (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) ∧
      Halted inst.source (σ ⟨n, Nat.lt_succ_of_le hn⟩) ∧
      (∀ j : Fin (n + 1), j.val < n →
        ¬ Halted inst.source (σ (Fin.castLE (Nat.succ_le_succ hn) j))) ∧
      σ ⟨n, Nat.lt_succ_of_le hn⟩ = σ (Fin.last _) ∧
      FitsCapacity frame.header (selectedPlan frame.header.integerCapacity) inst.source states ∧
      (∀ (j : Fin n) cls,
        (fetchedInstruction inst.source (states j.castSucc)).bind Spec.Instr.mClass = some cls →
        ∃ r ∈ rs, r.cycle = j.val ∧ MOpcode.index r.op = cls ∧
          let base := laneBase rows B inst.admitted.widths (publicRows inst) (Fin.castLE hn j)
          base.rdWriteValue = MOpcode.eval r.op base.rs1Value base.rs2Value) ∧
      (inst.admitted.header.integerCount = frame.header.integerCount →
        (∀ f, inst.admitted.header.familySlots f = frame.header.familyReserved f.kind) →
        Spec.HaltingSailRun inst n) := by
  intro B bits tables rows row rs chunks entry final outputs protect laneRows integerRows
    decoded valid inside key values control coverage checked σ
  rw [widths] at chunks
  have embed : ∀ j c, bits j c = ofBool (B j c) := fun _ _ => rfl
  let header := cast (congrArg₂ Spec.Epoch1.Header cfg time) frame.header
  have records : header.records = frame.header.records := records_cast frame.header cfg time
  have tiles : ∀ f h, (tables f).census.count h =
      header.records.liveCount (Spec.Epoch1.classType f h) := by
    rw [records]
    exact fun _ _ => rfl
  obtain ⟨n, hn, states, run, pc, prefixes, reps, halted, before, same, loads, stores⟩ :=
    crossingCensus_of_liveTables inst bits embed chunks entry final outputs protect laneRows
      integerRows cycles decoded tables header tiles rfl valid inside key values selector control
      coverage
  rw [records] at loads stores
  obtain ⟨matched, integers, slots⟩ :=
    integerCensus_of_liveTables inst frame sheets time (selectedPlan frame.header.integerCapacity)
      (framePlan frame) bits chunks entry laneRows integerRows hn states reps embed (by
        by_cases reserved : frame.placement.integer.isSome = true
        · rw [ite_eq_left reserved] at checked ⊢
          obtain ⟨O, v, d, native, _, cells, counts, selected, hot, parity, member, placed⟩ := checked
          have size := bridgeLength frame sheets reserved v counts
          refine ⟨O, v, d, native.1, bridgeFetch inst frame sheets time v d native cells,
            selected, hot, parity, member, size, ?_⟩
          intro i
          exact placed i (Fin.castLE (size.le.trans v.live_le) i) rfl
        · rw [ite_eq_right reserved] at checked ⊢
          exact checked)
  have fits : FitsCapacity frame.header (selectedPlan frame.header.integerCapacity)
      inst.source states := by
    refine ⟨?_, slots⟩
    intro ty
    cases ty with
    | m i => exact integers i
    | straddleLoad i => exact loads i
    | straddleStore i => exact stores i
    | gfMultiply _ | keccak _ | carrylessMultiply _ | bigint _ => exact Nat.zero_le _
  exact ⟨n, hn, states, run, pc, pc.trans finish.symm, prefixes, reps, halted, before, same,
    fits, matched, configuredHalt inst frame hn run pc fits⟩

end BinaryJoltQed.Constraints.Run.Epoch1
