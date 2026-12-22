import BinaryJoltQed.Piop.Composition.Proofs.Selection
import BinaryJoltQed.Piop.Ports.Proofs.Run.CapacityReplay
import BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerRows

/-!
# Capacity replay from the committed M bridge

The arithmetic and census checks use the same bridge and oracle data. The frame
determines sheet zero, the crossing tables and the live M ranks. Agreement with
the configured instance's older header is needed only for the last implication.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (NativeRows machineWindow nativeConfiguration nativeContext
  native_rows publicRows variant_fetch)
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
open BinaryJoltQed.Spec.Epoch1 (FitsCapacity PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)
open private atTrace inactiveRows selectedNative from BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerRows

variable {shape : Shape}

private theorem castTrace {s t : ℕ} (time : s = t) (B : Fin (2 ^ t) → Fin 256 → Bool) :
    HEq (fun j : Fin (2 ^ s) => B (Fin.cast (congrArg (2 ^ ·) time) j)) B := by
  subst s
  rfl

/-- Restrict the flat committed cells to the native columns. The high bits of
each such column select sheet zero. -/
private theorem bridgeTrace {t : ℕ} (frame : PlacedHeader) (sheets : frame.Sheets)
    (time : frame.logT = t) {O : OracleBundle} (v : BridgeView O) (d : O.Data)
    (dim : v.logT = t)
    (cells : ∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val) :
    HEq (v.trace d) (fun j : Fin (2 ^ t) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)) := by
  let B := fun j : Fin (2 ^ t) =>
    sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)
  have eq : v.trace d = fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j) := by
    funext j c
    have read : v.trace d j c = Original.cell frame sheets j.val c.val :=
      cells j (Fin.castLE (Nat.mul_le_mul_left 256
        (Nat.two_pow_pos v.pointer.committedSheetsLog)) c)
    rw [read]
    change sheets (Fin.ofNat _ (c.val / 256)) (Fin.ofNat _ j.val) (Fin.ofNat 256 c.val) =
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm)
        (Fin.cast (congrArg (2 ^ ·) dim) j)) c
    congr 1 <;> apply Fin.ext
    · change c.val / 256 % _ = 0
      rw [Nat.div_eq_of_lt c.isLt, Nat.zero_mod]
    · change j.val % (2 ^ frame.logT) = j.val
      rw [time.trans dim.symm, Nat.mod_eq_of_lt j.isLt]
    · exact Nat.mod_eq_of_lt c.isLt
  exact (heq_of_eq eq).trans (castTrace dim B)

/-- With M disabled, admission excludes all remaining producers of ADVICE.
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv` -/
private theorem disabledAdvice (inst : Instance shape) (off : shape.configuration.m = false)
    (trace : Piop.BitTable (nativeContext inst))
    (hot : Machine.Run.Hot (nativeContext inst).widths trace) :
    ∀ j, Protocol.Tables.fetch (nativeContext inst).widths (Piop.fieldTable trace)
      (Piop.Memory.Bytecode.adviceRowTable (nativeConfiguration inst)) j = 0 := by
  have scope : shape.configuration.InScope = true := inst.admitted.validRegistration.1
  have inactive : shape.configuration.adv = false := by
    simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
    simp [Bytecode.Configuration.adv_eq, off, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2]
  intro j
  have absent : (laneRow shape.configuration trace (nativeContext inst).widths
      (nativeConfiguration inst).pub j).variant ≠ some .ADVICE := by
    intro hit
    simp only [laneRow] at hit
    obtain ⟨_, _, found⟩ := Option.bind_eq_some_iff.mp hit
    have enabled := ((shape.configuration.mem_variants_iff .ADVICE).mp
      (List.mem_of_getElem? found)).2.2 rfl
    exact Bool.false_ne_true (inactive.symm.trans enabled)
  refine (variant_fetch (nativeConfiguration inst) trace (selectedNative trace hot) j
    (fun variant => ofBool (decide (variant = some .ADVICE)))).trans ?_
  rw [(native_rows inst).2.2.1]
  simp [absent, ofBool]

/-- The first halting prefix, its epoch-1 capacity bounds and the matched M results.
A reservation, even with zero live ranks, requires the arithmetic and sparse equations
and one rank correspondence for the same bridge. With M enabled but no reservation,
the remaining router identity is zero ADVICE on the native trace.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer`
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem bridgeReplay_of_liveTables (inst : Instance shape) (frame : PlacedHeader)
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
    (if frame.placement.integer.isSome then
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
        ∀ (i : Fin rs.length) (rank : Fin (2 ^ v.logRecords)), rank.val = i.val →
          let r := rs.get i
          ∃ (j : Fin (2 ^ v.logT)) (localIndex : ℕ), j.val = r.cycle ∧ PointsTo v d rank j ∧
            v.registration.placement.recordAt rank = some (r.op, localIndex)
    else
      let trace : Piop.BitTable (nativeContext inst) := fun j =>
        B (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) j)
      shape.configuration.m = true → ∀ j,
        Protocol.Tables.fetch (nativeContext inst).widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable (nativeConfiguration inst)) j = 0) →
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
  intro B bits tables rows rs chunks entry final outputs protect laneRows decoded valid inside
    key values control coverage checked
  have replay := capacityReplay_of_liveTables inst frame sheets time cfg widths finish F cycles
    selector chunks entry final outputs protect laneRows
  have chunks' : Protocol.ChunksOneHot inst.admitted.widths bits := widths ▸ chunks
  have embed : ∀ j c, bits j c = ofBool (B j c) := fun _ _ => rfl
  have hot := hot_of_embed B inst.admitted.widths embed chunks'
  have integer := integerRecordsHold_of_liveTables inst bits embed chunks' cycles decoded
    tables (rows := rows) rfl valid inside key values
  by_cases reserved : frame.placement.integer.isSome = true
  · rw [ite_eq_left reserved] at checked
    obtain ⟨O, v, d, witness, input, native, height, cells, counts, equations, sparse,
      pointers, parity, member, ranks⟩ := checked
    have pub : HEq v.bytecode.pub (publicRows inst) :=
      native.2.2.2.1.trans (cast_heq _ _).symm
    have same : HEq (v.trace d) B := bridgeTrace frame sheets time v d native.1 cells
    have align := atTrace native.1 native.2.1 native.2.2.1 pub same
    have selected : BytecodeSelected v d := selectedNative (v.trace d)
      ((align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot)
    have records := integer (.inr ⟨O, v, d, witness, input, native.1, native.2.1, native.2.2.1,
      pub, same, equations, sparse, pointers, parity, member⟩)
    refine replay records decoded valid inside key values control coverage ?_
    rw [ite_eq_left reserved]
    exact ⟨O, v, d, native, height, cells, counts, selected, pointers, parity, member, ranks⟩
  · rw [ite_eq_right reserved] at checked
    let trace : Piop.BitTable (nativeContext inst) := fun j =>
      B (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) j)
    have native := native_rows inst
    have pub : HEq (nativeConfiguration inst).pub (publicRows inst) :=
      native.2.2.2.1.trans (cast_heq _ _).symm
    have same : HEq trace B := castTrace native.1 B
    have align := atTrace native.1 native.2.1 native.2.2.1 pub same
    have nativeHot := (align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot
    have zero : ∀ j, Protocol.Tables.fetch (nativeContext inst).widths (Piop.fieldTable trace)
        (Piop.Memory.Bytecode.adviceRowTable (nativeConfiguration inst)) j = 0 := by
      cases enabled : shape.configuration.m with
      | false => exact disabledAdvice inst enabled trace nativeHot
      | true => exact checked enabled
    have records := integer (.inl ⟨nativeContext inst, nativeConfiguration inst, trace,
      native.1, native.2.1, native.2.2.1, pub, same, zero⟩)
    refine replay records decoded valid inside key values control coverage ?_
    rw [ite_eq_right reserved]
    exact (align (fun _ config w p b => ∀ j,
      (laneRow config b w p j).variant ≠ some .ADVICE)).mp
        (inactiveRows (nativeConfiguration inst) trace nativeHot zero)

end BinaryJoltQed.Constraints.Run.Epoch1
