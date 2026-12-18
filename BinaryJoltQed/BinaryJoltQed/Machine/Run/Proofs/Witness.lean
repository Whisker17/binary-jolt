import BinaryJoltQed.Machine.Run.Proofs.History

/-!
# Configured cycle witnesses and their assembly into two record lists

The checked rows of successful machine cycles form an honest table with integer and
straddle records at the corresponding cycles.
-/

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (BytecodeRow Configuration BaseWords SourceParts stores straddles)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open private lower_of_base_instruction cycleRelation_m_iff from BinaryJoltQed.Cycle.M
open private load_location from BinaryJoltQed.Constraints.Run.Proofs.Registers

variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
  {σ τ : State K} {i : Instr} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}

/-- A successful store locates the address authenticated by the store lane. -/
private theorem store_location (lines : cfg.ZicclsmLines) (op : StoreOp) (src a : Reg)
    (imm : BitVec 12)
    (ob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.store op src a imm)) base parts)
    (dec : Configured.DecodedRelation cfg w.lowestAddress
      (rowOf w.lowestAddress σ.pc (.store op src a imm)) base parts)
    (executed : exec w (.store op src a imm) σ = some τ) :
    w.locate (σ.read a + sext imm) op.width =
      some (⟨parts.ramIndex.toNat, ob.ramIndex⟩, parts.pos.toNat % 8) := by
  have addr := ((Configured.store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp dec).1
  rw [ob.rs2, rowOf_store_rs2, add_sub_lowestAddress] at addr
  have fit := w.fits
  have idx := ob.ramIndex
  have rel := ramAddress_toNat (rowOf w.lowestAddress σ.pc (.store op src a imm))
    base parts w.lowestAddress (by omega)
  rw [addr, BitVec.toNat_sub] at rel
  cases loc : w.locate (σ.read a + sext imm) op.width with
  | none => simp [exec, loc] at executed
  | some pair =>
    obtain ⟨k, off⟩ := pair
    obtain ⟨eq, lt, _⟩ := (locate_spec w _ _ k off
      (by cases op <;> simp [StoreOp.width])).mp loc
    have := (σ.read a + sext imm).isLt
    have := w.lowestAddress.isLt
    congr 2
    · apply Fin.ext; dsimp; omega
    · omega

/-- At an actual crossing the record family follows the store bit, and the native store is idle. -/
theorem crossing_spec (lines : cfg.ZicclsmLines)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (executed : exec w i σ = some τ) :
    crossingFamily w σ i =
      (if bc.crossesWord cfg (parts.pos.toNat % 8) then
        some (if stores bc then .store else .load) else none) ∧
    (bc.crossesWord cfg (parts.pos.toNat % 8) = true → stores bc = true → parts.inc = 0) := by
  cases ha : i.isAccess with
  | false =>
    have width := Configured.access_width_eq_none_of_lower_of_no_access lower ha
    have no : crossingFamily w σ i = none := by cases i <;> first | rfl | contradiction
    simp [no, BytecodeRow.crosses_word_eq, width]
  | true =>
    have hm : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ hm).1] at lower
    cases lower
    have dec := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
    cases i with
    | load op rd a imm =>
      have loc := load_location lines op rd a imm ob dec executed
      simp [crossingFamily, loc, BytecodeRow.crosses_word_eq, load_access_width, lines.1,
        straddles, Nat.mod_lt _ (by decide : 0 < 8)]
    | store op src a imm =>
      have loc := store_location lines op src a imm ob dec executed
      have update := ((Configured.store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp dec).2.2.1
      simp [crossingFamily, loc, BytecodeRow.crosses_word_eq, store_access_width, lines.1,
        straddles, Nat.mod_lt _ (by decide : 0 < 8)]
      intro cross
      rw [ite_eq_right (by omega)] at update
      simpa using congrArg (fun x => base.ramReadValue ^^^ x) update
    | _ => contradiction

/-- A kind selected by a row has exactly the load/store polarity of that row. -/
private theorem record_family (lines : cfg.ZicclsmLines) {r : StraddleRecord}
    (agree : r.Agrees cfg σ bc base parts) :
    r.family = if stores bc then .store else .load := by
  have kind := agree.kind
  have same : r.kind.isStore = stores bc := by
    unfold BytecodeRow.accessKind at kind
    unfold stores
    cases hv : bc.variant with
    | none => simp [hv] at kind
    | some v =>
      simp only [hv, Option.bind_some, Bytecode.Variant.lineFor_eq_withFlags cfg,
        lines.1, lines.2] at kind
      generalize r.kind = a at kind ⊢
      cases v <;> cases kind <;> rfl
  simp only [StraddleRecord.family, same]

/-- Install the encoder's fields on M rows without changing the operands or their result. -/
private theorem encode_fields (encode : IntegerEncoder)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    {records : List StraddleRecord} {j : ℕ}
    (checked : StraddleObligations cfg σ bc base parts records j) :
    ∃ p, Obligations prog w σ bc base p ∧
      Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base p) ∧
      StraddleObligations cfg σ bc base p records j ∧
      ∀ op, activeMOp i = some op → (encode op base.rs1Value base.rs2Value).writeTo p = p := by
  cases hm : activeMOp i with
  | none => exact ⟨parts, ob, lane, checked, by simp⟩
  | some op =>
    let fields := encode op base.rs1Value base.rs2Value
    let p := fields.writeTo parts
    have pos : p.pos.toNat < 64 := by
      simp only [p, IntegerFields.writeTo, BitVec.toNat_ofNat]
      omega
    have no : i.isAccess = false := by cases i <;> first | rfl | contradiction
    have width := Configured.access_width_eq_none_of_lower_of_no_access lower no
    have nil := Configured.records_eq_nil_of_no_access width checked
    refine ⟨p, ⟨ob.rs1, ob.rs2, ob.rdPre, ob.rdWrite, ob.ramIndex, ob.ramRead, ob.succ, pos⟩,
      ?_, ⟨by simp [nil, BytecodeRow.crosses_word_eq, width], by simp [nil]⟩, ?_⟩
    · unfold Configured.lower at lower
      split at lower
      · contradiction
      cases i <;> try contradiction
      all_goals
        cases lower
        exact (cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ pos).mpr
          ((cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ ob.pos).mp lane)
    · rintro _ h
      cases h
      rfl

/-- Concatenating disjoint indexed lists recovers each bucket by filtering its index. -/
private theorem collect {α : Type} {T : ℕ} (key : α → ℕ) (bucket : Fin T → List α)
    (tag : ∀ j, ∀ r ∈ bucket j, key r = j.val) :
    ∃ l : List α, (∀ r ∈ l, key r < T) ∧
      ∀ j : Fin T, l.filter (fun r => key r == j.val) = bucket j := by
  refine ⟨(List.finRange T).flatMap bucket, ?_, fun j => ?_⟩
  · intro r hr
    obtain ⟨i, _, mem⟩ := List.mem_flatMap.mp hr
    rw [tag i r mem]
    exact i.isLt
  have select (xs : List (Fin T)) (nodup : xs.Nodup) :
      (xs.flatMap bucket).filter (fun r => key r == j.val) =
        if j ∈ xs then bucket j else [] := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      obtain ⟨absent, tail⟩ := List.nodup_cons.mp nodup
      rw [List.flatMap_cons, List.filter_append, ih tail]
      by_cases eq : i = j
      · subst i
        have all : (bucket j).filter (fun r => key r == j.val) = bucket j :=
          List.filter_eq_self.mpr fun r hr => by simp [tag j r hr]
        simp [all, absent]
      · have none : (bucket i).filter (fun r => key r == j.val) = [] :=
          List.filter_eq_nil_iff.mpr fun r hr => by simp [tag i r hr, eq,
            ← Fin.ext_iff]
        simp [none, Ne.symm eq]
  simpa using select (List.finRange T) (List.nodup_finRange T)

variable {widths : ChunkWidths} {pub : PublicRows (logKRam widths) (logKBytecode widths)}
  {logT : ℕ} {panic : Bool} {final : State (2 ^ logKRam widths)}

/-- Choose one checked row and at most one record per family for a successful machine cycle. -/
private theorem witness_row (lines : cfg.ZicclsmLines) (encode : IntegerEncoder)
    {window : Window (2 ^ logKRam widths)}
    (prem : HonestPremises (logT := logT) cfg widths pub prog window panic final)
    (j : Fin (2 ^ logT)) :
    ∃ (row : Fin 256 → Bool) (rs : List StraddleRecord) (ms : List MRecord),
      (∀ r ∈ rs, r.cycle = j.val) ∧ (∀ r ∈ ms, r.cycle = j.val) ∧
      ∀ σ, run prog window j.val (Run.initialState pub) = some σ →
        CycleEncoding cfg encode widths pub prog window σ j.val row rs ms := by
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt.le
  obtain ⟨τ, after⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt
  have hs := Run.run_step _ _ _ _ _ before after
  obtain ⟨_, i, hf, he, _⟩ := (step_eq_some_iff ..).mp hs
  obtain ⟨bc, base, parts, records, lower, ob, lane, int, checked, _⟩ :=
    Configured.cycle_complete_zicclsm cfg lines prog window (Nat.two_pow_pos _) σ τ i hf
      (prem.admits _ _ hf) hs j.val
  obtain ⟨p, ob', rel, check, fields⟩ := encode_fields encode lower ob lane checked
  obtain ⟨cross, _⟩ := crossing_spec lines lower ob' rel he
  have straddle : ∃ rs : List StraddleRecord, (∀ r ∈ rs, r.cycle = j.val) ∧
      match crossingFamily window σ i with
      | some fam => ∃ r, recordsAt rs j.val = [r] ∧ r.family = fam ∧ r.Agrees cfg σ bc base p
      | none => recordsAt rs j.val = [] := by
    rw [cross]
    by_cases crossing : bc.crossesWord cfg (p.pos.toNat % 8) = true
    · rw [ite_eq_left crossing]
      have parity := check.parity
      rw [crossing] at parity
      cases e : recordsAt records j.val with
      | nil => simp [e] at parity
      | cons r tail =>
        have mem : r ∈ recordsAt records j.val := by simp [e]
        have agree := check.agrees r mem
        have tag : r.cycle = j.val := by simpa using (List.mem_filter.mp mem).2
        exact ⟨[r], by simp [tag], r, by simp [recordsAt, tag], record_family lines agree, agree⟩
    · rw [ite_eq_right crossing]
      exact ⟨[], by simp, rfl⟩
  obtain ⟨rs, tags, record⟩ := straddle
  let ms := (activeMOp i).toList.map fun op =>
    MRecord.mk j.val op base.rs1Value base.rs2Value base.rdWriteValue
      (encode op base.rs1Value base.rs2Value)
  refine ⟨Run.committedRow widths ((σ.pc - pub.pcBase).toNat / 4) p, rs, ms, tags,
    by unfold ms; cases activeMOp i <;> simp, fun u reach => ?_⟩
  cases Option.some.inj (before.symm.trans reach)
  refine ⟨i, bc, base, p, hf, lower, ob', rel, int, rfl, ?_, record⟩
  cases hm : activeMOp i with
  | none => simp [ms, hm, mRecordsAt]
  | some op => exact ⟨fields op hm, by simp [ms, hm, mRecordsAt]⟩

/-- The local witnesses assemble into an honest table with no records outside the trace. -/
theorem witness_exists (lines : cfg.ZicclsmLines) (encode : IntegerEncoder)
    {window : Window (2 ^ logKRam widths)}
    (prem : HonestPremises (logT := logT) cfg widths pub prog window panic final) :
    ∃ table rs ms, HonestEncoding cfg encode widths pub prog window (Run.initialState pub)
      (2 ^ logT) table rs ms := by
  choose table rs ms sr mr cycles using witness_row lines encode prem
  obtain ⟨records, bound, sel⟩ := collect StraddleRecord.cycle rs sr
  obtain ⟨integer, mbound, msel⟩ := collect MRecord.cycle ms mr
  refine ⟨table, records, integer, ?_, bound, mbound⟩
  intro j σ before
  have r : recordsAt records j.val = recordsAt (rs j) j.val :=
    (sel j).trans (List.filter_eq_self.mpr fun x hx => by simp [sr j x hx]).symm
  have m : mRecordsAt integer j.val = mRecordsAt (ms j) j.val :=
    (msel j).trans (List.filter_eq_self.mpr fun x hx => by simp [mr j x hx]).symm
  unfold CycleEncoding
  simp only [r, m]
  exact cycles j σ before

end BinaryJoltQed.Machine.Run
