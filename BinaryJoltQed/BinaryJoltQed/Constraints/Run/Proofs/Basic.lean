import BinaryJoltQed.Constraints.Run.Statements
import BinaryJoltQed.Cycle.Zicclsm
import BinaryJoltQed.Run.Complete.History

/-!
# Record agreement and parity

Records that agree with the same cycle give identical RAM updates, and the two families
partition the records at that cycle.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts Variant stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open private lower_of_base_instruction from BinaryJoltQed.Cycle.M

/-- The shared pre-state fixes both increments, including the source of a store. -/
theorem delta_eq_of_agrees {K : ℕ} {cfg : Configuration} {σ : State K} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} {a b : StraddleRecord}
    (ha : a.Agrees cfg σ row base parts) (hb : b.Agrees cfg σ row base parts) (k : Fin K) :
    a.delta k = b.delta k := by
  have kind := Option.some.inj (ha.kind.symm.trans hb.kind)
  have addr := ha.baseWord.trans hb.baseWord.symm
  have pair : a.oldPair = b.oldPair := by
    unfold StraddleRecord.oldPair
    rw [ha.oldLow, ha.oldHigh, hb.oldLow, hb.oldHigh]
    congr 2 <;> exact Fin.ext (by simp [addr])
  have inc : a.increment = b.increment := by
    funext lane
    cases hs : b.kind.isStore with
    | false => simp [StraddleRecord.increment, kind, hs]
    | true =>
      have src := (ha.source (kind.symm ▸ hs)).trans (hb.source hs).symm
      simp only [StraddleRecord.increment, kind, pair, src, ha.offset, hb.offset]
  simp only [StraddleRecord.delta, StraddleRecord.applyIncrements, addr, inc]

/-- Repeating one XOR summand leaves just the parity of the number of copies. -/
theorem xor_fold_constant {α : Type} {n : ℕ} (f : α → BitVec n) (x : BitVec n)
    (l : List α) (same : ∀ a ∈ l, f a = x) (acc : BitVec n) :
    (l.map f).foldl (· ^^^ ·) acc = if l.length % 2 = 1 then acc ^^^ x else acc := by
  induction l generalizing acc with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.foldl_cons, same a (by simp), ih (fun b hb => same b (by simp [hb]))]
    simp only [List.length_cons, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    split_ifs <;> first | rfl | omega

/-- Any checked cycle containing a record has odd record multiplicity. -/
theorem odd_of_record {K : ℕ} {cfg : Configuration} (hap : cfg.ap = false)
    {prog : Program} {w : Window K} {σ : State K} {i : Instr} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} {records : List StraddleRecord} {j : ℕ}
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some row)
    (ob : Obligations prog w σ row base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress row base parts))
    (checked : StraddleObligations cfg σ row base parts records j)
    {r : StraddleRecord} (mem : r ∈ recordsAt records j) :
    (recordsAt records j).length % 2 = 1 := by
  have agree := checked.agrees r mem
  have width := BytecodeRow.width_of_access_kind agree.kind
  cases hz : cfg.zicclsm with
  | true =>
    simp [checked.parity, BytecodeRow.crosses_word_eq, width, hz, ← agree.offset, r.straddling]
  | false =>
    have access : i.isAccess = true := by
      cases ha : i.isAccess
      · rw [Configured.access_width_eq_none_of_lower_of_no_access lower ha] at width
        contradiction
      · rfl
    have hi : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ hi).1] at lower
    cases lower
    have dec := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
    rw [Configured.records_eq_nil_of_base_access ⟨hz, hap⟩ _ _ i access dec checked] at mem
    contradiction

/-- The selector read by the lane decodes to the variant stored in the public row. -/
theorem fetched_variant {T : ℕ} {cfg : Configuration} {B : Fin T → Fin 256 → Bool}
    {widths : ChunkWidths} {pub : PublicRows (logKRam widths) (logKBytecode widths)}
    {j : Fin T} {k : Fin (2 ^ logKBytecode widths)} {row : BytecodeRow}
    (hs : StoresRow cfg pub k row)
    (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Protocol.Tables.fetch widths (boolTable B) f j = f k) :
    (laneRow cfg B widths pub j).variant = row.variant := by
  obtain ⟨q, v, hq, hv, sel⟩ := hs.variant
  have one : (fun q' => Protocol.Tables.variant widths (boolTable B) pub q' j) =
      fun q' => if q' = q then 1 else 0 := by
    funext q'
    simp only [Protocol.Tables.variant, hf, sel]
    by_cases e : q' = q <;> simp [Protocol.Tables.ofBool, e]
  simp only [laneRow, one, Protocol.selected_indicator, Option.bind_some, hv]
  exact hq

/-- A base instruction never selects the advice line, even when its result is discarded. -/
theorem rowOf_ne_advice_of_base (low pc : Word) (i : Instr) (isM : i.inM = false) :
    (rowOf low pc i).variant ≠ some .ADVICE := by
  have source (imm : Word) (variant : Variant) (first second rd : Reg)
      (noAdvice : variant ≠ .ADVICE) :
      (sourceRow pc imm variant first second rd).variant ≠ some .ADVICE := by
    change some (if rd = 0 then withRdX0 variant else variant) ≠ some Variant.ADVICE
    split
    · cases variant <;> decide
    · exact fun eq => noAdvice (Option.some.inj eq)
  cases i <;> try contradiction
  case' op operation _ _ _ => cases operation
  case' opW operation _ _ _ => cases operation
  all_goals
    simp only [rowOf]
    apply source
    first | decide | (split <;> decide)

/-- Lowering determines the metadata and both geometric PC fields. -/
theorem lowered_fields {cfg : Configuration} {low pc : Word} {i : Instr} {row : BytecodeRow}
    (lower : Configured.lower cfg low pc i = some row) :
    row.exit = false ∧ row.tag = none ∧ row.pc = pc ∧ row.fallThroughPc = pc + 4 ∧
      row.mode = (if row.variant = some .ADVICE then modeOfCode row.imm else none) := by
  cases isM : i.inM with
  | false =>
    obtain ⟨base, mode⟩ := lower_of_base_instruction cfg low pc i isM
    rw [base] at lower
    cases lower
    have ordinary := rowOf_ne_advice_of_base low pc i isM
    rw [mode, ite_eq_right ordinary]
    obtain ⟨imm, variant, first, second, dest, row⟩ := Protocol.rowOf_eq_sourceRow low pc i
    rw [row]
    exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  | true =>
    unfold Configured.lower at lower
    split at lower
    · cases lower
    cases i <;> try contradiction
    all_goals
      cases lower
      refine ⟨rfl, rfl, rfl, rfl, ?_⟩
      rename_i operation rd first second _
      by_cases zero : rd = 0
      · simp only [rowOf, sourceRow, zero, ↓reduceIte]; rfl
      · cases operation <;> simp only [rowOf, sourceRow, zero, ↓reduceIte] <;> rfl

/-- Every listed instruction lowers successfully, so all M instructions are enabled. -/
theorem ProgramRows.admitted {cfg : Configuration} {prog : Program} {low : Word}
    {a b : ℕ} {pub : PublicRows a b} (rows : ProgramRows cfg prog low pub) :
    prog.AdmittedBy cfg := by
  intro pc i fetch isM
  obtain ⟨_, _, _, lower, _⟩ := rows pc i fetch
  cases hm : cfg.m
  · simp [Configured.lower, isM, hm] at lower
  · rfl

/-- The RV64I catalogue contains no advice selector. -/
theorem laneRow_rv64i {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) :
    laneRow .rv64i B widths pub j = Protocol.laneRow B widths pub j := by
  have no : (Protocol.laneRow B widths pub j).variant ≠ some .ADVICE := by
    simp only [Protocol.laneRow]
    intro h
    obtain ⟨q, _, hq⟩ := Option.bind_eq_some_iff.mp h
    exact (by decide : Variant.ADVICE ∉ Configuration.rv64i.variants) (List.mem_of_getElem? hq)
  simp only [Protocol.laneRow] at no
  simp only [laneRow, Protocol.laneRow, no, ↓reduceIte]

/-- The Boolean embedding of a table determines all its entries uniquely. -/
theorem embedded_unique {F : Type} [Field F] {T : ℕ} {bits : Fin T → Fin 256 → F}
    {B C : Fin T → Fin 256 → Bool}
    (hB : ∀ j c, bits j c = Protocol.Tables.ofBool (B j c))
    (hC : ∀ j c, bits j c = Protocol.Tables.ofBool (C j c)) : B = C := by
  funext j c
  have he := (hB j c).symm.trans (hC j c)
  cases hb : B j c <;> cases hc : C j c <;> simp_all only [Protocol.Tables.ofBool,
    Bool.false_eq_true, ↓reduceIte, zero_ne_one, one_ne_zero]

/-- The two families partition the records naming a cycle. -/
theorem familyCount_sum {F : Type} [Field F] {T : ℕ} (records : List StraddleRecord) (j : Fin T) :
    familyCount (R := F) records false j + familyCount records true j =
      ((recordsAt records j.val).length : F) := by
  unfold familyCount
  rw [← Nat.cast_add]
  congr 1
  generalize recordsAt records j.val = rs
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    cases h : r.kind.isStore <;>
      simp [h] at ih ⊢ <;> omega

/-- Embedding one bit after a word XOR fold gives the sum of the embedded bits. -/
theorem xor_fold_bit {R : Type} [CommRing R] [CharP R 2] {n : ℕ}
    (l : List (BitVec n)) (acc : BitVec n) (i : ℕ) :
    Protocol.Tables.ofBool ((l.foldl (· ^^^ ·) acc).getLsbD i) =
      (Protocol.Tables.ofBool (acc.getLsbD i) : R) +
        (l.map fun x => Protocol.Tables.ofBool (x.getLsbD i)).sum := by
  induction l generalizing acc with
  | nil => simp
  | cons x l ih =>
    rw [List.foldl_cons, ih, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor,
      List.map_cons, List.sum_cons, add_assoc]

end BinaryJoltQed.Constraints.Run
