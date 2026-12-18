import Batteries.Data.BitVec.Lemmas
import BinaryJoltQed.Spec.Proofs.Segments

/-!
# Decoding records for accesses across word boundaries from blocks of committed bits

Decoding recovers both pointers and the old words of each live record and drops every
unflagged padding slot.
-/

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i Protocol Bytecode
open Protocol.Tables (logKRam)
open Constraints.Run (MRecord)
open Piop.Reduce.Ports (StraddlePair)

variable {shape : Shape}

/-- Reading optional entries in index order discards exactly the unused tail. -/
theorem filterMapRange {α β : Type} (xs : List α) (cap : ℕ) (f : ℕ → Option β)
    (g : α → β) (fits : xs.length ≤ cap)
    (read : ∀ i < cap, f i = xs[i]?.map g) :
    (List.range cap).filterMap f = xs.map g := by
  induction cap generalizing xs f with
  | zero =>
    have empty : xs = [] := List.length_eq_zero_iff.mp (by omega)
    simp [empty]
  | succ n ih =>
    rw [List.range_succ_eq_map, List.filterMap_cons, read 0 (by omega), List.filterMap_map]
    cases xs with
    | nil =>
      exact ih [] _ (by simp) (fun i hi => by simpa using read (i + 1) (by omega))
    | cons x xs =>
      simp only [List.length_cons] at fits
      simp only [List.getElem?_cons_zero, Option.map_some, List.map_cons]
      exact congrArg (List.cons (g x)) (ih xs _ (by omega)
        (fun i hi => by simpa using read (i + 1) (by omega)))

/-- Splitting a digit into dyadic blocks keeps all its indicators at every slot of a span.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments` -/
private theorem indicatorMem {span : List ℕ} {slot bits : ℕ} (hs : slot ∈ span)
    (cell : ℕ → PointerIndicator → RecordCell) {d : PointerIndicator}
    (hd : d ∈ (pointerIndicators (straddleWidths bits)).flatten) :
    ∃ segment ∈ straddleIndicators bits cell, cell slot d ∈ segment span := by
  obtain ⟨digit, member, present⟩ := List.mem_flatten.mp hd
  rw [← flattenSpans digit] at present
  obtain ⟨block, spanBlock, inside⟩ := List.mem_flatten.mp present
  exact ⟨_, List.mem_flatMap.mpr ⟨digit, member, List.mem_map.mpr ⟨block, spanBlock, rfl⟩⟩,
    List.mem_flatMap.mpr ⟨slot, hs, List.mem_map.mpr ⟨d, inside, rfl⟩⟩⟩

/-- A crossing has a flag in its own family. Single-byte accesses cannot cross. -/
private theorem crossingFlag (r : StraddleRecord) :
    (⟨r.kind, r.offset⟩ : StraddlePair) ∈ (headerFamily r.family).port.pairs := by
  have cross := of_decide_eq_true r.straddling
  refine List.mem_flatMap.mpr ⟨r.kind, ?_, List.mem_map.mpr ⟨r.offset,
    List.mem_filter.mpr ⟨List.mem_range.mpr cross.1, r.straddling⟩, rfl⟩⟩
  unfold StraddleRecord.family
  cases hk : r.kind <;> first | decide | (rw [hk] at cross; simp only [AccessKind.width] at cross; omega)

/-- The two old words, optional store source, flags and indicators have allocated cells. -/
private structure SlotReads (read written : RecordCell → Bool) (t a : ℕ)
    (fam : StraddleFamily) (slot : ℕ) : Prop where
  old : ∀ b < 128, read (.old fam slot b) = written (.old fam slot b)
  source : fam = .store → ∀ b < 64, read (.source slot b) = written (.source slot b)
  flag : ∀ p ∈ fam.port.pairs, read (.flag fam slot p) = written (.flag fam slot p)
  cycle : ∀ d ∈ (pointerIndicators (straddleWidths t)).flatten,
    read (.cycle fam slot d) = written (.cycle fam slot d)
  base : ∀ d ∈ (pointerIndicators (straddleWidths a)).flatten,
    read (.base fam slot d) = written (.base fam slot d)


variable (inst : Instance shape) (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
  (straddle : List StraddleRecord) (integer : List MRecord)

/-- Specialize rectangle readback to the rank span that holds one reserved slot. Every
segment of the family places the slot's cells in the rectangle of that span.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem slotReads (fam : StraddleFamily) (slot : ℕ)
    (bound : slot < inst.header.familySlots fam) :
    SlotReads (inst.readRecord (inst.placeRecords table straddle integer))
      (inst.recordBit straddle integer) shape.logT shape.logKRam.toNat fam slot := by
  have hs := List.mem_range.mpr bound
  rw [← flattenSpans (List.range (inst.header.familySlots fam))] at hs
  obtain ⟨span, spanMem, inSpan⟩ := List.mem_flatten.mp hs
  have localRead : ∀ segment ∈ [fun (slots : List ℕ) =>
        slots.flatMap fun slot => (List.range 128).map (RecordCell.old fam slot)] ++
      (if fam = .store then [fun (slots : List ℕ) =>
        slots.flatMap fun slot => (List.range 64).map (RecordCell.source slot)] else []) ++
      fam.port.pairs.map (fun pair (slots : List ℕ) =>
        slots.map fun slot => RecordCell.flag fam slot pair) ++
      straddleIndicators shape.logT (RecordCell.cycle fam) ++
      straddleIndicators shape.logKRam.toNat (RecordCell.base fam),
      ∀ cell ∈ segment span, inst.readRecord (inst.placeRecords table straddle integer) cell =
        inst.recordBit straddle integer cell := by
    intro segment hseg cell hc
    have all : fam ∈ StraddleFamily.all := by cases fam <;> decide
    have placed : segment span ∈ straddleCells shape.logT shape.logKRam.toNat
        (inst.header.familySlots fam) fam := by
      unfold straddleCells
      exact List.mem_flatMap.mpr ⟨segment, hseg, List.mem_map.mpr ⟨span, spanMem, rfl⟩⟩
    exact readPlaced inst (blockSizes inst) table straddle integer cell
      (List.mem_flatten.mpr ⟨segment span, List.mem_append_left _ (List.mem_flatMap.mpr
        ⟨fam, all, placed⟩), hc⟩)
  constructor
  · intro b hb
    exact localRead (fun (slots : List ℕ) =>
        slots.flatMap fun slot => (List.range 128).map (RecordCell.old fam slot))
      (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _
        (List.mem_append_left _ (List.mem_singleton_self _)))))
      _ (List.mem_flatMap.mpr ⟨slot, inSpan, List.mem_map.mpr ⟨b, List.mem_range.mpr hb, rfl⟩⟩)
  · intro store b hb
    exact localRead (fun (slots : List ℕ) =>
        slots.flatMap fun slot => (List.range 64).map (RecordCell.source slot))
      (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _
        (List.mem_append_right _ (by simp [store])))))
      _ (List.mem_flatMap.mpr ⟨slot, inSpan, List.mem_map.mpr ⟨b, List.mem_range.mpr hb, rfl⟩⟩)
  · intro p hp
    exact localRead (fun (slots : List ℕ) => slots.map fun slot => RecordCell.flag fam slot p)
      (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _
        (List.mem_map.mpr ⟨p, hp, rfl⟩))))
      _ (List.mem_map.mpr ⟨slot, inSpan, rfl⟩)
  · intro d hd
    obtain ⟨segment, member, inside⟩ := indicatorMem inSpan (RecordCell.cycle fam) hd
    exact localRead segment (List.mem_append_left _ (List.mem_append_right _ member)) _ inside
  · intro d hd
    obtain ⟨segment, member, inside⟩ := indicatorMem inSpan (RecordCell.base fam) hd
    exact localRead segment (List.mem_append_right _ member) _ inside

/-- Selecting a crossing by kind and offset recovers the original pair. -/
private theorem findCrossing (r : StraddleRecord) (fam : StraddleFamily)
    (family : headerFamily r.family = fam) :
    (fam.port.pairs.find? fun p => decide (r.kind = p.kind ∧ r.offset = p.offset)) =
      some ⟨r.kind, r.offset⟩ := by
  subst fam
  generalize found : List.find? _ _ = result
  cases result with
  | none =>
    have miss := List.find?_eq_none.mp found _ (crossingFlag r)
    simp at miss
  | some p =>
    have hit := List.find?_some found
    obtain ⟨a, b⟩ := of_decide_eq_true hit
    rw [a, b]

/-- Only the store family commits the source word. -/
private theorem sourceWord {read : RecordCell → Bool} {fam : StraddleFamily} {slot : ℕ}
    (reads : SlotReads read (inst.recordBit straddle integer) shape.logT shape.logKRam.toNat fam slot)
    (r : StraddleRecord) (family : headerFamily r.family = fam)
    (entry : (straddle.filter fun x => headerFamily x.family = fam)[slot]? = some r) :
    (if fam = .store then BitVec.ofFnLE fun bit : Fin 64 => read (.source slot bit.val)
      else 0) = if r.kind.isStore then r.source else 0 := by
  unfold StraddleRecord.family at family
  cases h : r.kind.isStore <;> simp only [h, Bool.false_eq_true, ↓reduceIte, headerFamily] at family
  · subst fam; rfl
  · subst fam
    rw [ite_eq_left rfl, ite_eq_left rfl]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_ofFnLE, hi, ↓reduceDIte, reads.source rfl i hi,
      Instance.recordBit, entry, Option.any_some]

/-- A family has room for all records of the corresponding machine family. -/
private theorem familyBound (fits : inst.witnessGeometry.Fits straddle integer)
    (fam : StraddleFamily) :
    (straddle.filter fun r => headerFamily r.family = fam).length ≤ inst.header.familySlots fam := by
  have same (f g : Constraints.Run.StraddleFamily) :
      (headerFamily f = headerFamily g) ↔ f = g := by cases f <;> cases g <;> decide
  suffices ∀ g, (straddle.filter fun r => headerFamily r.family = headerFamily g).length ≤
      inst.header.familySlots (headerFamily g) from by
    cases fam
    · exact this .load
    · exact this .store
  intro g
  simp only [same]
  exact fits.2 g

/-- Both pointers and the old words round-trip. A missing flag removes every padded slot. -/
theorem straddleDecoded (fits : inst.witnessGeometry.Fits straddle integer)
    (rep : Constraints.Run.RecordsRepresentable (2 ^ shape.logT)
      (2 ^ logKRam inst.admitted.widths) straddle integer) :
    (inst.decodeStraddle (inst.placeRecords table straddle integer)).Perm
      (straddle.map StraddleRecord.committed) := by
  have grouped := regroup StraddleFamily.all (by intro fam; cases fam <;> decide)
    (fun r : StraddleRecord => headerFamily r.family) straddle
  apply List.Perm.trans _ (grouped.map StraddleRecord.committed)
  rw [List.map_flatMap]
  apply List.Perm.of_eq
  unfold Instance.decodeStraddle
  apply congrArg (fun f => StraddleFamily.all.flatMap f)
  funext fam
  apply filterMapRange _ _ _ _ (familyBound inst straddle integer fits fam)
  intro slot bound
  let read := inst.readRecord (inst.placeRecords table straddle integer)
  have reads := slotReads inst table straddle integer fam slot bound
  have flags := List.find?_congr (reads.flag)
  rw [flags]
  cases entry : (straddle.filter fun x => headerFamily x.family = fam)[slot]? with
  | none =>
    have absent : (fam.port.pairs.find? fun _ => false) = none :=
      List.find?_eq_none.mpr (by simp)
    simp [Instance.recordBit, entry, absent]
  | some r =>
    have member := List.mem_filter.mp (List.mem_iff_getElem?.mpr ⟨slot, entry⟩)
    have family := of_decide_eq_true member.2
    obtain ⟨cycle, base⟩ := rep.1 r member.1
    rw [(selectedDimensions inst).1, (baseFields inst).2.2.1] at base
    have hc : readPointer (straddleWidths shape.logT) (fun d => read (.cycle fam slot d)) =
        r.cycle := by
      apply readDigits _ _ _ (by rw [straddleSum]; exact cycle)
      intro d hd
      exact (reads.cycle d hd).trans (by simp [Instance.recordBit, entry])
    have hb : readPointer (straddleWidths shape.logKRam.toNat)
        (fun d => read (.base fam slot d)) = r.baseWord := by
      apply readDigits _ _ _ (by rw [straddleSum]; omega)
      intro d hd
      exact (reads.base d hd).trans (by simp [Instance.recordBit, entry])
    have old (i : ℕ) (hi : i < 128) : read (.old fam slot i) =
        if i < 64 then r.oldLow.getLsbD i else r.oldHigh.getLsbD (i - 64) := by
      refine (reads.old i hi).trans ?_
      simp only [Instance.recordBit, entry, Option.any_some]
      exact BitVec.getLsbD_append (x := r.oldHigh) (y := r.oldLow)
    have low : (BitVec.ofFnLE fun i : Fin 64 => read (.old fam slot i.val)) = r.oldLow := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_ofFnLE, hi, ↓reduceDIte, old i (by omega), ↓reduceIte]
    have high : (BitVec.ofFnLE fun i : Fin 64 => read (.old fam slot (64 + i.val))) =
        r.oldHigh := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_ofFnLE, hi, ↓reduceDIte, old (64 + i) (by omega),
        show ¬64 + i < 64 by omega, ↓reduceIte, Nat.add_sub_cancel_left]
    have source := sourceWord inst straddle integer reads r family entry
    simp only [Instance.recordBit, entry, Option.any_some, findCrossing r fam family,
      bind, Option.bind, r.straddling, ↓reduceDIte, pure, Option.map_some,
      ← show read = inst.readRecord (inst.placeRecords table straddle integer) from rfl]
    rw [hc, hb, low, high, source]
    unfold StraddleRecord.committed
    split <;> rfl

end BinaryJoltQed.Spec
