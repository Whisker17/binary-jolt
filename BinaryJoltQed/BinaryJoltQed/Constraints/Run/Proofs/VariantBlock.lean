import BinaryJoltQed.Constraints.Run.Proofs.Router

/-!
# Bounds on variant entries

The sort key distinguishes the variant entries, including the sources for both family
counts.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

/-- Two lists with the same source bound and selector form a block. -/
theorem Block.append {n h : ℕ} {a b : List Entry} (ha : Block n h a) (hb : Block n h b) :
    Block n h (a ++ b) := by
  intro e he
  exact (List.mem_append.mp he).elim (ha e) (hb e)

/-- Building a block one sublist at a time preserves its bounds. -/
theorem block_flatMap {α : Type} {n h : ℕ} {l : List α} {f : α → List Entry}
    (hf : ∀ x ∈ l, Block n h (f x)) : Block n h (l.flatMap f) := by
  intro e he
  obtain ⟨x, hx, he⟩ := List.mem_flatMap.mp he
  exact hf x hx e he

/-- An ordinary wire cannot address the extra family-count sources. -/
theorem wire_block (ctx : Context) (col h : ℕ) (v : Variant) {w : Wire} (hb : w.bit < 64) :
    Block 832 h (wire ctx .variant col h v w) := by
  intro e he
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp he
  refine ⟨?_, rfl⟩
  obtain ⟨_, src, bit⟩ := w
  simp only [sources] at hx
  simp only at hb ⊢
  cases src <;> simp only [variantSources, variantWord] at hx <;> (repeat' split at hx) <;>
    first
    | exact lt_of_lt_of_le (mem_indicatorSources_lt hx) (by decide)
    | (simp only [List.mem_cons, List.not_mem_nil, or_false, variantOne,
        committedSource, Protocol.Layout.keysDifferColumn, Protocol.Layout.shouldBranchColumn,
        Protocol.Layout.jalrLowBitColumn] at hx; omega)
    | simp at hx

/-- The ordinary forms of the configured variant, before adding the crossing toggles. -/
def ordinary (ctx : Context) (v : Variant) (h : ℕ) (line : Line) : List Entry :=
  ⟨Lane.controlResidualColumn, variantOne, h⟩ :: laneRails ctx h v line.rails ++
    form ctx .variant Lane.controlResidualColumn h v line.control ++
    (List.range 64).flatMap (fun bit =>
      wire ctx .variant (rdResidual + bit) h v ⟨0, .RdWriteValue, bit⟩ ++
      wire ctx .variant (nextPCResidual + bit) h v ⟨0, .NextPC, bit⟩ ++
      if bindsStoreValue v then wire ctx .variant (ramResidual + bit) h v ⟨0, .Inc, bit⟩ else []) ++
    form ctx .variant rdResidual h v line.rdExpected ++
    form ctx .variant nextPCResidual h v line.nextPcExpected

/-- The split separates sources below word 13 from the extra crossing equation. -/
theorem variant_split (cfg : Configuration) (ctx : Context) (v : Variant) (h : ℕ) :
    Configured.variantToggles cfg ctx v h =
      ordinary ctx v h (v.lineFor cfg) ++ Configured.crossingToggles cfg v h := rfl

/-- Every ordinary form uses the variant selector and stays below the count words. -/
theorem ordinary_block (ctx : Context) (v : Variant) (h : ℕ) {l : Line}
    (hwf : ∀ f ∈ l.forms, formWF f = true) : Block 832 h (ordinary ctx v h l) := by
  have frm : ∀ col, ∀ f ∈ l.forms, Block 832 h (form ctx .variant col h v f) :=
    fun _ _ hf => block_flatMap fun _ hw => wire_block ctx _ h v (formWires_lt (hwf _ hf) hw).2
  have mem : ∀ f ∈ [l.rdExpected, l.nextPcExpected, l.control, branchForm], f ∈ l.forms :=
    fun _ hf => List.mem_append_right _ hf
  unfold ordinary
  refine (((Block.append ?_ (frm _ _ (mem _ (by simp)))).append ?_).append
    (frm _ _ (mem _ (by simp)))).append (frm _ _ (mem _ (by simp)))
  · intro e he
    rcases List.mem_cons.mp he with rfl | he
    · exact ⟨by change variantOne < 832; decide, rfl⟩
    suffices Block 832 h (laneRails ctx h v l.rails) from this e he
    cases hr : l.rails with
    | none => simp [Block, laneRails]
    | and a b c =>
      have m := mem_forms_and hr
      exact ((frm _ a (m _ (by simp))).append (frm _ b (m _ (by simp)))).append
        (frm _ c (m _ (by simp)))
    | compare k lt =>
      have m := mem_forms_compare hr
      refine (((frm _ k.keys.1 (m _ (by simp))).append (frm _ k.keys.2 (m _ (by simp)))).append
        (block_flatMap fun _ _ => wire_block ctx _ h v (by decide))).append ?_
      exact block_flatMap fun _ hw => wire_block ctx _ h v
        (formWires_lt (hwf lt (m _ (by simp))) (List.mem_filter.mp hw).1).2
    | adder a b c =>
      have m := mem_forms_adder hr
      have bits : ∀ w ∈ [a,b,c].flatMap formWires, w.bit < 64 := by
        intro w hw
        obtain ⟨f,hf,hw⟩ := List.mem_flatMap.mp hw
        exact (formWires_lt (hwf f (m f hf)) hw).2
      simp only [laneRails, carryStep]
      refine (((Block.append ?_ (frm _ a (m _ (by simp)))).append (frm _ c (m _ (by simp)))).append ?_)
      · refine block_flatMap fun w hw => wire_block ctx _ h v (bits w ?_)
        rw [List.flatMap_cons]
        exact List.mem_append_right _ (List.mem_filter.mp hw).1
      · refine block_flatMap fun w hw => (Block.append ?_ ?_).append ?_
        all_goals split
        all_goals first | exact wire_block ctx _ h v (bits w hw) | simp [Block]
  · refine block_flatMap fun bit hb => ?_
    have lt := List.mem_range.mp hb
    refine ((wire_block ctx _ h v lt).append (wire_block ctx _ h v lt)).append ?_
    split
    · exact wire_block ctx _ h v lt
    · simp [Block]

/-- Crossing toggles read two count words and fixed low-position columns. -/
theorem crossing_block (cfg : Configuration) (v : Variant) (h : ℕ) :
    Block 1024 h (Configured.crossingToggles cfg v h) := by
  unfold Configured.crossingToggles
  split
  · refine Block.append (by simp [Configured.countSources, Block]) ?_
    split
    · split
      · intro e he
        obtain ⟨d,hd,rfl⟩ := List.mem_map.mp he
        have lt := List.mem_range.mp (List.mem_filter.mp hd).1
        refine ⟨?_, rfl⟩
        simp only [committedSource, Protocol.Layout.posChunkStart, Fin.val_zero]
        omega
      · simp [Block]
    · simp [Block]
  · simp [Block]

/-- Catalogue selectors and both parts of each variant fit in the sort key. -/
theorem variant_block {cfg : Configuration} (ha : cfg.ap = false) (ctx : Context)
    {v : Variant} (hv : v ∈ cfg.variants) (h : ℕ) :
    Block 1024 h (Configured.variantToggles cfg ctx v h) := by
  rw [variant_split]
  refine Block.append ?_ (crossing_block cfg v h)
  intro e he
  obtain ⟨lt,sel⟩ := ordinary_block ctx v h (List.all_eq_true.mp (line_checks ha hv).1) e he
  exact ⟨by omega,sel⟩

/-- All variant entries, including the two additional count words, sort without collisions. -/
theorem variant_fits {cfg : Configuration} (ha : cfg.ap = false) (ctx : Context) :
    Fits (Configured.laneToggles cfg ctx .variant) := by
  intro e he
  obtain ⟨⟨v,i⟩, hp, he⟩ := List.mem_flatMap.mp he
  obtain ⟨hlt, hv⟩ := List.mem_zipIdx' hp
  have mem : v ∈ cfg.variants := hv ▸ List.getElem_mem hlt
  obtain ⟨lt,sel⟩ := variant_block ha ctx mem i e he
  exact ⟨lt, by have := cfg.variants_length_le; omega⟩

end BinaryJoltQed.Constraints.Run.Routing
