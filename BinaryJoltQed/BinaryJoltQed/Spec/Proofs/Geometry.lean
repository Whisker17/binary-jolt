import BinaryJoltQed.Spec.Proofs.Candidates
import BinaryJoltQed.Spec.Proofs.AdmissionFacts
import BinaryJoltQed.Spec.Proofs.Selection

/-!
# Native dimensions and compiled geometry of a canonical header

The recomputed placement meets the geometry and resource bounds of both canonical
registration domains.
-/

namespace BinaryJoltQed.Spec.Packing

open Protocol Verifier

/-- Without overflow the native layout inserts no sheet padding. -/
private theorem noPadding (digits : List ℕ) (start : ℕ)
    (fits : start + widthColumns digits ≤ Layout.width) :
    Layout.startAt start digits digits.length = start + widthColumns digits := by
  induction digits generalizing start with
  | nil => simp [Layout.startAt, widthColumns]
  | cons d ds ih =>
    have eq : widthColumns (d :: ds) = Layout.indicators d + widthColumns ds := rfl
    rw [eq] at fits
    have pad : Layout.padStart start d = start := by
      unfold Layout.padStart
      exact ite_eq_right (by have := Nat.mod_le start Layout.width; omega)
    rw [List.length_cons, Layout.startAt, pad, ih (start + Layout.indicators d) (by omega),
      eq, Nat.add_assoc]

/-- The finite native address choices respect the five-bit bound, count and sum laws. -/
private theorem digits {n d : ℕ} (bound : n ≤ 20)
    (mem : d ∈ (List.range' 1 (min 12 n)).filter (chunksFit n)) :
    let xs := Layout.balancedWidths n d
    Exec.WidthList.Checked xs ∧ xs.sum = n ∧ xs.length ≤ 12 ∧ ∀ w ∈ xs, w ≤ 5 := by
  have table : ∀ i : Fin 21, ∀ j ∈ (List.range' 1 (min 12 i.val)).filter (chunksFit i.val),
      let xs := Layout.balancedWidths i.val j
      Exec.WidthList.Checked xs ∧ xs.sum = i.val ∧ xs.length ≤ 12 ∧ ∀ w ∈ xs, w ≤ 5 := by
    decide +kernel
  exact table ⟨n, by omega⟩ d mem

/-- The key's column tally is exactly the native prefix consumed by its two lists. -/
private theorem native {b a : ℕ} {key : ℕ × ℕ × ℕ × ℕ} {p : Placement}
    (hb : b ≤ 20) (ha : a ≤ 20)
    (mem : (key, p.bytecodeChunks, p.ramChunks) ∈ chunkCandidates b a) :
    LayoutFacts b a (p.widths b a) ∧
    Layout.usedColumns (p.widths b a) = Layout.fixedColumns + key.2.2.1 ∧
    ∀ xs ∈ p.digitLists b a, xs.length ≤ 12 ∧ ∀ w ∈ xs, w ≤ 5 := by
  have fits := columnLimit mem
  obtain ⟨db, bc, hr⟩ := List.mem_flatMap.mp mem
  obtain ⟨dr, ram, eq⟩ := List.mem_filterMap.mp hr
  dsimp only at eq
  split at eq <;> try contradiction
  obtain ⟨rfl, edb, edr⟩ := Prod.mk.inj (Option.some.inj eq) |>.imp_right Prod.mk.inj
  subst db dr
  obtain ⟨cb, sb, wb⟩ := digits hb bc
  obtain ⟨cr, sr, wr⟩ := digits ha ram
  have tally : widthColumns (Layout.placementWidths (p.widths b a)) =
      widthColumns (p.widths b a).bytecode + widthColumns (p.widths b a).ram := by
    simp [Layout.placementWidths, widthColumns, Nat.add_comm]
  have actual := noPadding (Layout.placementWidths (p.widths b a)) Layout.fixedColumns
    (by rw [tally]; exact fits)
  rw [tally] at actual
  refine ⟨⟨⟨cb, cr⟩, actual.trans_le fits, sr, sb⟩, actual, ?_⟩
  simp only [Placement.digitLists, List.forall_mem_cons, List.not_mem_nil, false_implies,
    implies_true, and_true]
  exact ⟨wb, wr⟩

/-- The pointer frontier bounds the expanded coefficients and the two read directions. -/
private theorem resourceBounds {t b a : ℕ} {p : Placement}
    (small : ∀ l ∈ p.integer, Small t l)
    (widths : ∀ xs ∈ p.digitLists b a, xs.length ≤ 12 ∧ ∀ w ∈ xs, w ≤ 5) :
    p.expandedCoefficients t b a ≤ 2 ^ 24 ∧ p.pointerReadEntries t ≤ 2 ^ 20 := by
  have nativeCost (xs : List ℕ) (mem : xs ∈ p.digitLists b a) :
      (xs.map (2 ^ ·)).sum ≤ 384 := by
    obtain ⟨len, limit⟩ := widths _ mem
    exact (sumLimit xs _ (k := 2 ^ 5) fun w hw =>
      Nat.pow_le_pow_right (by decide) (limit w hw)).trans (by omega)
  have bc := nativeCost (p.widths b a).bytecode (by simp [Placement.digitLists])
  have ram := nativeCost (p.widths b a).ram (by simp [Placement.digitLists])
  simp only [Placement.expandedCoefficients, Placement.pointerReadEntries, List.map_append,
    List.sum_append]
  cases eq : p.integer with
  | none => simp; omega
  | some l =>
    have ok := small l eq
    have chunks := ok.chunks
    have bound : ((Layout.balancedWidths t l.pointerChunks).map (2 ^ ·)).sum ≤ 524 := by
      have cost (xs : List ℕ) : (xs.map (2 ^ ·)).sum ≤
          (xs.map Layout.indicators).sum + xs.length := by
        induction xs with
        | nil => simp
        | cons w ws ih =>
          simp only [List.map_cons, List.sum_cons, List.length_cons, Layout.indicators]
          omega
      have h := cost (Layout.balancedWidths t l.pointerChunks)
      have length : (Layout.balancedWidths t l.pointerChunks).length = l.pointerChunks := by
        simp [Layout.balancedWidths]
      rw [length] at h
      exact h.trans (Nat.add_le_add ok.cells chunks)
    have read := Nat.mul_le_mul (show 2 * (3 * l.pointerChunks + 2) ≤ 76 by omega) bound
    simp only [Option.map_some, Option.getD_some]
    omega

/-- The canonical rows have identical native policies and allow at least five doublings. -/
private theorem policies {reg : Registration} {t : ℕ} (canonical : CanonicalMask3 reg)
    (trace : reg.sizes.traceBits t = true) (sheets : ℕ) (growth : sheets ≤ 5) :
    reg.nativePolicy = ⟨5, 12, 1⟩ ∧ reg.caps = ⟨2 ^ 16, 2 ^ 24, 2 ^ 20⟩ ∧
      reg.sizes.committedRowBits (t + sheets) = true := by
  rcases canonical with rfl | rfl <;> refine ⟨rfl, rfl, ?_⟩ <;>
    simp only [benchmarkFields, fixtureFields, exponentMask, decide_eq_true_eq] at trace ⊢ <;> omega

/-- For admitted record entries, the placement selected for the header's declared capacities
reserves exactly those capacities and passes all geometry and resource checks in either canonical
row.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-arith/src/family/capacity.rs::spans` -/
theorem geometry {reg : Registration} {t b : ℕ} {h : Header reg.configuration t}
    (canonical : CanonicalMask3 reg) (trace : reg.sizes.traceBits t = true)
    (admitted : recordsAdmitted reg t h.records = true)
    (lim : Limits h) (hb : 1 ≤ b ∧ b ≤ 20) :
    ∃ p, p.integerCapacity = h.integerCapacity ∧ PlacementAdmitted reg h b p ∧
      GeometryAdmitted reg h b p := by
  obtain ⟨c, chosen, ok⟩ := selectedTrial lim (headerTotal h admitted) hb
  have reserved := selectedCapacity chosen
  obtain ⟨layout, tally, widths⟩ := native hb.2 lim.ram.2 ok.member
  obtain ⟨sizes, inside, apart⟩ := ok.correct
  rw [← tally] at inside
  have rows : t + c.placement.logSheets ≤ maxLogRows := by
    have := lim.trace
    have := ok.sheets
    unfold maxLogRows
    omega
  refine ⟨_, reserved, ⟨chosen, layout, rows, sizes, inside, apart⟩, ?_⟩
  obtain ⟨policy, caps, committed⟩ := policies canonical trace _ ok.sheets
  have one : c.placement.nativeLogSheets b h.logKRam.toNat ≤ 0 := by
    apply Nat.clog_le_of_le_pow
    have le := layout.2.1
    unfold Layout.Admissible Layout.width at le
    omega
  have tiles := (segmentBudget lim _ ok.small).2
  rw [← sizes, List.length_map] at tiles
  unfold GeometryAdmitted
  rw [policy, caps, Nat.eq_zero_of_le_zero one]
  exact ⟨le_rfl, widths, committed, tiles, resourceBounds ok.small widths⟩

end BinaryJoltQed.Spec.Packing
