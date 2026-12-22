import BinaryJoltQed.Piop.Straddle.ValueCheck
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Registration
import BinaryJoltQed.Records.PublicTiles.Proofs.Mass

/-!
# The value-check weights on public tiles

Each tile of a class carries the class's transposed table, weighted by the equality weight of its
fixed high record coordinates and of its low coordinates. Because the tiles are aligned, disjoint
and cover exactly the live prefix, the weights at a rank are the equality weight of the rank times
the table of its class, and zero off the live prefix. The tensors pass the verifier's shape checks,
so the trace claim registers, and splitting the trace weight at `maxTerms` keeps its total.

## Main results

* `tileWeights_eval`: the weights at one rank.
* `tileWeights_fits`: every tensor fits the record table.
* `traceClaim_validate`: the trace claim passes validation.
* `traceSum_traceClaim`: the trace claim's true total is the true trace value.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands
open BinaryJoltQed.Records.PublicTiles

variable {F : Type} [CommRing F]

/-- Restricting the indicator of one rank gives the equality weight at that rank. -/
private theorem tileTensor_hit {α : Type} {m : ℕ} (υ : Fin m → F) (t : Tile α)
    (aligned : 2 ^ t.logSize ∣ t.offset) (fits : t.offset + 2 ^ t.logSize ≤ 2 ^ m)
    (table : ℕ → F) {g b : ℕ} (hb : b < 64) (hit : t.offset ≤ g ∧ g < t.offset + 2 ^ t.logSize) :
    (tileTensor υ t table).eval g b = cubeWeight υ g * table b := by
  obtain ⟨i, hi, rfl⟩ : ∃ i < 2 ^ t.logSize, t.offset + i = g :=
    ⟨g - t.offset, by omega, Nat.add_sub_of_le hit.1⟩
  have h := t.restrict υ (fun j => if j = t.offset + i then table b else 0) aligned fits
  simpa [Tensor.eval, tileTensor, Shape.width, hit.1, hit.2, hb, Tile.weightedMass,
    Tile.lowSum, mul_ite, Finset.sum_ite_eq', hi] using h.symm

/-- In a list of disjoint tiles only the first match can contribute to the sum. -/
private theorem sum_tile_eval {α : Type} {m : ℕ} (υ : Fin m → F) (table : α → ℕ → F)
    (ts : List (Tile α)) (disjoint : (ts.flatMap Tile.ranks).Nodup)
    (aligned : ∀ t ∈ ts, 2 ^ t.logSize ∣ t.offset)
    (fits : ∀ t ∈ ts, t.offset + 2 ^ t.logSize ≤ 2 ^ m) {g b : ℕ} (hb : b < 64) :
    (ts.map fun t => (tileTensor υ t (table t.classId)).eval g b).sum =
      ((ts.find? fun t => t.offset ≤ g && g < t.offset + 2 ^ t.logSize).map fun t =>
        cubeWeight υ g * table t.classId b).getD 0 := by
  have mem (t : Tile α) : g ∈ t.ranks ↔ t.offset ≤ g ∧ g < t.offset + 2 ^ t.logSize := by
    simp only [Tile.ranks, List.mem_map, List.mem_range]
    constructor
    · rintro ⟨i, hi, rfl⟩
      omega
    · intro h
      exact ⟨g - t.offset, by omega, Nat.add_sub_of_le h.1⟩
  induction ts with
  | nil => simp
  | cons t ts ih =>
    rw [List.flatMap_cons, List.nodup_append] at disjoint
    rw [List.forall_mem_cons] at aligned fits
    rw [List.map_cons, List.sum_cons, ih disjoint.2.1 aligned.2 fits.2]
    by_cases hit : t.offset ≤ g ∧ g < t.offset + 2 ^ t.logSize
    · have miss : (ts.find? fun u => u.offset ≤ g && g < u.offset + 2 ^ u.logSize) = none := by
        simp only [List.find?_eq_none, Bool.and_eq_true, decide_eq_true_eq]
        intro u hu hu'
        exact disjoint.2.2 g ((mem t).mpr hit) g
          (List.mem_flatMap.mpr ⟨u, hu, (mem u).mpr hu'⟩) rfl
      rw [tileTensor_hit υ t aligned.1 fits.1 _ hb hit, miss]
      simp [hit.1, hit.2]
    · have miss : ¬ (t.offset ≤ g && g < t.offset + 2 ^ t.logSize) = true := by simpa using hit
      rw [List.find?_cons_of_neg (p := fun u : Tile α => u.offset ≤ g &&
        g < u.offset + 2 ^ u.logSize) miss]
      simp [Tensor.eval, tileTensor, Shape.width, hb, hit]

/-- **The weights at a rank.** When the live prefix fits the $2^m$ ranks, each component's weight
at a live rank of class $h$ is $\mathrm{eq}(\upsilon, g)$ times the transposed table of $h$ at the
bit, and it is zero at every other rank. Rust's
`straddle_gathers_match_boolean_sums_at_random_points` checks this together with `transpose`. -/
theorem tileWeights_eval {family : Family} (census : Census (Fin family.flagCount)) {m : ℕ}
    (fits : census.live ≤ 2 ^ m) (υ : Fin m → F) (θ : Fin family.valueBits → F) (k : Component)
    {g b : ℕ} (hb : b < 64) :
    Omega.eval (tileWeights family census υ θ k) g b =
      ((census.unrank g).map fun p =>
        cubeWeight υ g * backward family (family.pair p.1) (cubeWeight θ) k b).getD 0 := by
  simp only [Omega.eval, tileWeights, List.map_map, Census.unrank, Census.globalTile,
    Option.map_map, Function.comp_def]
  exact sum_tile_eval υ (fun h => backward family (family.pair h) (cubeWeight θ) k)
    census.tiles (by rw [census.cover]; exact List.nodup_range)
    (fun _ ht => (census.aligned ht).2) ((census.fits_iff _).mpr fits) hb

/-- Every tensor of the weights is a word tensor on an aligned window inside the $2^m$ ranks. -/
theorem tileWeights_fits {family : Family} (census : Census (Fin family.flagCount)) {m : ℕ}
    (fits : census.live ≤ 2 ^ m) (υ : Fin m → F) (θ : Fin family.valueBits → F) (k : Component) :
    Omega.fits (tileWeights family census υ θ k) .word m = true := by
  apply List.all_eq_true.mpr
  intro τ hτ
  unfold tileWeights at hτ
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hτ
  have bound := (census.fits_iff _).mpr fits t ht
  have size : t.logSize ≤ m :=
    (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)
  have start : t.offset / 2 ^ t.logSize < 2 ^ (m - t.logSize) := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add, Nat.sub_add_cancel size]
    have := Nat.two_pow_pos t.logSize
    omega
  simp [tileTensor, Tensor.fits, Nat.mod_eq_zero_of_dvd (census.aligned ht).2, size, start]

/-- The trace claim passes the verifier's validation on the family's record table: its trace is
nonempty, every tensor has the source's word shape and fits, and every chunk is within
`maxTerms`. -/
theorem traceClaim_validate {family : Family} (shape : ValueShape family)
    (fits : shape.census.live ≤ 2 ^ shape.logRecords) (υ : Fin shape.logRecords → F)
    (θ : Fin family.valueBits → F) (sent : ValueFields F) :
    validate shape.logRecords [traceClaim shape υ θ sent] = .ok () := by
  have h := tileWeights_fits shape.census fits υ θ .trace
  have word : family.valueSource.shape = .word := by cases family <;> rfl
  simp only [validate_eq_ok_iff, List.forall_mem_singleton, MixedClaim.Valid, traceClaim]
  generalize tileWeights family shape.census υ θ .trace = ω at h ⊢
  unfold traceTerms
  split
  · simp [Omega.fits]
  next nonempty =>
    constructor
    · rw [List.isEmpty_iff_length_eq_zero] at nonempty
      simp only [ne_eq, List.map_eq_nil_iff, List.range_eq_nil, maxTerms]
      omega
    · intro term ht
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp ht
      refine ⟨?_, List.length_take_le _ _⟩
      simp only [word, Omega.fits, List.all_eq_true] at h ⊢
      exact fun τ hτ => h τ (List.mem_of_mem_drop (List.mem_of_mem_take hτ))

/-- The first `n` chunks together have the value of the first `maxTerms * n` tensors. -/
private theorem sum_chunks (ω : Omega F) (value : Omega F → F) (empty : value [] = 0)
    (add : ∀ u v, value (u ++ v) = value u + value v) (n : ℕ) :
    ((List.range n).map fun i => value ((ω.drop (maxTerms * i)).take maxTerms)).sum =
      value (ω.take (maxTerms * n)) := by
  induction n with
  | zero => simp [empty]
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, Nat.mul_succ, List.take_add, add]
    simp

/-- The chunks of the trace claim add up to the whole trace weight, so the claim's true total is
the true trace value. -/
theorem traceSum_traceClaim {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F)
    (sent : ValueFields F) :
    (traceClaim shape υ θ sent).traceSum (shape.table w) logT w.sources =
      (trueFields logT shape w υ θ).trace := by
  let value := fun ω : Omega F =>
    pair logT ((shape.table w).push ω.eval) (w.sources family.valueSource)
  have empty : value [] = 0 := by
    simp [value, pair, RecordTable.push, Omega.eval]
  have add (u v : Omega F) : value (u ++ v) = value u + value v := by
    simpa [MixedClaim.traceSum, value] using
      (MixedClaim.traceSum_split (shape.table w) logT w.sources [] [] family.valueSource
        u v 0 []).symm
  simp only [MixedClaim.traceSum, traceClaim, trueFields]
  generalize tileWeights family shape.census υ θ .trace = ω
  unfold traceTerms
  split
  next h =>
    rw [List.isEmpty_iff] at h
    subst ω
    simp
  · have cover : ω.length ≤ maxTerms * ((ω.length + maxTerms - 1) / maxTerms) := by
      unfold maxTerms
      omega
    simp only [List.map_map, Function.comp_def]
    exact (sum_chunks ω value empty add _).trans (congrArg value (List.take_of_length_le cover))

end BinaryJoltQed.Piop.Straddle
