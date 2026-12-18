import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# Lane rows at an invalid bytecode index

With one-hot bytecode chunks, each fetch reads the public field at the decoded index.
`RowsEncoded.invalid` makes the variant, shift kind, access kind, key kind and branch
selectors zero there. Each of the five router selectors contains one of these fields, as in
`crates/binary-jolt-kernels/src/router/shape.rs::RouterShape::selector_with`. Their contributions
vanish for any route tensor, leaving the unit correction in column 1
(`crates/binary-jolt-verifier/src/public/routes/lane.rs::LaneWeights::control_one`).

Column 1 enters the C factor at row 1 with weight $\theta^4$
(`crates/binary-jolt-arith/src/rows/lane.rs::lane_entry`). The row therefore has residual
$\theta^4$. Independently, the decoded lane witness has control residual 1 when its variant
is absent, as in `crates/binary-jolt-arith/src/words.rs::Words::compute`. Both arguments use
the bytecode-chunk hypotheses at just the selected cycle.
-/

namespace BinaryJoltQed.Protocol.Routes

open Layout (ChunkWidths)
open Tables (LaneRouter OneHot PublicRows RouteTensor logKRam logKBytecode)

private theorem fetch_eq_of_selected {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}
    (widths : ChunkWidths) (bits : Fin T → Fin 256 → Bool) (j : Fin T)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, OneHot (bits j) c.1 c.2)
    {k : Fin (2 ^ logKBytecode widths)} (hk : Layout.bytecodeIndex widths (bits j) = k.val)
    (f : Fin (2 ^ logKBytecode widths) → R) :
    Tables.fetch widths (fun t c => Tables.ofBool (bits t c)) f j = f k := by
  obtain ⟨_, hf⟩ := bytecodeRowSelected_bytecodeIndex (R := R) widths bits j hot
  exact (hf f).trans (congrArg f (Fin.ext hk))

section Invalid

variable {T : ℕ} (widths : ChunkWidths) (bits : Fin T → Fin 256 → Bool)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) {lowestAddress : BitVec 64}
  (encoded : RowsEncoded lowestAddress pub) (j : Fin T)
  (hot : ∀ c ∈ Layout.bytecodeChunks widths, OneHot (bits j) c.1 c.2)
  {k : Fin (2 ^ logKBytecode widths)} (hk : Layout.bytecodeIndex widths (bits j) = k.val)
  (invalid : pub.valid k = false)

include encoded hot hk invalid

/-- Every router selector vanishes at a cycle that selects an invalid row of an encoded table. -/
theorem select_invalid {R : Type*} [CommRing R] [CharP R 2]
    (r : LaneRouter) (h : Fin (2 ^ r.selectBits)) :
    Tables.select widths (fun t c => (Tables.ofBool (bits t c) : R)) pub r h j = 0 := by
  obtain ⟨hv, hs, hm, hc, hb, _⟩ := encoded.invalid k invalid
  have hf := fetch_eq_of_selected (R := R) widths bits j hot hk
  have hfalse : (Tables.ofBool false : R) = 0 := rfl
  cases r with
  | variant =>
    exact (hf (fun k' => Tables.ofBool (pub.variant k' h))).trans ((congrArg Tables.ofBool (hv h)).trans hfalse)
  | shift => simp only [Tables.select, Tables.shiftKind, hf, hs, hfalse, mul_zero]
  | memory => simp only [Tables.select, Tables.accessKind, hf, hm, hfalse, mul_zero]
  | compare => simp only [Tables.select, Tables.keyKind, hf, hc, hfalse, mul_zero]
  | branch => simp only [Tables.select, Tables.branch, hf, hb, hfalse, zero_mul]

/-- The routed witness at the selected invalid row has a one at column 1 and zeros elsewhere. -/
theorem routedWitness_invalid {R : Type*} [CommRing R] [CharP R 2]
    (route : RouteTensor) (c : Fin 448) :
    Tables.routedWitness widths (fun t y => (Tables.ofBool (bits t y) : R)) pub route c j =
      if c.val = Lane.controlResidualColumn then 1 else 0 := by
  simp only [Tables.routedWitness, select_invalid (R := R) widths bits pub encoded j hot hk invalid,
    mul_zero, Finset.sum_const_zero, zero_add]

/-- The unit correction contributes exactly $\theta^4$ to the selected invalid row's residual at
lane row 1. -/
theorem laneResidual_invalid {R : Type*} [CommRing R] [CharP R 2]
    (route : RouteTensor) (θ : R) :
    Tables.laneResidual θ (Tables.routedWitness widths (fun t c => Tables.ofBool (bits t c))
      pub route) 1 j = θ ^ 4 := by
  simp [Tables.laneResidual, Tables.laneA, Tables.laneB, Tables.laneC, Tables.laneSmallC, Lane.controlResidualColumn, Lane.rightKeyBitColumn,
    routedWitness_invalid (R := R) widths bits pub encoded j hot hk invalid]

/-- The lane witness of a cycle that selects an invalid row of an encoded table fails its lane
relation. -/
theorem not_laneHolds_invalid : ¬ Lane.Holds (laneWitness bits widths pub lowestAddress j) := by
  have hzero : (fun q => Tables.variant widths (boolTable bits) pub q j) = fun _ => 0 :=
    funext fun q => select_invalid (R := ZMod 2) widths bits pub encoded j hot hk invalid .variant q
  have hnone : (laneRow bits widths pub j).variant = none := by
    simp only [laneRow, hzero]
    have : selected (fun _ : Fin (2 ^ 6) => (0 : ZMod 2)) = none := by decide
    rw [this]
    rfl
  intro holds
  have cycle := (Lane.holds_witness_iff _).mp holds
  have control := cycle.2.2.2.2.1
  simp only [Rv64i.laneWords, Rv64i.Configured.laneWords, hnone] at control
  exact (by decide : (1#11 : BitVec 11) ≠ 0) control

end Invalid

end BinaryJoltQed.Protocol.Routes
