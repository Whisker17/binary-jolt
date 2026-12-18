import BinaryJoltQed.Protocol.Correspondence.SpartanOuter
import BinaryJoltQed.Protocol.Routes.Correct.Invalid
import BinaryJoltQed.Run.Complete.Transfer
import BinaryJoltQed.Run.Sound.Transfer

/-!
# Selected bytecode rows from the Spartan zero claim

On a Boolean table with one-hot constraint chunks, the Spartan member's zero claim at every
batch point implies both routed-witness matching and lane satisfaction for admitted source
rows over the GHASH field with $\theta=X$.

The member uses the lane factors of the routed table
(`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::output_expression`).
Evaluating its zero claim on the Boolean cube gives a zero residual at every row and cycle.
At a cycle that selects an invalid bytecode row, row 1 instead has residual $\theta^4$.
Thus each selected row is valid before the proof uses the lane relation. The context supplies
`RowsEncoded`, and `Run.SourceRows` supplies a stored source row at each valid index.
Routing correctness on these rows gives matching over $\mathbb F_2$, which transfers to the
GHASH field. The Spartan correspondence then gives `LaneRowsHold`.

The zero claim here quantifies over all batch points with the openings evaluated on the
given table. A verifier transcript supplies a claim at its sampled point.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.SpartanOuter

open BF128Ghash (ConcreteBF128Ghash)

/-- At a cycle with one-hot bytecode chunks, a zero residual at row 1 forces the selected
public bytecode row to be valid whenever the control coefficient is nonzero. -/
theorem selectedRow_valid_of_laneResidual {F : Type} [Field F] [CharP F 2]
    (ctx : EvalContext F) (bits : Fin (2 ^ ctx.logT) → Fin 256 → Bool) (hθ : ctx.θ ≠ 0)
    (j : Fin (2 ^ ctx.logT))
    (hot : ∀ c ∈ Layout.bytecodeChunks ctx.widths, Tables.OneHot (bits j) c.1 c.2)
    {k : Fin (2 ^ Tables.logKBytecode ctx.widths)}
    (hk : Layout.bytecodeIndex ctx.widths (bits j) = k.val)
    (hz : Tables.laneResidual ctx.θ (ctx.witness (fun t c => Tables.ofBool (bits t c))) 1 j = 0) :
    ctx.pub.valid k = true := by
  cases hv : ctx.pub.valid k with
  | true => rfl
  | false =>
    have he := Routes.laneResidual_invalid ctx.widths bits ctx.pub ctx.encoded j hot hk hv
      ctx.route ctx.θ
    exact False.elim (pow_ne_zero 4 hθ (he.symm.trans hz))

/-- On a Boolean field table with one-hot restored chunks and stored source rows at the valid
indices, the universal Spartan zero claim implies both lane satisfaction and routing correctness. -/
theorem laneRowsHold_and_routedWitnessMatches_of_sum_eq_zero
    (ctx : EvalContext ConcreteBF128Ghash) (B : Fin (2 ^ ctx.logT) → Fin 256 → ConcreteBF128Ghash)
    (hθ : ctx.θ = Encoding.theta) (hb : BitsBoolean B) (hc : ChunksOneHot ctx.widths B)
    (hs : Run.SourceRows ctx.lowestAddress ctx.pub)
    (hz : ∀ τ : Fin (6 + ctx.logT) → ConcreteBF128Ghash,
      ∑ v : Fin (6 + ctx.logT) → Fin 2,
        summand ctx B τ (fun i => ((v i : ℕ) : ConcreteBF128Ghash)) = 0) :
    LaneRowsHold ctx.widths B ctx.pub ctx.lowestAddress ∧
      RoutedWitnessMatches ctx.widths B ctx.pub ctx.lowestAddress := by
  let bits := Run.boolOf B
  have hemb : B = fun j c => Tables.ofBool (bits j c) := by
    funext j c
    rcases hb j c with h | h <;> simp [bits, Run.boolOf, h, Tables.ofBool]
  have hmap := hemb.trans (Tables.embed_eq_mapTable bits)
  have hmirror : ChunksOneHot ctx.widths (boolTable bits) := by
    intro c j
    obtain ⟨v, hv⟩ := hc c j
    refine ⟨v, fun w => Run.Sound.bitHom_injective (F := ConcreteBF128Ghash) ?_⟩
    rw [← Tables.mirrorChunk_map, ← hmap, hv w, Tables.map_indicator]
  have hot := Run.Sound.oneHot_of_chunksOneHot ctx.widths bits hmirror
  have hres := (sum_summand_eq_zero_iff ctx B).mp hz
  rw [hemb] at hres
  have hne : ctx.θ ≠ 0 := by
    rw [hθ]
    decide
  have hr : RoutedWitnessMatches ctx.widths B ctx.pub ctx.lowestAddress := by
    rw [hemb]
    apply Run.routedWitnessMatchesWith_embed
    apply Routes.routedWitnessMatches_of_rows
    · exact hot
    · intro j
      have hbc : ∀ c ∈ Layout.bytecodeChunks ctx.widths, Tables.OneHot (bits j) c.1 c.2 :=
        fun c hc' => hot j c (by simp [Layout.constraintChunks, hc'])
      let k : Fin (2 ^ Tables.logKBytecode ctx.widths) :=
        ⟨_, Tables.bytecodeIndex_lt ctx.widths (bits j) hbc⟩
      have hv := selectedRow_valid_of_laneResidual ctx bits hne j hbc (k := k) rfl (hres 1 j)
      obtain ⟨i, _, _, hrow⟩ := hs k hv
      exact ⟨k, _, rfl, hrow⟩
  exact ⟨laneRowsHold_of_sum_summand_eq_zero ctx B hθ hr hz, hr⟩

end BinaryJoltQed.Protocol.SpartanOuter
