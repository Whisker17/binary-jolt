import BinaryJoltQed.Exec.Routers
import BinaryJoltQed.Verifier.Stages.Router.Weights.Correct

/-!
# The stage's route weights at its points

`weight_eq` reads $\theta^k$ as `powNat pts.θ k`. The stage passes constants instead, and has
no `Inputs.Represents`:
- `weight_pow`: the evaluator with any powers that agree with $\theta^k$ for $k < 5$ is
  `Exec.routeWeight`, since `tables` reads no other power (`tables_congr`);
- `routeWeights_eq`: over `ConcreteBF128Ghash` at $\theta = X$, the constants
  `ofBitVec (Lane.theta k)` are such powers (`Encoding.ofBitVec_theta_pow`);
- `routeWeight_points`: `Exec.routeWeight` over routes satisfying `RoutesAre` is
  `EvalContext.routeWeight` under five field equalities, in place of `Inputs.Represents`;
- `controlOne_eq`: `controlOne` is the ControlOne value `RouterShortDerived.value ctx .controlOne`.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Weights

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Exec (eqTable slotPoint laneEntry powNat RouteEntries RoutesAre)
open BF128Ghash (ConcreteBF128Ghash ofBitVec)

/-- `tables` reads the powers only below 5. -/
theorem tables_congr {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]
    (x ρ₁ : Array α) (laneA laneB : α) {pw pw' : Nat → α} (h : ∀ k < 5, pw k = pw' k) :
    tables x ρ₁ laneA laneB pw = tables x ρ₁ laneA laneB pw' := by
  have hl : laneWeight laneA laneB pw = laneWeight laneA laneB pw' := by
    funext rows c
    unfold laneWeight
    rcases laneEntry c with _ | ⟨f, i, k⟩
    · rfl
    · simp only [h k.val k.isLt]
  have hs : blockScale laneA laneB pw = blockScale laneA laneB pw' := by
    funext b
    rcases b with _ | _ | _ | _ | _ | _ | _ | b <;> simp [blockScale, h]
  simp only [tables, hl, hs]

variable {R : Type} [CommRing R] [Inhabited R] [CharP R 2]

/-- The evaluator with powers `pw` that agree with $\theta^k$ for $k < 5$ is `Exec.routeWeight`
over the canonical entries. -/
theorem weight_pow (pts : Exec.Points R) {pw : Nat → R} (hpw : ∀ k < 5, pw k = pts.θ ^ k)
    (widths : Layout.ChunkWidths) (lowestAddress : Nat) (r : Router) :
    weight (tables pts.x pts.ρ₁ pts.laneA pts.laneB pw) pts.x widths lowestAddress r =
      Exec.routeWeight pts r (canonical ⟨widths, lowestAddress⟩ r.toLane) := by
  rw [tables_congr _ _ _ _ (pw' := powNat pts.θ) fun k hk => by rw [hpw k hk, Exec.powNat_eq]]
  exact weight_eq pts widths lowestAddress r

/-- **The stage's route weights.** Over `ConcreteBF128Ghash` at $\theta = X$, the evaluator with
the constants `ofBitVec (Lane.theta k)` is `Exec.routeWeight` over the canonical entries. -/
theorem routeWeights_eq (pts : Exec.Points ConcreteBF128Ghash) (hθ : pts.θ = Encoding.theta)
    (widths : Layout.ChunkWidths) (lowestAddress : Nat) (r : Router) :
    weight (tables pts.x pts.ρ₁ pts.laneA pts.laneB fun k => ofBitVec (Lane.theta k)) pts.x
        widths lowestAddress r =
      Exec.routeWeight pts r (canonical ⟨widths, lowestAddress⟩ r.toLane) :=
  weight_pow pts (fun k hk => by rw [hθ]; exact Encoding.ofBitVec_theta_pow ⟨k, hk⟩) widths
    lowestAddress r

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- `Exec.routeWeight` over routes satisfying `RoutesAre` is `EvalContext.routeWeight` when the
points `x`, `ρ₁`, `laneA`, `laneB` and `θ` are the context's. -/
theorem routeWeight_points {pts : Exec.Points F} {ctx : EvalContext F} {routes : RouteEntries}
    (hx : pts.x = Array.ofFn ctx.x) (hρ : pts.ρ₁ = Array.ofFn ctx.ρ₁)
    (ha : pts.laneA = ctx.laneA) (hb : pts.laneB = ctx.laneB) (hθ : pts.θ = ctx.θ)
    (hr : RoutesAre routes ctx) (r : Router) :
    Exec.routeWeight pts r (routes r.toLane) = ctx.routeWeight r.toLane := by
  have hs : 2 ^ r.toLane.sourceBits < USize.size :=
    Exec.two_pow_lt_usize (by cases r <;> decide)
  have hh : 2 ^ r.toLane.selectBits < USize.size :=
    Exec.two_pow_lt_usize (by cases r <;> decide)
  have hw : ∀ c, (Exec.columnWeights pts).getD c 0 = Routes.extend ctx.columnWeight c := by
    intro c
    unfold Exec.columnWeights
    simp only [hρ, Exec.columnWeight_eq, ha, hb, hθ]
    rw [Exec.getD_ofFn]
    rfl
  unfold Exec.routeWeight
  rw [hx, Exec.idle_foldl, Exec.slotPoint_sourceSlots, Exec.slotPoint_selectSlots,
    Exec.entrySum_eq, hr]
  simp only [hw, Exec.eqTable_getD hs, Exec.eqTable_getD hh]
  rw [EvalContext.routeWeight]
  congr 1
  exact (Routes.sum_laneRoute_canonical _ _ _ _ _ _).symm

omit [Inhabited F] in
/-- **ControlOne.** With `θ4` $= \theta^4$ and the row point `ρ₁` of the context, `controlOne` is
the ControlOne value, the router weight of column 1. -/
theorem controlOne_eq (ctx : EvalContext F) {θ4 : F} (hθ : θ4 = ctx.θ ^ 4) :
    controlOne θ4 (Array.ofFn ctx.ρ₁) = RouterShortDerived.value ctx .controlOne := by
  simp only [RouterShortDerived.value, EvalContext.columnWeight, EvalContext.laneWeight]
  rw [Encoding.entry_eq_spec ⟨Lane.controlResidualColumn, by decide⟩]
  simp only [Lane.controlResidualColumn, Encoding.entrySpec, controlOne, Exec.getD_ofFn, Routes.extend, EvalContext.eqAt,
    Protocol.eq, Protocol.bits, Fin.prod_univ_six]
  have h0 : (1 : F) + ctx.ρ₁ 0 + 1 = ctx.ρ₁ 0 := by
    rw [add_comm 1, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  simp (config := { decide := true }) only [↓reduceIte, ↓reduceDIte, add_zero, one_mul]
  rw [h0, hθ]
  rfl

end BinaryJoltQed.Verifier.Stages.Router.Weights
