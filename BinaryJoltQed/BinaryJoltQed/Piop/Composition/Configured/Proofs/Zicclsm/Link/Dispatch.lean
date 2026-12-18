import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

/-!
# Sending a failed decoding to the corresponding verifier draws

If any occupied table lacks a decoding, a nonzero polynomial must vanish at
either the RAM address point or the joint record and cycle point. Both alternatives
use the coordinates carried by the actual memory claims, with the degree bounds
charged by those phases.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Reduce.Ports Router.Cycles Verifier.Transcript MvPolynomial
open private StraddlePlacement.link_space from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement

variable {g : PortGeometry} {f : StraddleFamily}
  {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle}

private theorem draw_index (occ : f ∈ occupiedFamilies g) :
    ∃ index : Fin (g.recordBits f) ↪ Fin (linkDrawCount (Composition.linkPhase g)),
      ∀ r, recordPoint g (List.ofFn r) f = r ∘ index := by
  have space := StraddlePlacement.link_space occ
  let start := linkStart g f + 3
  have fits (i : Fin (g.recordBits f)) : start + i.val < linkDrawCount (Composition.linkPhase g) :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_left i.isLt start) space
  let ix : Fin (g.recordBits f) → Fin (linkDrawCount (Composition.linkPhase g)) :=
    fun i => ⟨start + i.val, fits i⟩
  have unique : Function.Injective ix := by
    intro i j eq
    exact Fin.ext (Nat.add_left_cancel (show start + i.val = start + j.val from
      congrArg Fin.val eq))
  refine ⟨⟨ix, unique⟩, fun r => ?_⟩
  funext i
  change (List.ofFn r).getD (start + i.val) 0 = r (ix i)
  simp [List.getD, fits, ix]

private theorem read_transport {n m : ℕ} (time : n = m) (p : MvPolynomial (Fin n) F128)
    (ne : p ≠ 0) (degree : ∀ j, p.degreeOf j ≤ 2) :
    ∃ q : MvPolynomial (Fin m) F128, q ≠ 0 ∧ (∀ j, q.degreeOf j ≤ 2) ∧
      ∀ x, eval x q = eval (x ∘ Fin.cast time) p := by
  subst m
  exact ⟨p, ne, degree, fun _ => rfl⟩

private theorem cycle_transport {n m b : ℕ} (time : n = m)
    (p : ConfiguredResidual (Composition.linkPhase g) n)
    (ne : p ≠ 0) (degree : ∀ j, p.degreeOf (.inr j) ≤ 2)
    (bound : (∑ j, p.degreeOf (.inl j)) ≤ b) :
    ∃ q : ConfiguredResidual (Composition.linkPhase g) m, q ≠ 0 ∧
      (∀ j, q.degreeOf (.inr j) ≤ 2) ∧ (∑ j, q.degreeOf (.inl j)) ≤ b ∧
      ∀ r x, eval (Sum.elim r x) q = eval (Sum.elim r (x ∘ Fin.cast time)) p := by
  subst m
  exact ⟨p, ne, degree, bound, fun _ _ => rfl⟩

/-- The two possible failures are measured at the points of the configured
memory transcript. This also covers tables with no record coordinates. -/
theorem failed_router_decoding (native : Memory.Bytecode.NativeConfiguration admitted)
    (placement : PortPlacement g view) (data : bundle.Data)
    (bad : ¬ ∀ f ∈ occupiedFamilies g, ∃ d, TableDecodes (pointerReads g f)
      (placement.tables data f) d) :
    (∃ p : MvPolynomial (Fin (readConfig native).logKRam) F128, p ≠ 0 ∧
      (∀ j, p.degreeOf j ≤ 2) ∧ ∀ claims : MemoryClaims native placement,
        (claims.ports, data) ∈ parameterInputLanguage g (pointerReads g) (O := bundle)
          placement.tables → eval claims.reads.aRam p = 0) ∨
    (∃ p : ConfiguredResidual (Composition.linkPhase g) admitted.logT, p ≠ 0 ∧
      (∀ j, p.degreeOf (.inr j) ≤ 2) ∧ (∑ j, p.degreeOf (.inl j)) ≤ straddleLinkLoss g ∧
      ∀ (claims : MemoryClaims native placement) (linked : LinkedStatement Unit (Composition.linkPhase g))
        (point : Fin admitted.logT → F128), claims.router.cycle = point →
        claims.router.point = recordPoint g (List.ofFn linked.links.draws) →
        (claims.ports, data) ∈ parameterInputLanguage g (pointerReads g) (O := bundle)
          placement.tables → eval (Sum.elim linked.links.draws point) p = 0) := by
  obtain ⟨f, bad⟩ := not_forall.mp bad
  obtain ⟨occ, fail⟩ := not_forall.mp bad
  obtain ⟨index, eq⟩ := draw_index occ
  rcases failed_decoding_residual (O := bundle) (view := placement.tables) (data := data)
    index fail with ⟨p, ne, deg, van⟩ | ⟨p, ne, deg, bound, van⟩
  · obtain ⟨q, ne, deg, hq⟩ := read_transport placement.ram p ne deg
    refine .inl ⟨q, ne, deg, fun claims valid => ?_⟩
    exact (hq claims.reads.aRam).trans (van claims.ports (parameter_decoding_checks occ valid))
  · have time : g.logCycles = admitted.logT := congrArg PortGeometry.logCycles placement.dimensions
    obtain ⟨q, ne, deg, budget, hq⟩ := cycle_transport (g := g) time p ne deg
      (bound.trans ((Nat.le_succ _).trans (degree_le_loss occ)))
    refine .inr ⟨q, ne, deg, budget, fun claims linked point cycle pt valid => ?_⟩
    rw [hq, ← cycle]
    exact van claims.ports linked.links.draws ((congrFun pt f).trans (eq _))
      (parameter_decoding_checks occ valid)

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
