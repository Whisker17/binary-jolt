import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Step
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Prep

/-!
# Restricting integer identities through the configured cycle router

The cycle point tests the advice selector and the sum of live pointer indicators.
Both are multilinear. The optional link variables occur in neither table. A failed
identity selects one polynomial before the router draws any challenges.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.CycleResiduals

open Interactive Router Reduce.Ports Verifier.Transcript Integer Integer.Bridge Protocol
open LinkProof MvPolynomial
open private LinkProof.attach from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Pipeline
open private bridge_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle} {g : PortGeometry}
  {trace : B.Data → BitTable a}
  (batch : Cycles.NativeConfiguration a ⟨B, trace⟩ Unit (linkPhase g))
  (contract : batch.OutputContract) (ht : a.logT = shape.logT) (hg : g = headerPorts shape)
  (d : B.Data) (rest : batch.batch.Out → Batches B)

include contract ht hg in
/-- Restrict a cycle polynomial without spending any link degree. The stage from
`withoutGather_stage` or `gatherHost_stage` supplies the output contract.
`NativeRows` and `header_ports` give the dimensions. The continuation in M step 1
or 3 proves the sampled equation. `cycle_restrict` uses `cycle_charge` at each node. -/
theorem restrict (q : MvPolynomial (Fin a.logT) F128) (degree : ∀ i, q.degreeOf i ≤ 2)
    (tail : ∀ l y o, (rest (batch.batch.output l y o)).Proves shape d (eval y q = 0)) :
    (cycleRun trace batch rest).Proves shape d (q = 0) := by
  obtain ⟨p, deg, links, recover, value⟩ :=
    LinkProof.attach (n := Cycles.linkDrawCount (linkPhase g)) q degree
  refine (cycle_restrict batch contract ht hg d p deg (links.trans_le (Nat.zero_le _))
    rest ?_).mono recover
  exact fun l y o => (tail l y o).mono ((value _ _).trans ·)

include contract ht hg in
-- keep: (c) With both port families absent, one continuation suffices for all link inputs.
example (absent : ∀ family, g.occupied family = false)
    (q : MvPolynomial (Fin a.logT) F128) (degree : ∀ i, q.degreeOf i ≤ 2)
    (tail : ∃ l, ∀ y o, (rest (batch.batch.output l y o)).Proves shape d (eval y q = 0)) :
    (cycleRun trace batch rest).Proves shape d (q = 0) := by
  have unique : Subsingleton (Cycles.LinkedStatement Unit (linkPhase g)) := by
    rw [show linkPhase g = none by simp [linkPhase, occupiedFamilies, absent]]
    exact inferInstanceAs (Subsingleton Unit)
  obtain ⟨l, check⟩ := tail
  apply restrict batch contract ht hg d rest q degree
  intro other
  rw [unique.elim other l]
  exact check

include contract ht hg in
/-- A table equation at the output determines every Boolean entry under the router
price. The two stages and geometry supply the premises of `restrict`. M steps 1
and 3 obtain the two values from preparation and `MemoryFacts.advice`. -/
theorem tables (left right : Fin (2 ^ a.logT) → F128)
    (tail : ∀ l y o, (rest (batch.batch.output l y o)).Proves shape d
      (multilinearAt y left = multilinearAt y right)) :
    (cycleRun trace batch rest).Proves shape d (∀ j, left j = right j) := by
  let q := Bridge.tableExtension left - Bridge.tableExtension right
  have deg (i) : q.degreeOf i ≤ 1 :=
    (degreeOf_sub_le i _ _).trans (max_le (degreeOf_tableExtension _ _) (degreeOf_tableExtension _ _))
  refine (restrict batch contract ht hg d rest q (fun i => (deg i).trans one_le_two)
    (fun l y o => (tail l y o).mono ?_)).mono ?_
  · simp only [q, map_sub, eval_tableExtension, sub_eq_zero, imp_self]
  · intro h j
    simpa only [q, map_sub, eval_tableExtension_vertex, map_zero, sub_eq_zero] using
      congrArg (eval (bitVertex j)) h

/-- The live prefix commutes with interpolation. M step 3 uses the pointer indicators
from `liveCountTable`. Every inactive summand vanishes regardless of its cells. -/
theorem prefix_count {n m : ℕ} (live : ℕ) (point : Fin n → F128)
    (indicator : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    multilinearAt point (fun j => ∑ r, if r.val < live then indicator r j else 0) =
      ∑ r, if r.val < live then multilinearAt point (indicator r) else 0 := by
  simp only [multilinearAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => ?_
  split <;> simp [*]

include contract ht hg in
/-- The count equation tests exactly the live prefix, including an empty prefix
and a singleton domain. The host premises come from `gatherHost_stage`,
`LivePlan.Matches.native` and `header_ports`. M step 2 supplies the sum through
`recordPreparationInputLanguage`, `DigitsMatchPointer` and `MemoryFacts.advice`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem count_restrict {m : ℕ} (live : ℕ)
    (indicator : Fin (2 ^ m) → Fin (2 ^ a.logT) → F128)
    (advice : Fin (2 ^ a.logT) → F128)
    (tail : ∀ l y o, (rest (batch.batch.output l y o)).Proves shape d
      ((∑ r, if r.val < live then multilinearAt y (indicator r) else 0) =
        multilinearAt y advice)) :
    (cycleRun trace batch rest).Proves shape d
      (∀ j, (∑ r, if r.val < live then indicator r j else 0) = advice j) := by
  apply tables batch contract ht hg d rest _ advice
  intro l y o
  rw [prefix_count]
  exact tail l y o

include contract ht hg in
/-- The absent M branch tests zero advice at every cycle. `withoutGather_stage`,
`native_rows` and `header_ports` supply the host premises. M step 1 retains the
empty preparation check and the advice opening from `empty_memory`. -/
theorem advice_restrict (advice : Fin (2 ^ a.logT) → F128)
    (tail : ∀ l y o, (rest (batch.batch.output l y o)).Proves shape d
      (EvalContext.mleAt y advice = 0)) :
    (cycleRun trace batch rest).Proves shape d (∀ j, advice j = 0) := by
  apply tables batch contract ht hg d rest advice (fun _ => 0)
  intro l y o
  apply (tail l y o).mono
  rw [bridge_mle y advice]
  simp [multilinearAt]

/-- Keep the zero equation when passing through the empty preparation in
`emptyBatches`. The continuation is `empty_memory` in M step 1.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem empty_check (advice : F128) (next : Unit → Batches B) {P : Prop}
    (tail : (next ()).Proves shape d P) :
    (Batches.applyBatch (emptyRecordPreparation (O := B))
      (⟨Fin.elim0, Fin.elim0, advice, 0⟩ : RecordPreparationInput 0 0)
      (fun _ => none) next).Proves shape d (advice = 0 ∧ P) := by
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => ⟨?_, h.2⟩) (fun ⟨⟩ => tail)
  have eq : (0 : F128) + 0 = advice := of_decide_eq_true (h.1 _ List.mem_cons_self)
  exact eq.symm.trans (zero_add _)

/-- The one-hot chunks from `prove_empty` and the zero selector from `advice_restrict`
exclude ADVICE on sheet zero. `native_rows` and `original_trace` identify that sheet. -/
theorem no_advice {inst : Spec.Instance shape} {w : Witness shape}
    (n : Memory.Bytecode.NativeConfiguration a) (bits : BitTable a)
    (rows : NativeRows inst n) (same : HEq bits (w ⟨0, Nat.two_pow_pos _⟩))
    (hot : ChunksOneHot a.widths (fieldTable bits))
    (zero : ∀ j, Tables.fetch a.widths (fieldTable bits) (Memory.Bytecode.adviceRowTable n) j = 0) :
    NoAdviceRows inst w := by
  obtain ⟨time, widths, cfg, pub, _⟩ := rows
  have absent (j : Fin (2 ^ a.logT)) :
      (Constraints.Run.laneRow shape.configuration bits a.widths n.pub j).variant ≠ some .ADVICE := by
    have h := variant_fetch n bits (selected_of_hot hot) j
      (fun variant => Tables.ofBool (decide (variant = some .ADVICE)))
    rw [cfg] at h
    intro hit
    have eq := (zero j).symm.trans h
    simp [hit, Tables.ofBool] at eq
  have transfer (t : ℕ) (u : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool)
      (ht : t = shape.logT) (hu : u = inst.admitted.widths)
      (hp : HEq p (publicRows inst)) (hb : HEq b (w ⟨0, Nat.two_pow_pos _⟩))
      (h : ∀ j, (Constraints.Run.laneRow shape.configuration b u p j).variant ≠ some .ADVICE) :
      NoAdviceRows inst w := by
    subst t u
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hb
    exact h
  exact transfer _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same absent

end BinaryJoltQed.Piop.Composition.Configured.CycleResiduals
