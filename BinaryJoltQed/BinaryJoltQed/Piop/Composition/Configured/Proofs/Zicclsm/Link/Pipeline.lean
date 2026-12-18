import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Router
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Links

/-!
# The router reductions in verifier order

The polynomial tracked through the slots and cycles depends only on a failed
input claim. The decoding, mirror, link and comparison failures each choose
one such polynomial before their corresponding draws. When all these claims
hold the ordinary five router folds and the optional gather suffice.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Router Reduce.Ports Verifier.Transcript Integer.Bridge Protocol MvPolynomial
open private Slots.eval_restrictSlots from BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals
open private renamed_degree from BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle}
  {view : Reduce.Cycles.TableView a B} {g : PortGeometry}
  (n : Memory.Bytecode.NativeConfiguration a) (p : PortPlacement g view)
  (trace : B.Data → BitTable a) (records : B.Data → List Rv64i.StraddleRecord)
  (d : B.Data)

def Reports (x : Cycles.Input a) (linked : Cycles.LinkedStatement Unit (linkPhase g))
    (point : Fin a.logT → F128) : Prop :=
  ∃ router : RouterClaims a g,
    router.slot = x.slotPoint ∧ router.cycle = point ∧
    router.point = recordPoint g (List.ofFn linked.links.draws) ∧
    MemoryFacts n p (trace d) (records d) d router ∧ RouterMirrors (trace d) x.slotPoint point

structure CycleStep (s : Spec.Shape) (x : Cycles.Input a) (child : Batches B)
    (P : Prop) : Prop where
  probe : ∀ q : Cycles.ConfiguredResidual (linkPhase g) a.logT,
    (∀ j, q.degreeOf (.inr j) ≤ 2) → (∑ j, q.degreeOf (.inl j)) ≤ straddleLinkLoss g →
    (∀ linked point, Reports n p trace records d x linked point →
      eval (Sum.elim linked.links.draws point) q = 0) → child.Proves s d (q = 0)
  address : AddressFailure n p d → child.Proves s d False
  links : ChunksOneHot a.widths (fieldTable (trace d)) → Configured.Decodes p d →
    child.Proves s d ((Composition.nativeRouter (bundle := B) g n trace records p.tables x false).familyHolds () d)
  normal : ChunksOneHot a.widths (fieldTable (trace d)) → Configured.Decodes p d →
    Required n p (trace d) d → child.Proves s d P

private theorem attach {m n : ℕ} (q : MvPolynomial (Fin m) F128) (deg : ∀ i, q.degreeOf i ≤ 2) :
    ∃ r : MvPolynomial (Fin n ⊕ Fin m) F128,
      (∀ j, r.degreeOf (.inr j) ≤ 2) ∧ (∑ j, r.degreeOf (.inl j)) = 0 ∧
      (r = 0 → q = 0) ∧ ∀ x y, eval (Sum.elim x y) r = eval y q := by
  let r := rename (Sum.inr : Fin m → Fin n ⊕ Fin m) q
  let bound := Sum.elim (fun _ : Fin n => 0) (fun _ : Fin m => 2)
  have hr : ∀ i, r.degreeOf i ≤ bound i := renamed_degree Sum.inr_injective _ bound deg
  refine ⟨r, fun i => hr (.inr i), Finset.sum_eq_zero fun i _ => Nat.eq_zero_of_le_zero
    (hr (.inl i)), fun h => rename_eq_zero_of_injective Sum.inr_injective h, ?_⟩
  intro x y
  rw [show r = _ from rfl, eval_rename, Sum.elim_comp_inr]

private theorem liftSlot (q : MvPolynomial (Fin 17) F128) (deg : ∀ i, q.degreeOf i ≤ 2) :
    ∃ r : MvPolynomial (Fin 17 ⊕ Fin 0) F128,
      (∀ j, r.degreeOf (.inl j) ≤ 2) ∧ (r = 0 → q = 0) ∧
      ∀ x, eval x q = 0 → Slots.restrictSlots r x = 0 := by
  refine ⟨rename Sum.inl q, fun j => ?_, fun h => rename_eq_zero_of_injective Sum.inl_injective h, ?_⟩
  · rw [degreeOf_rename_of_injective Sum.inl_injective]
    exact deg _
  intro x vanish
  apply Cycles.Residual.initial _ (fun j => Fin.elim0 j)
  intro y
  rw [Slots.eval_restrictSlots, eval_rename, Sum.elim_comp_inl]
  exact vanish

theorem pipeline {α : Type} (x : α → Cycles.Input a) (child : α → Batches B)
    (parent : Batches B) (P : α → Prop) (Q : Prop)
    (safe : Safe n p trace records d)
    (step : ∀ i, CycleStep n p trace records d shape (x i) (child i) (P i))
    (finish : (∀ i, (child i).Proves shape d (P i)) → parent.Proves shape d Q)
    (carry : ∀ m (r : MvPolynomial (Fin 17 ⊕ Fin m) F128),
      (∀ j, r.degreeOf (.inl j) ≤ 2) →
      (∀ i, (child i).Proves shape d (Slots.restrictSlots r (x i).slotPoint = 0)) →
      parent.Proves shape d (r = 0)) :
    parent.Proves shape d (Q ∧ Routed n p trace records d) := by
  have slot (r : MvPolynomial (Fin 17) F128) (bad : r ≠ 0) (deg : ∀ j, r.degreeOf j ≤ 2)
      (van : ∀ i, (child i).Proves shape d (eval (x i).slotPoint r = 0)) :
      parent.Proves shape d False := by
    obtain ⟨t, dt, h, ht⟩ := liftSlot r deg
    exact (carry _ t dt (fun i => (van i).mono (ht _))).mono (fun hr => bad (h hr))
  have abort (h : ∀ i, (child i).Proves shape d False) : parent.Proves shape d False :=
    slot 1 one_ne_zero (fun i => by simp) (fun i => (h i).mono False.elim)
  by_cases decoded : Configured.Decodes p d
  case neg =>
    apply Batches.Proves.mono (Q := Q ∧ Routed n p trace records d) (P := False) _ False.elim
    rcases failed_router_decoding n p d decoded with addr | ⟨q, ne, deg, budget, vanish⟩
    · exact abort fun i => (step i).address addr
    apply abort
    intro i
    refine ((step i).probe q deg budget ?_).mono ne
    rintro linked point ⟨router, _, cycle, record, facts, _⟩
    obtain ⟨m, reported, _, valid⟩ := facts.param
    exact vanish m linked point ((congrArg RouterClaims.cycle reported).trans cycle)
      ((congrArg RouterClaims.point reported).trans record) valid
  by_cases hot : ChunksOneHot a.widths (fieldTable (trace d))
  case neg =>
    obtain ⟨q, ne, deg, vanish⟩ := failed_hot_residual (trace d) hot
    refine (carry _ q (fun j => deg (.inl j)) ?_).mono (fun h => (ne h).elim)
    intro i
    let z := (x i).slotPoint
    obtain ⟨r, dr, budget, zero, value⟩ := attach (n := Cycles.linkDrawCount (linkPhase g))
      (Slots.restrictSlots q z) (fun j => (Cycles.Residual.degree_restrict q z j).trans (deg (.inr j)))
    refine ((step i).probe r dr (budget.trans_le (Nat.zero_le _)) ?_).mono zero
    rintro linked point ⟨_, _, _, _, _, mirrors⟩
    rw [value, Slots.eval_restrictSlots]
    exact vanish z point mirrors
  by_cases links : Linked n p trace records d
  case neg =>
    obtain ⟨q, ne, deg, vanish⟩ := StraddlePlacement.failed_link_residual n p trace records d decoded links
    exact (slot q ne deg (fun i => ((step i).links hot decoded).mono (vanish _))).mono False.elim
  have req := safe hot decoded links
  by_cases cmp : Memory.Read.ComparisonsAgree (readConfig n) (readHooks n p) (trace d) d
  case neg =>
    obtain ⟨q, ne, deg, vanish⟩ := StraddlePlacement.failed_comparison_residual
      (readConfig n) (readHooks n p) (trace d) d cmp
    refine (slot q ne (fun i => (deg i).trans one_le_two) ?_).mono False.elim
    intro i
    by_cases he : eval (x i).slotPoint q = 0
    · exact ((step i).normal hot decoded req).mono (fun _ => he)
    refine ((step i).probe 1 (fun _ => by simp) (by simp) ?_).mono
      (fun eq => (one_ne_zero eq).elim)
    rintro linked point ⟨router, hs, _, _, facts, _⟩
    exact (he (hs ▸ vanish router.slot 0 (facts.compared req))).elim
  exact (finish fun i => (step i).normal hot decoded req).mono
    fun h => ⟨h, decoded, hot, links, cmp⟩

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
