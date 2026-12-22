import BinaryJoltQed.Piop.Composition.Defs.Reduction.Native
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Join

/-!
# The joined cycle claim of the crossing-only slot prefix

Each occupied family registers a trace gather and a RAM gather. The scalar provider
takes the trace residual after the honest port fields remove the two old-word terms.
The empty registration runs without a prefix.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open Interactive Verifier Verifier.Transcript Router.Cycles Router.Slots.Virtual
open Reduce.Cycles (TableView)
open VirtualOperands (ExitShape)

variable {bundle : OracleBundle} {domain : Router.Slots.TraceDomain} {exit : ExitShape}

/-- The gather count is part of the output construction, independent of the polynomial
claims in the slot output language. -/
def Counted (gs : List (RoutedGather bundle)) (out : ConfiguredOutput domain exit gs) : Prop :=
  ∀ result, Join.prefixOf gs out = some result → result.count = gs.length

/-- The branch without a prefix carries no coefficient vector. -/
theorem counted_nil (out : Router.Slots.Output domain) :
    Counted (domain := domain) (bundle := bundle) (exit := exit) [] out := by
  intro result h
  cases h

/-- The slot protocol uses exactly one copy of the common draw per registered gather. -/
theorem counted_cons (g : RoutedGather bundle) (gs : List (RoutedGather bundle))
    (input : Router.Slots.Input domain) (c : Fin 2 → F128) (result : PrefixOutput exit) :
    Counted (domain := domain) (exit := exit) (g :: gs)
      (virtualOutput input c (g :: gs) result) := by
  intro out h
  cases Option.some.inj h
  rfl

private theorem honest_parts (routing : Router.Slots.NativeRouting domain bundle)
    (gs : List (RoutedGather bundle)) (out : ConfiguredOutput domain exit gs) (data : bundle.Data)
    (honest : (out, data) ∈ configuredHonestOutputLanguage routing exit gs) :
    (Join.slotOutput gs out, data) ∈ Router.Slots.outputLanguage routing ∧
      ∀ result, Join.prefixOf gs out = some result →
        (result, data) ∈ honestOutputLanguage routing gs exit := by
  cases gs with
  | nil => exact ⟨honest, fun _ h => by cases h⟩
  | cons g gs =>
    change (out, data) ∈ honestOutputLanguage routing (g :: gs) exit at honest
    refine ⟨honest.1.1, ?_⟩
    intro result h
    cases Option.some.inj h
    exact honest

private theorem prefix_present (gs : List (RoutedGather bundle))
    (out : ConfiguredOutput domain exit gs) (nonempty : gs ≠ []) :
    ∃ result, Join.prefixOf gs out = some result := by
  cases gs with
  | nil => exact (nonempty rfl).elim
  | cons _ _ => exact ⟨out, rfl⟩

private theorem trace_fits (c : Join.CrossingGather bundle) : c.gather.Fits exit := by
  intro p hp
  obtain rfl := List.mem_singleton.mp hp
  exact True.intro

private theorem ram_fits (c : Join.CrossingGather bundle) (memory : exit.memory = true) :
    c.ram.Fits exit := by
  intro p hp
  simp only [Join.CrossingGather.ram, RoutedGather.ofRam, List.flatMap_cons,
    List.flatMap_nil, OffsetWeight.products, List.cons_append, List.nil_append,
    List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl <;> exact memory

/-- Every nonempty registration has a scalar provider, with one trace gather per family.
Both RAM gathers use the physical memory field. -/
private theorem crossing_shape (logT : ℕ) (lo st : Option (Join.CrossingGather bundle))
    (hl : ∀ c ∈ lo, c.family = .load) (hs : ∀ c ∈ st, c.family = .store) :
    let r := Join.Registered.crossingOnly (logT := logT) lo st hl hs
    let e := (Join.Families.crossingOnly lo st).exitShape
    (r.joins = true ↔ r.gathers ≠ []) ∧
      (r.gathers ≠ [] → r.providers.HasOwner) ∧
      (∀ provider ∈ r.joinProviders, provider.gathers ≠ []) ∧
      ∀ g ∈ r.gathers, g.Fits e := by
  cases lo <;> cases st
  · intro r e
    exact ⟨⟨fun h => (by cases h), fun h => (h rfl).elim⟩, fun h => (h rfl).elim,
      fun _ h => (List.not_mem_nil h).elim, fun _ h => (List.not_mem_nil h).elim⟩
  all_goals
    intro r e
    have mem : e.memory = true := rfl
    refine ⟨⟨fun _ h => (by cases h), fun _ => rfl⟩, fun _ => Or.inr (by intro h; cases h),
      ?_, ?_⟩
    · intro p hp
      obtain rfl := List.mem_singleton.mp hp
      intro h
      cases h
  · rename_i c
    change ∀ g ∈ [c.gather, c.ram], g.Fits e
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact ⟨trace_fits c, ram_fits c mem⟩
  · rename_i c
    change ∀ g ∈ [c.gather, c.ram], g.Fits e
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact ⟨trace_fits c, ram_fits c mem⟩
  · rename_i a b
    change ∀ g ∈ [a.gather, a.ram, b.gather, b.ram], g.Fits e
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact ⟨trace_fits a, ram_fits a mem, trace_fits b, ram_fits b mem⟩

private theorem nonempty_of_prefix (gs : List (RoutedGather bundle))
    (out : ConfiguredOutput domain exit gs) (slot : VirtualOutput domain exit)
    (h : Join.prefixOf gs out = some slot) : gs ≠ [] := by
  rintro rfl
  cases h

private theorem prefix_sum {families : Join.Families}
    (r : Join.Registered bundle domain.logT families)
    (routing : Router.Slots.NativeRouting domain bundle)
    (slot : VirtualOutput domain exit) (data : bundle.Data)
    (truth : (slot, data) ∈ honestOutputLanguage routing r.gathers exit)
    (fits : ∀ g ∈ r.gathers, g.Fits exit)
    (split : (r.ofOutput slot).isSome = true) :
    Join.claimValue ((r.ofOutput slot).getD []) =
      Hosted.cubeSum (Join.joinSummand domain.logT ((r.ofOutput slot).getD []) data) := by
  obtain ⟨joined, h⟩ := Option.isSome_iff_exists.mp split
  rw [h, Option.getD_some]
  exact (Join.join_claim_iff (fun x => CharTwo.add_self_eq_zero x) r slot data h fits
    truth.2.2).mpr truth.1.2

private theorem split_sum {families : Join.Families}
    (r : Join.Registered bundle domain.logT families)
    (routing : Router.Slots.NativeRouting domain bundle)
    (out : ConfiguredOutput domain exit r.gathers) (data : bundle.Data)
    (count : Counted r.gathers out)
    (prefixTruth : ∀ slot, Join.prefixOf r.gathers out = some slot →
      (slot, data) ∈ honestOutputLanguage routing r.gathers exit)
    (empty : (r.integer.isNone && r.bigint.isNone) = true)
    (joins : r.joins = true ↔ r.gathers ≠ [])
    (owner : r.gathers ≠ [] → r.providers.HasOwner)
    (providers : ∀ provider ∈ r.joinProviders, provider.gathers ≠ [])
    (fits : ∀ g ∈ r.gathers, g.Fits exit) :
    r.splits out = true ∧ (r.joins = true →
      Join.claimValue (r.joinedOf out) =
        Hosted.cubeSum (Join.joinSummand domain.logT (r.joinedOf out) data)) := by
  unfold Join.Registered.splits Join.Registered.joinedOf
  cases hp : Join.prefixOf r.gathers out with
  | none =>
    refine ⟨empty, fun present => ?_⟩
    obtain ⟨slot, h⟩ := prefix_present r.gathers out (joins.mp present)
    rw [hp] at h
    contradiction
  | some slot =>
    have h := nonempty_of_prefix r.gathers out slot hp
    have split := Join.ofOutput_isSome r slot (count slot hp) providers (Or.inl (owner h))
    exact ⟨split, fun _ => prefix_sum r routing slot data (prefixTruth slot hp) fits split⟩

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (plan : Native oracles placement)

-- Comparing the crossing registration with its host projects the dependent slot statement.
set_option maxHeartbeats 450000 in
/-- At the actual slot output the split succeeds, and the scalar claim is the sum over
the registered trace products. The proof uses both the honest residual and the RAM field.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem slot_claims (routing : Router.Slots.NativeRouting ⟨admitted.logT⟩ oracles.bundle)
    (output : ConfiguredOutput ⟨admitted.logT⟩ plan.host.exit plan.registered.gathers)
    (data : oracles.bundle.Data)
    (honest : (output, data) ∈ configuredHonestOutputLanguage routing plan.host.exit
      plan.registered.gathers)
    (count : Counted (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
      plan.registered.gathers output) :
    (Join.slotOutput plan.registered.gathers output, data) ∈ Router.Slots.outputLanguage routing ∧
      plan.registered.splits output = true ∧
      (plan.registered.joins = true →
        Join.claimValue (plan.registered.joinedOf output) =
          Hosted.cubeSum (Join.joinSummand admitted.logT (plan.registered.joinedOf output) data)) := by
  obtain ⟨folds, prefixTruth⟩ := honest_parts (exit := plan.host.exit)
    routing plan.registered.gathers output data honest
  obtain ⟨joins, owner, providers, fits⟩ :=
    crossing_shape admitted.logT plan.load plan.store plan.loadKind plan.storeKind
  exact ⟨folds, split_sum (exit := plan.host.exit) plan.registered routing output data
    count prefixTruth rfl joins owner providers fits⟩

end BinaryJoltQed.Piop.Composition.Epoch1.Native
