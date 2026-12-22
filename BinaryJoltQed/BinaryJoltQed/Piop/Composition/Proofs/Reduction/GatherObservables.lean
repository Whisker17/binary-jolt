import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistrationPlaced

/-!
# Public observations of the crossing registration

The checked samples determine the ordered shares and the scalar provider's
source selectors. Changing the rank-to-cycle functions can change pushed
weights, but the terminal uses reported weights. The earlier provider,
including its own M pointer when present, is common to both registrations.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Verifier Verifier.Transcript Router.Cycles
open Router.Slots (TraceDomain)
open Router.Slots.Virtual (ConfiguredOutput RoutedGather jointValue)
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open VirtualOperands (PendingClaim PortExit ExitShape)

variable {bundle : OracleBundle} {frame : PlacedHeader} {logT : ℕ}

private theorem entry_values {family : Family} (sel : Selection frame family)
    (s t : Sources bundle) :
    let shares := fun cs : List (Join.CrossingGather bundle) =>
      (cs.flatMap fun c => [c.gather, c.ram]).map (·.value)
    shares (sel.entry s).toList = shares (sel.entry t).toList := by
  intro shares
  unfold Selection.entry
  cases sel.sample with
  | none => rfl
  | some x =>
    change [(x.gather s).gather.value, (x.gather s).ram.value] =
      [(x.gather t).gather.value, (x.gather t).ram.value]
    exact congrArg₂ (fun a b : F128 => [a, b]) ((x.shares s).1.trans (x.shares t).1.symm)
      ((x.shares s).2.1.trans (x.shares t).2.1.symm)

private theorem gather_values (e : Earlier frame bundle logT) (xs : Selections frame)
    (s t : Sources bundle) :
    (register e s xs).gathers.map (·.value) = (register e t xs).gathers.map (·.value) := by
  rw [gather_order s e xs, gather_order t e xs, List.map_append, List.map_append]
  refine congrArg (fun tail : List F128 =>
    (e.provider.toList.flatMap Join.Provider.gathers).map (·.value) ++ tail) ?_
  unfold Join.Registered.crossings
  rw [List.flatMap_append, List.flatMap_append, List.map_append, List.map_append]
  exact congrArg₂ List.append (entry_values xs.load s t) (entry_values xs.store s t)

-- The scalar part consumes at most two coefficients. A lone store
-- uses position zero and the store selector.
private theorem scalar_checks (e : Earlier frame bundle logT) (xs : Selections frame)
    (s t : Sources bundle) :
    let check := fun p : Join.Provider bundle logT => (p.outputCount, p.terminal)
    (register e s xs).scalar.map check = (register e t xs).scalar.map check := by
  intro check
  change (Join.crossingScalar (xs.load.entry s) (xs.store.entry s)).map check =
    (Join.crossingScalar (xs.load.entry t) (xs.store.entry t)).map check
  unfold Selection.entry
  cases xs.load.sample <;> cases xs.store.sample
  · rfl
  all_goals
    refine congrArg some ?_
    refine Prod.ext rfl ?_
    funext part native outputs
    rcases part with ⟨bit, _ | ⟨a, _ | ⟨b, rest⟩⟩, residual⟩ <;> rfl

private theorem bind_projection {α β γ : Type} {x : Option α} {f g : α → Option β}
    {observe : β → γ} (same : ∀ a, (f a).map observe = (g a).map observe) :
    (x.bind f).map observe = (x.bind g).map observe := by
  cases x with
  | none => rfl
  | some a => exact same a

private theorem scalar_suffix {α : Type} (observe : Join.Provider bundle logT → α)
    (a b : Option (Join.Provider bundle logT)) (same : a.map observe = b.map observe)
    (part : Option (VirtualOperands.Part F128)) (earlier : Join.Joined bundle logT) :
    let project := fun js : Join.Joined bundle logT => js.map fun x => (observe x.1, x.2)
    ((Join.Registered.pairPart a part).bind fun c => some (earlier ++ c)).map project =
      ((Join.Registered.pairPart b part).bind fun c => some (earlier ++ c)).map project := by
  intro project
  cases a with
  | none =>
    cases b with
    | none => rfl
    | some _ => cases same
  | some p =>
    cases b with
    | none => cases same
    | some q =>
      cases part with
      | none => rfl
      | some u =>
        have h : observe p = observe q := Option.some.inj same
        change some (project (earlier ++ [(p, u)])) = some (project (earlier ++ [(q, u)]))
        simp only [project, List.map_append, List.map_singleton, h]

private theorem split_projection (e : Earlier frame bundle logT) (xs : Selections frame)
    (s t : Sources bundle) (counts : (register e s xs).providers = (register e t xs).providers)
    (pending : PendingClaim F128) (ports : PortExit F128) :
    let project := fun js : Join.Joined bundle logT =>
      js.map fun x => ((x.1.outputCount, x.1.terminal), x.2)
    ((register e s xs).split pending ports).map project =
      ((register e t xs).split pending ports).map project := by
  intro project
  unfold Join.Registered.split
  rw [counts]
  refine bind_projection ?_
  intro parts
  simp only [Join.Registered.join, Option.bind_eq_bind, Option.pure_def]
  refine bind_projection ?_
  intro m
  have shared : (register e s xs).products = (register e t xs).products := rfl
  rw [shared]
  by_cases len : (register e t xs).products.length = parts.products.length
  · simp only [ite_eq_left len, Option.bind_some]
    refine bind_projection ?_
    intro bigint
    exact scalar_suffix (fun p : Join.Provider bundle logT => (p.outputCount, p.terminal))
      (register e s xs).scalar (register e t xs).scalar (scalar_checks e xs s t)
      parts.scalar (m ++ (register e t xs).products.zip parts.products ++ bigint)
  · simp [len]

private theorem joined_checks (l r : Join.Joined bundle logT)
    (same : (l.map fun x => ((x.1.outputCount, x.1.terminal), x.2)) =
      r.map fun x => ((x.1.outputCount, x.1.terminal), x.2)) :
    l.map Prod.snd = r.map Prod.snd ∧ Join.claimValue l = Join.claimValue r ∧
      Join.outputCount l = Join.outputCount r ∧
      ∀ native outputs, Join.terminalFrom native l outputs = Join.terminalFrom native r outputs := by
  induction l generalizing r with
  | nil =>
    cases r with
    | nil => exact ⟨rfl, rfl, rfl, fun _ _ => rfl⟩
    | cons _ _ => cases same
  | cons x xs ih =>
    cases r with
    | nil => cases same
    | cons y ys =>
      obtain ⟨head, tail⟩ := List.cons.inj same
      obtain ⟨checks, part⟩ := Prod.mk.inj head
      obtain ⟨count, terminal⟩ := Prod.mk.inj checks
      obtain ⟨parts, claim, size, rest⟩ := ih ys tail
      refine ⟨congrArg₂ List.cons part parts, ?_, ?_, ?_⟩
      · simp only [Join.claimValue, List.map_cons, List.sum_cons] at claim ⊢
        rw [part, claim]
      · simp only [Join.outputCount, List.map_cons, List.sum_cons] at size ⊢
        rw [count, size]
      · intro native outputs
        simp only [Join.terminalFrom, count, terminal, part, rest]

private theorem slot_cases (gs hs : List (RoutedGather bundle)) (lengths : gs.length = hs.length)
    (domain : TraceDomain) (exit : ExitShape) :
    Router.Slots.Virtual.configuredProtocolSpec exit gs =
      Router.Slots.Virtual.configuredProtocolSpec exit hs ∧
    ∃ same : ConfiguredOutput domain exit gs = ConfiguredOutput domain exit hs,
      ∀ out : ConfiguredOutput domain exit gs,
        Join.slotOutput gs out = Join.slotOutput hs (cast same out) ∧
        Join.prefixOf gs out = Join.prefixOf hs (cast same out) := by
  cases gs <;> cases hs
  · exact ⟨rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩
  · cases lengths
  · cases lengths
  · exact ⟨rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩

private theorem optional_checks (a b : Option (Join.Joined bundle logT)) :
    let project := fun js : Join.Joined bundle logT =>
      js.map fun z => ((z.1.outputCount, z.1.terminal), z.2)
    a.map project = b.map project →
      let x := a.getD []
      let y := b.getD []
      a.isSome = b.isSome ∧ x.map Prod.snd = y.map Prod.snd ∧
        Join.claimValue x = Join.claimValue y ∧ Join.outputCount x = Join.outputCount y ∧
        ∀ native outputs, Join.terminalFrom native x outputs = Join.terminalFrom native y outputs := by
  intro project eq
  cases a <;> cases b
  · exact ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl⟩
  · cases eq
  · cases eq
  · rename_i l r
    have projected : project l = project r := Option.some.inj eq
    exact ⟨rfl, joined_checks l r projected⟩

private theorem output_checks (e : Earlier frame bundle logT) (xs : Selections frame)
    (s t : Sources bundle) (counts : (register e s xs).providers = (register e t xs).providers)
    {domain : TraceDomain} {exit : ExitShape}
    (a : ConfiguredOutput domain exit (register e s xs).gathers)
    (b : ConfiguredOutput domain exit (register e t xs).gathers)
    (same : Join.prefixOf (register e s xs).gathers a = Join.prefixOf (register e t xs).gathers b) :
    let l := register e s xs
    let r := register e t xs
    let x := l.joinedOf a
    let y := r.joinedOf b
    l.splits a = r.splits b ∧ x.map Prod.snd = y.map Prod.snd ∧
      Join.claimValue x = Join.claimValue y ∧ Join.outputCount x = Join.outputCount y ∧
      ∀ native outputs, Join.terminalFrom native x outputs = Join.terminalFrom native y outputs := by
  intro l r x y
  change Join.prefixOf l.gathers a = Join.prefixOf r.gathers b at same
  unfold x y Join.Registered.splits Join.Registered.joinedOf
  rw [same]
  cases Join.prefixOf r.gathers b with
  | none => exact ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl⟩
  | some slot =>
    exact optional_checks (l.ofOutput slot) (r.ofOutput slot)
      (split_projection e xs s t counts slot.pending slot.portExit)

set_option maxHeartbeats 600000 in
private theorem provider_fields (e : Earlier frame bundle logT) (xs : Selections frame)
    (s t : Sources bundle) :
    let l := register e s xs
    let r := register e t xs
    let fields := fun p : Join.Provider bundle logT =>
      (p.kind, p.gathers.map (·.value), p.gathers.map (fun g => (Join.traceProducts g).length),
        p.products.length, p.readCount, p.outputCount, p.termSources,
        fun (bit : Fin 6 → F128) (native : List F128) (read : ℕ → F128) =>
          List.ofFn (p.sourceValue bit native fun i => read i.val))
    l.providers = r.providers ∧ l.joins = r.joins ∧ l.outputCount = r.outputCount ∧
      l.joinProviders.length = r.joinProviders.length ∧
      l.joinProviders.map fields = r.joinProviders.map fields ∧
      ∀ alphas, l.joinProviders.map (fun p => p.termAlphas alphas) =
        r.joinProviders.map (fun p => p.termAlphas alphas) := by
  intro l r fields
  unfold l r
  simp only [Join.Registered.providers, Join.Registered.joins, Join.Registered.outputCount,
    Join.Registered.joinProviders, Join.Registered.scalar, register, Selection.entry]
  cases xs.load.sample <;> cases xs.store.sample <;> cases e.provider <;>
    refine ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩
  all_goals
    rintro (_ | ⟨a, _ | ⟨b, rest⟩⟩) <;> rfl

set_option maxHeartbeats 600000 in
/-- For fixed earlier claims and checked samples the verifier sees the same
registration at any two crossing routes. The identification of slot statements
is by the empty/nonempty branch alone. It preserves failed splits as well as
the joined parts and the terminal on arbitrary reported fields. -/
theorem register_observables {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted)
    (e : Earlier p.frame bundle admitted.logT) (xs : Selections p.frame)
    (ρ σ : Family → ℕ → ℕ) :
    let l := register e (Placed.fixed p prog ρ) xs
    let r := register e (Placed.fixed p prog σ) xs
    let fields := fun provider : Join.Provider bundle admitted.logT =>
      (provider.kind, provider.gathers.map (·.value),
        provider.gathers.map (fun g => (Join.traceProducts g).length),
        provider.products.length, provider.readCount, provider.outputCount, provider.termSources,
        fun (bit : Fin 6 → F128) (native : List F128) (read : ℕ → F128) =>
          List.ofFn (provider.sourceValue bit native fun i => read i.val))
    l.gathers.map (·.value) = r.gathers.map (·.value) ∧
    l.crossings.map (·.family) = r.crossings.map (·.family) ∧
    l.crossings.length = r.crossings.length ∧
    l.gathers.length = r.gathers.length ∧
    (l.gathers = [] ↔ r.gathers = []) ∧
    jointValue l.gathers = jointValue r.gathers ∧
    l.providers = r.providers ∧ l.joins = r.joins ∧ l.outputCount = r.outputCount ∧
    l.joinProviders.length = r.joinProviders.length ∧
    l.joinProviders.map fields = r.joinProviders.map fields ∧
    (∀ alphas, l.joinProviders.map (fun q => q.termAlphas alphas) =
      r.joinProviders.map (fun q => q.termAlphas alphas)) ∧
    (∀ (pending : PendingClaim F128) (ports : PortExit F128),
      l.providers.split pending ports = r.providers.split pending ports) ∧
    ∀ (domain : TraceDomain) (exit : ExitShape),
      Router.Slots.Virtual.configuredProtocolSpec exit l.gathers =
        Router.Slots.Virtual.configuredProtocolSpec exit r.gathers ∧
      ∃ same : ConfiguredOutput domain exit l.gathers = ConfiguredOutput domain exit r.gathers,
        ∀ out : ConfiguredOutput domain exit l.gathers,
          let other := cast same out
          let x := l.joinedOf out
          let y := r.joinedOf other
          Join.slotOutput l.gathers out = Join.slotOutput r.gathers other ∧
          Join.prefixOf l.gathers out = Join.prefixOf r.gathers other ∧
          l.splits out = r.splits other ∧ x.map Prod.snd = y.map Prod.snd ∧
          Join.claimValue x = Join.claimValue y ∧ Join.outputCount x = Join.outputCount y ∧
          ∀ native outputs, Join.terminalFrom native x outputs =
            Join.terminalFrom native y outputs := by
  intro l r fields
  let s := Placed.fixed p prog ρ
  let t := Placed.fixed p prog σ
  have values : l.gathers.map (·.value) = r.gathers.map (·.value) := gather_values e xs s t
  have order : l.crossings.map (·.family) = r.crossings.map (·.family) :=
    (layout e s xs).1.trans (layout e t xs).1.symm
  have lengths : l.gathers.length = r.gathers.length := by
    simpa only [List.length_map] using congrArg List.length values
  obtain ⟨counts, joins, size, number, publicFields, coefficients⟩ := provider_fields e xs s t
  refine ⟨values, order, ?_, lengths, ?_, ?_, counts, joins, size, number, publicFields,
    coefficients, ?_, ?_⟩
  · simpa only [List.length_map] using congrArg List.length order
  · simp only [← List.length_eq_zero_iff, lengths]
  · unfold jointValue
    rw [values]
  · intro pending ports
    exact congrArg (fun providers : VirtualOperands.Providers => providers.split pending ports) counts
  · intro domain exit
    obtain ⟨spec, same, keep⟩ := slot_cases l.gathers r.gathers lengths domain exit
    refine ⟨spec, same, ?_⟩
    intro out other x y
    obtain ⟨native, pending⟩ := keep out
    exact ⟨native, pending, output_checks e xs s t counts (domain := domain) (exit := exit)
      out other pending⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
