import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Join

/-!
# Live crossing weights in the slot and cycle batches

A trace gather pushes only the live prefix. Its two RAM lanes stay on records.
We compare the ordered contributions at one datum, keeping the earlier provider,
the checked messages and all coefficients fixed. The decoded route interprets the
witness at that datum and supplies no input to the verifier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open Integer (multilinearAt)
open Integer.Bridge (wordBits)
open VirtualOperands (Weight pair)
open Router.Slots.Virtual (RoutedGather VirtualOutput bitPolynomial jointPolynomial jointSummand)
open private Placed.push_live from BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting
open private Join.registered_products Join.joined_products from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.Join

variable {bundle : OracleBundle} {frame : PlacedHeader} {logT : ℕ} {α : Type}

private theorem crossing_map (first : Earlier frame bundle logT) (s t : Sources bundle)
    (xs : Selections frame) (f : Join.CrossingGather bundle → α)
    (same : ∀ (family : Family) (x : Sample frame family), f (x.gather s) = f (x.gather t)) :
    (register first s xs).crossings.map f = (register first t xs).crossings.map f := by
  have entry {family : Family} (sel : Selection frame family) :
      (sel.entry s).toList.map f = (sel.entry t).toList.map f := by
    unfold Selection.entry
    cases sel.sample with
    | none => rfl
    | some x => exact congrArg (fun a => [a]) (same family x)
  change ((xs.load.entry s).toList ++ (xs.store.entry s).toList).map f =
    ((xs.load.entry t).toList ++ (xs.store.entry t).toList).map f
  rw [List.map_append, List.map_append, entry xs.load, entry xs.store]

private theorem gather_map (first : Earlier frame bundle logT) (s t : Sources bundle)
    (xs : Selections frame) (f : RoutedGather bundle → α)
    (same : ∀ (family : Family) (x : Sample frame family),
      f (x.gather s).gather = f (x.gather t).gather ∧ f (x.gather s).ram = f (x.gather t).ram) :
    (register first s xs).gathers.map f = (register first t xs).gathers.map f := by
  rw [gather_order, gather_order, List.map_append, List.map_append]
  refine congrArg (fun ys => (first.provider.toList.flatMap Join.Provider.gathers).map f ++ ys) ?_
  rw [List.map_flatMap, List.map_flatMap, List.flatMap_def, List.flatMap_def]
  refine congrArg List.flatten (crossing_map first s t xs (fun c => [f c.gather, f c.ram]) ?_)
  intro family x
  obtain ⟨trace, ram⟩ := same family x
  exact congrArg₂ (fun a b : α => [a, b]) trace ram

variable {families : Join.Families}

/-- The scalar block follows all earlier providers and has no trailing reads. -/
private theorem output_blocks (r : Join.Registered bundle logT families)
    (data : bundle.Data) (bit : Fin wordBits → F128) (point : Fin logT → F128) :
    r.honestOutputs data bit point =
      ((r.integer.toList ++ r.products ++ r.bigint.toList).flatMap fun p =>
        p.honestOutputs data bit point) ++
      r.crossings.map fun c => multilinearAt point (Join.atBit logT bit (c.table.push c.weight)) := by
  rw [Join.Registered.honestOutputs, Join.Registered.joinProviders, List.flatMap_append]
  unfold Join.Registered.crossings Join.Registered.scalar
  cases r.load <;> cases r.store <;> rfl

private theorem trace_blocks (r : Join.Registered bundle logT families)
    (data : bundle.Data) (f : Weight F128 → Weight F128 → α) :
    ((r.gathers.flatMap Join.traceProducts).map fun p => f (p.table.push p.weight) (p.source data)) =
      (((r.integer.toList ++ r.products ++ r.bigint.toList).flatMap Join.Provider.products).map
        fun p => f (p.table.push p.weight) (p.source data)) ++
      r.crossings.map fun c => f (c.table.push c.weight) (c.source data) := by
  rw [Join.registered_products, Join.Registered.joinProviders, List.flatMap_append, List.map_append]
  unfold Join.Registered.crossings Join.Registered.scalar
  cases r.load <;> cases r.store <;> rfl

/-- A common slot output supplies the same repeated coefficient and bit point
to every trace term, even when the coefficient is zero. -/
private theorem split_terms {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (r : Join.Registered bundle logT families) (output : VirtualOutput domain exit)
    {joined : Join.Joined bundle logT} (split : r.ofOutput output = some joined)
    (data : bundle.Data)
    (f : F128 → (Fin wordBits → F128) → Weight F128 → Weight F128 → α) :
    ((Join.joinTerms joined).map fun term => f term.alpha term.bitPoint
      (term.product.table.push term.product.weight) (term.product.source data)) =
    ((r.gathers.flatMap Join.traceProducts).map fun p =>
      f output.alpha output.prefixPoint (p.table.push p.weight) (p.source data)) := by
  rw [← Join.joined_products r output.pending output.portExit split, List.map_map]
  refine List.map_congr_left ?_
  intro term ht
  obtain ⟨part, hp, ht⟩ := List.mem_flatMap.mp ht
  obtain ⟨⟨g, a⟩, hga, ht⟩ := List.mem_flatMap.mp ht
  obtain ⟨p, _, rfl⟩ := List.mem_map.mp ht
  obtain ⟨_, sub, bit⟩ := Join.split_parts r output.pending output.portExit split part hp
  have ha : a = output.alpha := List.eq_of_mem_replicate (sub a (List.of_mem_zip hga).2)
  simp only [ha, bit, Function.comp_def, VirtualOutput.pending]

private theorem split_outputs {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (r : Join.Registered bundle logT families) (output : VirtualOutput domain exit)
    {joined : Join.Joined bundle logT} (split : r.ofOutput output = some joined)
    (data : bundle.Data) (point : Fin logT → F128) :
    Join.honestOutputs joined data point = r.honestOutputs data output.prefixPoint point := by
  rw [Join.honestOutputs, Join.Registered.honestOutputs,
    ← Join.split_providers r output.pending output.portExit split, List.flatMap_map]
  refine List.flatMap_congr ?_
  intro part hp
  exact congrArg (fun bit => part.1.honestOutputs data bit point)
    (Join.split_parts r output.pending output.portExit split part hp).2.2

private theorem ofFn_congr {β : Type} (assemble : (n : ℕ) → (Fin n → α) → β)
    {m n : ℕ} (x : Fin m → α) (y : Fin n → α) (same : List.ofFn x = List.ofFn y) :
    assemble m x = assemble n y := by
  have length : m = n := by simpa only [List.length_ofFn] using congrArg List.length same
  subst n
  rw [List.ofFn_injective same]

variable {admitted : Admitted}

/-- Equal ordered factor tables give the same sum of products after fixing any
initial segment of the cycle coordinates. The leading zero product is common. -/
private theorem cycle_polys (a b : Join.Registered bundle admitted.logT families)
    (data : bundle.Data)
    (tables : ∀ f : Weight F128 → Weight F128 →
        Fin 3 → (Fin admitted.logT → Fin 2) → F128,
      ((a.gathers.flatMap Join.traceProducts).map fun p => f (p.table.push p.weight) (p.source data)) =
      ((b.gathers.flatMap Join.traceProducts).map fun p => f (p.table.push p.weight) (p.source data)))
    {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (output : VirtualOutput domain exit) {left right : Join.Joined bundle admitted.logT}
    (hl : a.ofOutput output = some left) (hr : b.ofOutput output = some right)
    {n : ℕ} (fixed : FixedCycleCoordinates admitted n) :
    (Join.joinCycleMember admitted left).poly fixed data =
      (Join.joinCycleMember admitted right).poly fixed data := by
  let factors : F128 → (Fin wordBits → F128) → Weight F128 → Weight F128 →
      Fin 3 → (Fin admitted.logT → Fin 2) → F128 := fun coeff bit w s =>
    ![fun _ => coeff,
      fun vertex => Join.atBit admitted.logT bit w (finFunctionFinEquiv vertex),
      fun vertex => Join.atBit admitted.logT bit s (finFunctionFinEquiv vertex)]
  let block := fun term : Join.JoinTerm bundle => factors term.alpha term.bitPoint
    (term.product.table.push term.product.weight) (term.product.source data)
  have same : (Join.joinTerms left).map block = (Join.joinTerms right).map block :=
    (split_terms a output hl data factors).trans
      ((tables (factors output.alpha output.prefixPoint)).trans
        (split_terms b output hr data factors).symm)
  let combine := fun (count : ℕ) (rows : Fin count → Fin 3 → (Fin admitted.logT → Fin 2) → F128) =>
    Memory.Read.productSumPolynomial (count := admitted.logT) (remaining := n) fixed count
      (Fin.cons (fun _ _ => 0) rows)
  refine ofFn_congr combine (block ∘ (Join.joinTerms left).get)
    (block ∘ (Join.joinTerms right).get) ?_
  rw [← List.map_ofFn, ← List.map_ofFn, List.ofFn_get, List.ofFn_get, same]

/-- At a fixed datum, live agreement preserves every pushed weight and the
ordered residuals, including the shares of arbitrary checked messages. The
honest output comparison holds at every pair of points. The two joins need
only come from splitting the same slot output.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem realize_live {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted)
    (first : Earlier p.frame bundle admitted.logT) (xs : Selections p.frame)
    (route : Family → ℕ → ℕ) (data : bundle.Data)
    (live : ∀ family, ∀ i < (p.frame.census family).live,
      route family i = ((Placed.table p data family).row i).cycle) :
    let s := Placed.fixed p prog route
    let t := Placed.sources p prog data
    let a := register first s xs
    let b := register first t xs
    (∀ (family : Family) (x : Sample p.frame family) (w : Weight F128),
      (x.gather s).table.push w = (x.gather t).table.push w) ∧
    jointPolynomial admitted.logT a.gathers data = jointPolynomial admitted.logT b.gathers data ∧
    (a.gathers.map fun g => g.residual admitted.logT data) =
      (b.gathers.map fun g => g.residual admitted.logT data) ∧
    (∀ bit point, a.honestOutputs data bit point = b.honestOutputs data bit point) ∧
    (∀ {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
        (output : VirtualOutput domain exit) (left right : Join.Joined bundle admitted.logT),
      a.ofOutput output = some left → b.ofOutput output = some right →
      (∀ point, Join.honestOutputs left data point = Join.honestOutputs right data point) ∧
      (∀ {n : ℕ} (fixed : FixedCycleCoordinates admitted n),
        (Join.joinCycleMember admitted left).poly fixed data =
          (Join.joinCycleMember admitted right).poly fixed data)) := by
  intro s t a b
  have push (family : Family) (x : Sample p.frame family) (w : Weight F128) :
      (x.gather s).table.push w = (x.gather t).table.push w :=
    Placed.push_live (x.gather s).table (x.gather t).table rfl (live family) w
  have weighted (family : Family) (x : Sample p.frame family) :
      (x.gather s).table.push (x.gather s).weight = (x.gather t).table.push (x.gather t).weight :=
    push family x (x.gather s).weight
  have maps {β : Type} (f : Weight F128 → Weight F128 → β) :
      (a.crossings.map fun c => f (c.table.push c.weight) (c.source data)) =
      (b.crossings.map fun c => f (c.table.push c.weight) (c.source data)) :=
    crossing_map first s t xs (fun c => f (c.table.push c.weight) (c.source data))
      fun family x => congrArg (fun w => f w ((x.gather s).source data)) (weighted family x)
  have honest (bit : Fin wordBits → F128) (point : Fin admitted.logT → F128) :
      a.honestOutputs data bit point = b.honestOutputs data bit point := by
    rw [output_blocks a data bit point, output_blocks b data bit point]
    exact congrArg (fun ys =>
      ((a.integer.toList ++ a.products ++ a.bigint.toList).flatMap fun provider =>
        provider.honestOutputs data bit point) ++ ys)
      (maps fun w _ => multilinearAt point (Join.atBit admitted.logT bit w))
  refine ⟨push, ?_, ?_, honest, ?_⟩
  · have polys : (a.gathers.map fun g => g.polynomial admitted.logT data) =
        (b.gathers.map fun g => g.polynomial admitted.logT data) := by
      apply gather_map first s t xs (fun g => g.polynomial admitted.logT data)
      intro family x
      exact ⟨congrArg (fun w => [bitPolynomial admitted.logT w ((x.gather s).source data)].sum)
        (weighted family x), rfl⟩
    unfold jointPolynomial jointSummand
    rw [polys]
  · apply gather_map first s t xs (fun g => g.residual admitted.logT data)
    intro family x
    exact ⟨congrArg (fun w =>
      [pair admitted.logT w ((x.gather s).source data)].sum - (x.gather s).value)
      (weighted family x), rfl⟩
  · intro domain exit output left right hl hr
    refine ⟨fun point => ?_, ?_⟩
    · exact (split_outputs a output hl data point).trans
        ((honest output.prefixPoint point).trans (split_outputs b output hr data point).symm)
    intro n fixed
    refine cycle_polys (admitted := admitted) a b data ?_ output hl hr fixed
    intro f
    rw [trace_blocks a data f, trace_blocks b data f]
    exact congrArg (fun ys =>
      (((a.integer.toList ++ a.products ++ a.bigint.toList).flatMap Join.Provider.products).map
        fun product => f (product.table.push product.weight) (product.source data)) ++ ys) (maps f)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
