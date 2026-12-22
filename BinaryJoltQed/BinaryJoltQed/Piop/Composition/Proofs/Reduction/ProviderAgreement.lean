import BinaryJoltQed.Piop.Composition.Defs.Reduction.Native
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Join

/-!
# Native sources of the selected crossing gathers

The scalar provider uses the word-bit coordinates of the pending part and the
cycle point of the native opening. A store reads the old destination. A load
adds the native increment. Both sources come from the original trace, even
when a reserved table has no live records. The pointer affects the pushed
weight but does not enter the source table.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Integer (multilinearAt)
open Reduce.Cycles (TableView)
open Reduce.Ports (wordLift wordLift_xor)
open Router.Slots.Virtual (ConfiguredOutput RoutedGather VirtualOutput)
open CrossingRegistration
open private bridge_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private destination_lift increment_lift from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Links

namespace CrossingRegistration.Placed

variable {a : Admitted} {B : OracleBundle} {view : TableView a B}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (route : Straddle.Family → ℕ → ℕ) (data : B.Data)
    (b : Fin 6 → F128) (x : Fin a.logT → F128)

private theorem source_word (family : Straddle.Family) (j : Fin (2 ^ a.logT)) :
    Join.atBit a.logT b ((fixed p prog route).trace data family.valueSource) j =
      wordLift b (Straddle.cycleValueWord family (cycle p prog data j.val)) := by
  have word : (fixed p prog route).trace data family.valueSource j.val =
      Straddle.wordBits (F := F128) (Straddle.cycleValueWord family (cycle p prog data j.val)) := by
    cases family <;> rfl
  unfold Join.atBit
  simp only [word]
  exact bridge_mle b (fun i =>
    Straddle.wordBits (Straddle.cycleValueWord family (cycle p prog data j.val)) i.val)

private theorem pre_value (j : Fin (2 ^ a.logT)) :
    wordLift b (cycle p prog data j.val).rdPre =
      cycleFactor a (Tables.rdPre a.widths (fieldTable (trace p data)) prog.pub) b j := by
  rw [cycle, dite_eq_left j.isLt]
  exact (destination_lift prog (trace p data) [] j b).symm

private theorem increment_value (j : Fin (2 ^ a.logT)) :
    wordLift b (cycle p prog data j.val).inc =
      cycleFactor a (Tables.incTable (fieldTable (trace p data))) b j := by
  rw [cycle, dite_eq_left j.isLt]
  exact (increment_lift (admitted := a) (trace p data) j b).symm

/-- The store trace source uses Rd before the write, independently of Inc. -/
theorem store_source :
    multilinearAt x (Join.atBit a.logT b ((fixed p prog route).trace data .rdPreValue)) =
      tableAt a (Tables.rdPre a.widths (fieldTable (trace p data)) prog.pub) b x := by
  rw [bridge_mle, tableAt]
  apply congrArg (EvalContext.mleAt x)
  funext j
  exact (source_word p prog route data b .store j).trans (pre_value p prog data b j)

/-- The load reads the XOR word. Its lift is the sum of two native openings
at exactly the same bit and cycle points. -/
theorem load_source :
    multilinearAt x (Join.atBit a.logT b ((fixed p prog route).trace data .rdOut)) =
      tableAt a (Tables.rdPre a.widths (fieldTable (trace p data)) prog.pub) b x +
        tableAt a (Tables.incTable (fieldTable (trace p data))) b x := by
  rw [bridge_mle]
  unfold tableAt EvalContext.mleAt
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← mul_add]
  apply congrArg (_ * ·)
  refine (source_word p prog route data b .load j).trans ?_
  rw [Straddle.cycleValueWord, wordLift_xor, pre_value, increment_value]

end CrossingRegistration.Placed

namespace Native

variable {B : OracleBundle} {logT : ℕ}

private theorem store_cell {advice load store : Bool} (v : CycleValues advice load store) :
    Join.crossingSource v.expanded false = v.base.rdPre := by
  cases advice <;> cases load <;> cases store <;> rfl

private theorem load_cell {advice load store : Bool} (v : CycleValues advice load store)
    (present : load = true) :
    Join.crossingSource v.expanded true = v.base.rdPre + v.increment present := by
  subst load
  cases advice <;> cases store <;> rfl

/-- A store alone has index zero. With both families the load precedes it.
The scalar read plan has no trailing columns, so the provider uses the native
increment for the load.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::straddle`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
private theorem scalar_term (lo st : Option (Join.CrossingGather B))
    (data : B.Data) (b : Fin 6 → F128) (x : Fin logT → F128) (native : List F128) :
    let provider := Join.crossingProvider (logT := logT) lo st
    ∀ i : Fin provider.products.length,
      let source := (provider.products.get i).source
      let value := provider.sourceValue b native (provider.reads data b x) i
      (∃ c ∈ lo, source = c.source ∧ value = Join.crossingSource native true) ∨
      (∃ c ∈ st, source = c.source ∧ value = Join.crossingSource native false) := by
  cases lo <;> cases st
  · intro provider i
    exact Fin.elim0 i
  · rename_i store
    intro provider i
    change Fin 1 at i
    fin_cases i
    exact .inr ⟨store, rfl, rfl, rfl⟩
  · rename_i load
    intro provider i
    change Fin 1 at i
    fin_cases i
    exact .inl ⟨load, rfl, rfl, rfl⟩
  · rename_i load store
    intro provider i
    change Fin 2 at i
    fin_cases i
    · exact .inl ⟨load, rfl, rfl, rfl⟩
    · exact .inr ⟨store, rfl, rfl, rfl⟩

private theorem prefix_bits {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (gs : List (RoutedGather B)) (out : ConfiguredOutput domain exit gs)
    (slot : VirtualOutput domain exit) (present : Join.prefixOf gs out = some slot) :
    slot.pending.bitPoint = EvalContext.slice (Join.slotOutput gs out).claims.slotPoint 0 6 := by
  cases gs with
  | nil => simp [Join.prefixOf] at present
  | cons g gs =>
    simp only [Join.prefixOf, Option.some.injEq] at present
    subst slot
    funext i
    rw [EvalContext.slice, Nat.zero_add, EvalContext.coord,
      dite_eq_left (show i.val < 17 from i.isLt.trans_le (by decide))]
    rfl

/-- Membership itself recovers the successful split and its bit coordinates.
An absent prefix or a failed split contributes no pair. -/
private theorem joined_part {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    {families : Join.Families} (r : Join.Registered B logT families)
    (out : ConfiguredOutput domain exit r.gathers)
    (pair : Join.Provider B logT × VirtualOperands.Part F128) (mem : pair ∈ r.joinedOf out) :
    pair.1 ∈ r.joinProviders ∧
      pair.2.bitPoint = EvalContext.slice (Join.slotOutput r.gathers out).claims.slotPoint 0 6 := by
  unfold Join.Registered.joinedOf at mem
  cases hp : Join.prefixOf r.gathers out with
  | none => simp [hp] at mem
  | some slot =>
    cases hs : r.ofOutput slot with
    | none => simp [hp, hs] at mem
    | some parts =>
      simp only [hp, hs, Option.getD_some] at mem
      constructor
      · rw [← Join.split_providers r slot.pending slot.portExit hs]
        exact List.mem_map_of_mem mem
      · exact (Join.split_parts r slot.pending slot.portExit hs pair mem).2.2.trans
          (prefix_bits r.gathers out slot hp)

private theorem scalar_only (lo st : Option (Join.CrossingGather B))
    (provider : Join.Provider B logT) (mem : provider ∈ (Join.crossingScalar lo st).toList) :
    provider = Join.crossingProvider lo st := by
  cases lo <;> cases st <;>
    simp only [Join.crossingScalar, Option.toList_none, Option.toList_some] at mem
  · exact False.elim (List.not_mem_nil mem)
  all_goals exact List.mem_singleton.mp mem

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {view : TableView a oracles.bundle} {placed : Placement view}
    (plan : Native oracles placed) (route : Straddle.Family → ℕ → ℕ)

private theorem scalar_agrees
    (sources : ∀ c ∈ plan.registered.crossings, ∀ d,
      c.source d = (Placed.fixed placed plan.program route).trace d c.family.valueSource)
    (input : Input a) (point : Fin a.logT → F128) (data : oracles.bundle.Data) :
    (Join.crossingProvider (logT := a.logT) plan.load plan.store).SourcesAgree data
      (EvalContext.slice input.slotPoint 0 6) point (plan.opening input point data).cells.expanded := by
  let b := EvalContext.slice input.slotPoint 0 6
  let v := (plan.opening input point data).cells
  intro term
  rcases scalar_term plan.load plan.store data b point v.expanded term with
    ⟨c, member, source, value⟩ | ⟨c, member, source, value⟩
  · have present : (plan.load.map (·.table.logRecords)).isSome = true := by
      simp [Option.mem_def.mp member]
    have registered : c ∈ plan.registered.crossings :=
      List.mem_append_left plan.store.toList (Option.mem_toList.mpr member)
    rw [value, source, sources c registered data, plan.loadKind c member,
      load_cell v present]
    exact (Placed.load_source placed plan.program route data b point).symm
  · have registered : c ∈ plan.registered.crossings :=
      List.mem_append_right plan.load.toList (Option.mem_toList.mpr member)
    rw [value, source, sources c registered data, plan.storeKind c member,
      store_cell v]
    exact (Placed.store_source placed plan.program route data b point).symm

/-- The only construction detail needed beyond the native plan is where its
crossings read their trace words. The split determines the part's bit point
even for statements outside the honest slot output language. -/
theorem sources_agree
    (sources : ∀ c ∈ plan.registered.crossings, ∀ d,
      c.source d = (Placed.fixed placed plan.program route).trace d c.family.valueSource) :
    plan.host.SourcesAgree := by
  intro linked point opening data truth pair mem
  change opening = plan.opening (plan.input linked.statement) point data at truth
  subst opening
  obtain ⟨provider, bits⟩ := joined_part (domain := ⟨a.logT⟩) (exit := plan.host.exit)
    plan.registered linked.statement pair mem
  have scalar := scalar_only plan.load plan.store pair.1 provider
  rw [scalar, bits]
  exact plan.scalar_agrees route sources (plan.input linked.statement) point data

end Native

namespace CrossingRegistration

open private Placed.entry_sample from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes

/-- Provider agreement for the crossing-only host of the actual selected
samples. No validity condition on the pointer, live rows or messages is used
beyond the selection itself.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem selected_sources_agree {a : Admitted} {oracles : ConfiguredOracles a}
    {view : TableView a oracles.bundle} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a)
    (configuration : prog.configuration = placed.frame.registration.configuration)
    (scope : prog.configuration.InScope = true)
    (absent : placed.frame.placement.integer.isSome = false)
    (route : Straddle.Family → ℕ → ℕ) (samples : Selections placed.frame) :
    let src := Placed.fixed placed prog route
    let first := noM (oracles := oracles) placed absent
    let plan : Native oracles placed :=
      { program := prog
        configuration := configuration
        scope := scope
        absent := absent
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    plan.host.registered.joins = true → plan.host.SourcesAgree := by
  intro src first plan _
  apply plan.sources_agree route
  intro c member data
  change c ∈ (samples.load.entry src).toList ++ (samples.store.entry src).toList at member
  have selected : ∃ (f : Straddle.Family) (sample : Sample placed.frame f),
      c = sample.gather src := by
    rcases List.mem_append.mp member with load | store
    · exact Placed.entry_sample samples.load src load
    · exact Placed.entry_sample samples.store src store
  obtain ⟨f, sample, rfl⟩ := selected
  rfl

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
