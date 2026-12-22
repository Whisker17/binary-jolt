import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FitCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UnreservedVerifier
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WireBudget

/-!
# Compressed public prices from the cycle callback to the sheet wire

The shared coefficient receiver takes the native row. The optional family loss
stays in the replay total. Positions advance only on nonsingleton challenges,
and a rejected registration can leave the entire cycle window unused.

To use `SheetExtraction.extract_run`, it remains to prove
`(Choreo.oracleVerifier (UnreservedVerifier.remaining off route)).rbrSoundness`
on `{input | SheetExtraction.identitiesRelation input.1 input.2.2}` with
`Set.univ` as postcondition at `publicRate s`. The sheet transport here
identifies the resulting prices, without establishing that soundness premise.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CompressedBudget

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (Shape Instance)
open Integer.Bridge Ledger Ledger.Epoch1
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open CrossingRegistration.ResumeCycles (memoryTail localTail)
open Router.Slots (Errors)
open Memory.Bytecode.HostComposition (errors)
open PathBudget (Fits atNode)
open BinaryDraws (price)
open BudgetSlots (along)
open SheetExtraction (withSheetsError)
open private FitCycles.selection from BinaryJoltQed.Piop.Composition.Proofs.Reduction.FitCycles
open private CrossingRegistration.router_specs from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

local notation "replay" => AdmittedShape.replay

variable {s : Shape} (i : Instance s) (a : Auxiliary)

def heads : List PublicRows.Row := cycleRows (checkedCycleEvents (replay i a))

def nodes : List Ledger.Epoch1.Node :=
  (heads i a).map Prod.snd ++ TailBudget.memoryNodes i a

def slotNodes : List Ledger.Epoch1.Node :=
  (PublicRows.slotRows s).map Prod.snd ++ nodes i a

theorem compressed (off : s.placement.integer = none) :
    (RowBlocks.selected s).compressed = (PublicRows.outerRows s).map Prod.snd ++ slotNodes i a := by
  rw [TailBudget.public_cut i a off]
  simp only [TailBudget.beforeMemory, slotNodes, nodes, heads, List.map_append, List.append_assoc]

/-- Prices fixed before registration, including the optional vector after the cycle batch. -/
def cycleRate : Errors (localTail i).spec :=
  errors (p := (FitCycles.block i).spec) (q := (memoryTail i).spec)
    (price (heads i a)) (price (OpeningRows.memoryRows i a))

/-- Only the schedule is needed here. As in FitCycles.draws, a selection
inhabits the implementation type without asserting that any reply is valid
on the committed sheets. -/
theorem cycles (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (localTail i).spec) :
    Fits w (nodes i a) ∧ atNode w (nodes i a) = cycleRate i a ∧
    atNode w (nodes i a) = price (heads i a ++ OpeningRows.memoryRows i a) := by
  obtain ⟨lo⟩ := FitCycles.selection i.frame .load
  obtain ⟨st⟩ := FitCycles.selection i.frame .store
  have mem := TailBudget.memory_tail i a off (fun _ _ => 0) ⟨lo, st⟩ (memoryTail i).uniform
  have draws := FitCycles.draws i a off
  have paid : atNode w (nodes i a) = cycleRate i a := by
    have split := PathBudget.atNode_prepend_binary (p := (FitCycles.block i).spec)
      (q := (memoryTail i).spec) (memoryTail i).uniform w draws (TailBudget.memoryNodes i a)
    rw [mem.2.1] at split
    exact split
  exact ⟨PathBudget.prepend_binary (p := (FitCycles.block i).spec) (q := (memoryTail i).spec)
    (memoryTail i).uniform w _ _ draws mem.1, paid,
    paid.trans (draws.price_append (memoryTail i).spec (OpeningRows.memoryRows i a)).symm⟩

/-- The failed-cycle projection uses the same width-bearing table through
the original opening as the continuing path. -/
theorem projection (off : s.placement.integer = none)
    (p : Native (ResumeCycles.oracles i) (ResumeCycles.placement i))
    (w : Choreo.UniformChallenges (localTail i).spec) :
    let rs := cycleRows (checkedCycleEvents p.cycleProjection) ++ OpeningRows.memoryRows i a
    nodes i a = rs.map Prod.snd ∧ atNode w (nodes i a) = price rs := by
  dsimp only
  rw [← FitCycles.projection i a p]
  refine ⟨?_, (cycles i a off w).2.2⟩
  simp only [nodes, heads, TailBudget.memory_projection i a off, List.map_append]

/-- Transport by the equality in ResumeCycles.follows for each actual
selection. The memory error includes read, value and combined bytecode/finish. -/
theorem staged (off : s.placement.integer = none)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame) :
    let p := ResumeCycles.plan off i route xs
    let e : (localTail i).spec =
        FreeM.append p.source.checkedSpec (fun _ => (memoryTail i).spec) :=
      ResumeCycles.schedule off i route xs
    (e ▸ cycleRate i a : Errors (FreeM.append p.source.checkedSpec fun _ => (memoryTail i).spec)) =
      errors (cycleWeightError p.source (nodeError (phaseLoss (replay i a).linkGroups)))
        (TailBudget.memoryErrors i off route xs) := by
  intro p e
  have first : (FitCycles.block i).spec = p.source.checkedSpec :=
    (CrossingRegistration.router_specs p).2.symm
  rw [← TailBudget.memory_price i a off route xs]
  exact p.source.staged_weight_errors (FitCycles.dimensions i a p) (q := (memoryTail i).spec)
    first (price (OpeningRows.memoryRows i a)) e

theorem resumed (off : s.placement.integer = none)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (w : Choreo.UniformChallenges (FreeM.append (ResumeCycles.plan off i route xs).source.checkedSpec
      fun _ => (memoryTail i).spec)) :
    Fits w (nodes i a) ∧ atNode w (nodes i a) =
      errors (cycleWeightError (ResumeCycles.plan off i route xs).source
        (nodeError (phaseLoss (replay i a).linkGroups))) (TailBudget.memoryErrors i off route xs) := by
  obtain ⟨fit, paid, _⟩ := cycles i a off (localTail i).uniform
  obtain ⟨fits, same, _⟩ := CompressedRows.cast_budget (ResumeCycles.schedule off i route xs)
    (localTail i).uniform w (nodes i a)
  rw [paid] at same
  exact ⟨fits.mp fit, same.symm.trans (staged i a off route xs)⟩

/-- Apply the representative map to the absolute position, after the outer
and slot draws. The entry carries the full public identifier. -/
theorem public_index (off : s.placement.integer = none) (j : ℕ) :
    (Configured.publicNodes s)[(RowBlocks.selected s).rep
      ((PublicRows.outerRows s ++ PublicRows.slotRows s).length + j)]? = (nodes i a)[j]? := by
  obtain ⟨_, _, full⟩ := RowBlocks.selection i a off
  have cut : (RowBlocks.selected s).compressed =
      (PublicRows.outerRows s ++ PublicRows.slotRows s).map Prod.snd ++ nodes i a := by
    simp only [compressed i a off, slotNodes, List.map_append, List.append_assoc]
  have bound : ((PublicRows.outerRows s ++ PublicRows.slotRows s).map Prod.snd).length ≤
      (PublicRows.outerRows s ++ PublicRows.slotRows s).length + j := by
    rw [List.length_map]
    exact Nat.le_add_right _ _
  rw [full, RowBlocks.Cut.representative, cut, List.getElem?_append_right bound,
    List.length_map, Nat.add_sub_cancel_left]

theorem public_price (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (localTail i).spec) :
    cycleRate i a = PathBudget.onDraw w (fun j =>
      PathBudget.lookup (Configured.publicNodes s) ((RowBlocks.selected s).rep
        ((PublicRows.outerRows s ++ PublicRows.slotRows s).length + j))) := by
  rw [← (cycles i a off w).2.1]
  funext c
  simp only [atNode, PathBudget.onDraw, PathBudget.lookup, public_index i a off]

theorem public_lookup (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (localTail i).spec)
    (c : ChallengeNode oracleRoles (localTail i).spec)
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles (localTail i).spec).Range c)) :
    let j := phasePosition w c
    ∃ row, (heads i a ++ OpeningRows.memoryRows i a)[j]? = some row ∧
      (Configured.publicNodes s)[(RowBlocks.selected s).rep
        ((PublicRows.outerRows s ++ PublicRows.slotRows s).length + j)]? = some row.2 ∧
      cycleRate i a c = row.2.price.error := by
  intro j
  obtain ⟨fit, paid, _⟩ := cycles i a off w
  obtain ⟨node, found, cost⟩ := PathBudget.lookup_safe fit c charged
  have projected := found
  rw [nodes, TailBudget.memory_projection i a off, ← List.map_append, List.getElem?_map] at projected
  obtain ⟨row, entry, rfl⟩ := Option.map_eq_some_iff.mp projected
  exact ⟨row, entry, (public_index i a off j).trans found, (congrFun paid c).symm.trans cost⟩

/-- Reservation selects the wire before either reply. Only the successful
child of the closing reply reaches the shared gather and the cycle callback. -/
def exchangeRate : Errors (RunSlots.exchangeWire i) :=
  BudgetSlots.wirePrice i.frame (cycleRate i a)

theorem slots (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (RunSlots.exchangeWire i)) :
    Fits w (slotNodes i a) ∧ atNode w (slotNodes i a) = exchangeRate i a := by
  obtain ⟨fit, paid, _⟩ := cycles i a off (localTail i).uniform
  obtain ⟨step, same⟩ := BudgetSlots.wire i a (localTail i).uniform w (nodes i a)
  rw [paid] at same
  exact ⟨step fit, same⟩

open Router.Slots.Virtual (RoutedGather configuredProtocolSpec configuredRoundError
  batchProtocolSpec nilProtocolSpec)
open Commitment (reader)

/-- Reconcile the bare wire used for counting with the configured wire
used by the script. In this branch both first batches are the nil batch. -/
private theorem plain_along {p q : OracleProtocolSpec} {B : OracleBundle}
    (exit : VirtualOperands.ExitShape) (hasM : Bool) (gs : List (RoutedGather B))
    (absent : hasM = false) (empty : gs = [])
    (h : p = FreeM.append (if hasM then batchProtocolSpec exit else nilProtocolSpec) (fun _ => q))
    (k : p = FreeM.append (configuredProtocolSpec exit gs) (fun _ => q)) (rest : Errors q) :
    along h (errors (p := if hasM then batchProtocolSpec exit else nilProtocolSpec)
      (BudgetSlots.plainPrice exit hasM) rest) =
    along k (errors (p := configuredProtocolSpec exit gs) (configuredRoundError exit gs) rest) := by
  subst hasM gs
  rfl

theorem neither (off : s.placement.integer = none)
    (route : Straddle.Family → ℕ → ℕ) (input : RunSlots.Input i)
    (l : i.frame.ranks .load = 0) (st : i.frame.ranks .store = 0) :
    let p := ResumeCycles.placement i
    let c := RunSlots.closing off i route input
    let gs := GroupedSlots.Gs p (reader i).program c (GroupedSlots.absentSelections i.frame l st)
    let e := (families i.frame).exitShape
    let eq := GroupedSlots.wire_configured (q := (localTail i).spec) p (reader i).program c
      (GroupedSlots.active_of_absent p c (congrArg Option.isSome off)) l st
    exchangeRate i a = along eq (errors (p := configuredProtocolSpec e gs)
      (configuredRoundError e gs) (cycleRate i a)) := by
  intro p c gs e eq
  have empty : gs = [] := (GroupedSlots.bare_gathers p (reader i).program c l st).trans rfl
  rw [exchangeRate, BudgetSlots.wirePrice, dite_eq_left l, dite_eq_left st]
  exact plain_along e i.frame.placement.integer.isSome gs (congrArg Option.isSome off) empty
    (GroupedSlots.wire_neither i.frame (localTail i).spec l st) eq (cycleRate i a)

theorem store_only (l : i.frame.ranks .load = 0) (st : i.frame.ranks .store ≠ 0) :
    exchangeRate i a = along (GroupedSlots.wire_store i.frame (localTail i).spec l st)
      (BudgetSlots.closingPrice i.frame .store (cycleRate i a)) := by
  rw [exchangeRate, BudgetSlots.wirePrice, dite_eq_left l, dite_eq_right st]

theorem load_only (l : i.frame.ranks .load ≠ 0) (st : i.frame.ranks .store = 0) :
    exchangeRate i a = along (GroupedSlots.wire_load i.frame (localTail i).spec l st)
      (BudgetSlots.closingPrice i.frame .load (cycleRate i a)) := by
  rw [exchangeRate, BudgetSlots.wirePrice, dite_eq_right l, dite_eq_left st]

/-- The load response can stop before its standalone triple. The store
response can stop before its grouped draw. Neither stop spends later rows. -/
theorem both (l : i.frame.ranks .load ≠ 0) (st : i.frame.ranks .store ≠ 0) :
    exchangeRate i a = along (GroupedSlots.wire_both i.frame (localTail i).spec l st)
      (BudgetSlots.earlierPrice i.frame (BudgetSlots.closingPrice i.frame .store (cycleRate i a))) := by
  rw [exchangeRate, BudgetSlots.wirePrice, dite_eq_right l, dite_eq_right st]

/-- Apply to each of the four branch equations above. The destination
sampler can be the one constructed by the selected script. -/
theorem branch (off : s.placement.integer = none) {q : OracleProtocolSpec}
    (eq : RunSlots.exchangeWire i = q) (v : Choreo.UniformChallenges q) (rate : Errors q)
    (mask : exchangeRate i a = along eq rate) :
    Fits v (slotNodes i a) ∧ atNode v (slotNodes i a) = rate := by
  subst q
  obtain ⟨fit, paid⟩ := slots i a off v
  exact ⟨fit, paid.trans mask⟩

def localRate : Errors (WireShape.localWire i) :=
  errors (p := IndexedOuter.spec s) (q := RunSlots.exchangeWire i)
    (price (PublicRows.outerRows s)) (exchangeRate i a)

theorem local_budget (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (WireShape.localWire i)) :
    Fits w (RowBlocks.selected s).compressed ∧
      atNode w (RowBlocks.selected s).compressed = localRate i a := by
  let v := (@GroupedSlots.wireUniform i.frame (localTail i).spec ⟨(localTail i).uniform⟩).uniform
  obtain ⟨fit, paid⟩ := slots i a off v
  rw [compressed i a off]
  have split := PathBudget.atNode_prepend_binary (p := IndexedOuter.spec s)
    (q := RunSlots.exchangeWire i) v w (PublicRows.outer_draws s) (slotNodes i a)
  rw [paid] at split
  exact ⟨PathBudget.prepend_binary (p := IndexedOuter.spec s) (q := RunSlots.exchangeWire i)
    v w _ _ (PublicRows.outer_draws s) fit, split⟩

/-- A single price function for the remaining verifier, independent of
the admitted representative, auxiliary replay and registration pointers. -/
def publicRate (s : Shape) : Errors (WireShape.spec s) :=
  atNode (WireBudget.uniform s) (RowBlocks.selected s).compressed

private theorem reindex {p q : OracleProtocolSpec} (eq : p = q)
    (u : Choreo.UniformChallenges p) (v : Choreo.UniformChallenges q)
    (ns : List Ledger.Epoch1.Node) :
    (Fits u ns ↔ Fits v ns) ∧ atNode u ns = along eq (atNode v ns) := by
  cases eq
  exact PathBudget.uniform_independent u v ns

/-- The same transport as WireShape.align, without identifying samplers. -/
theorem public_budget (off : s.placement.integer = none) :
    Fits (WireBudget.uniform s) (RowBlocks.selected s).compressed ∧
    publicRate s = along (WireShape.spec_eq i) (localRate i a) := by
  obtain ⟨fit, paid⟩ := local_budget i a off (WireShape.localWireUniform i).uniform
  obtain ⟨fits, same⟩ := reindex (WireShape.spec_eq i) (WireBudget.uniform s)
    (WireShape.localWireUniform i).uniform (RowBlocks.selected s).compressed
  exact ⟨fits.mpr fit, same.trans (congrArg (along (WireShape.spec_eq i)) paid)⟩

theorem public_node (off : s.placement.integer = none)
    (c : ChallengeNode oracleRoles (WireShape.spec s)) :
    publicRate s c =
      localRate i a (cast (congrArg (fun p => ChallengeNode oracleRoles p) (WireShape.spec_eq i)) c) := by
  have applyRate {p : OracleProtocolSpec} (eq : p = WireShape.localWire i)
      (node : ChallengeNode oracleRoles p) :
      along eq (localRate i a) node =
        localRate i a (cast (congrArg (fun q => ChallengeNode oracleRoles q) eq) node) := by
    subst p
    rfl
  exact (congrFun (public_budget i a off).2 c).trans (applyRate (WireShape.spec_eq i) c)

def sheetRate (s : Shape) : Errors (UnreservedVerifier.spec s) :=
  withSheetsError s (publicRate s)

/-- The sheet send contributes no draw. The tail is priced at the local
script for this instance, even when the public wire uses another reader. -/
theorem sheets (off : s.placement.integer = none) :
    Fits (WireBudget.sheetsUniform s) (RowBlocks.selected s).compressed ∧
    atNode (WireBudget.sheetsUniform s) (RowBlocks.selected s).compressed = sheetRate s ∧
    sheetRate s = withSheetsError s (along (WireShape.spec_eq i) (localRate i a)) := by
  obtain ⟨fit, paid⟩ := public_budget i a off
  exact ⟨fit, PathBudget.withSheets_atNode s (WireBudget.uniform s) (RowBlocks.selected s).compressed,
    congrArg (withSheetsError s (rest := WireShape.spec s)) paid⟩

include i a

/-- A charged node has a present public entry even without a completed path.
At a singleton the same price function returns zero without a lookup. -/
theorem sheet_indices (off : s.placement.integer = none) :
    let w := WireBudget.sheetsUniform s
    sheetRate s = PathBudget.onDraw w (fun j =>
      PathBudget.lookup (Configured.publicNodes s) ((RowBlocks.selected s).rep j)) ∧
    ∀ c : ChallengeNode oracleRoles (UnreservedVerifier.spec s),
      ¬ Subsingleton ((challengeSpec oracleRoles (UnreservedVerifier.spec s)).Range c) →
      ∃ row, (Configured.publicNodes s)[(RowBlocks.selected s).rep (phasePosition w c)]? =
        some row ∧ sheetRate s c = row.price.error := by
  intro w
  obtain ⟨fit, paid, _⟩ := sheets i a off
  obtain ⟨_, _, full⟩ := RowBlocks.selection i a off
  rw [← paid, full]
  exact ⟨(RowBlocks.selected s).reindex w, (RowBlocks.selected s).paid_lookup w fit⟩

/-- All paid blocks are disjoint and in range, also on a path ending
at either failed registration. The public total retains the spare loss. -/
theorem sheet_path (off : s.placement.integer = none) (path : Path (UnreservedVerifier.spec s)) :
    let b := RowBlocks.selected s
    let w := WireBudget.sheetsUniform s
    (∀ c ∈ RowBlocks.Cut.paid path, ∀ r ∈ b.block (phasePosition w c),
      r < (Configured.publicNodes s).length) ∧
    (∀ c ∈ RowBlocks.Cut.paid path, ∀ d ∈ RowBlocks.Cut.paid path, c ≠ d →
      Disjoint (b.block (phasePosition w c)) (b.block (phasePosition w d))) ∧
    (∑ c ∈ challengeNodesOn oracleRoles _ path, sheetRate s c) + b.unused ≤
      Configured.publicError s := by
  intro b w
  obtain ⟨fit, paid, _⟩ := sheets i a off
  rw [← paid]
  exact (RowBlocks.public_path i a w off fit path).2.2

theorem replay_bound (off : s.placement.integer = none) (path : Path (UnreservedVerifier.spec s)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, sheetRate s c) +
      (if PublicRows.ranks s .load != 0 || PublicRows.ranks s .store != 0
       then nodeError 1 else 0) ≤ (replay i a).ledgerError := by
  rw [← RowBlocks.unused_price s]
  exact RowBlocks.withSheets_replay i a (WireBudget.uniform s) off (public_budget i a off).1 path

end BinaryJoltQed.Piop.Composition.Epoch1.CompressedBudget
