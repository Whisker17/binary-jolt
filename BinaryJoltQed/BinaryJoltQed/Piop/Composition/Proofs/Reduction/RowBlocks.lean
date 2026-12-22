import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PathBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows

/-!
# Paying one joint coefficient draw from adjacent ledger rows

The native row represents the whole coefficient block. A family row, when
present, stays in the public ledger but pays for no second receiver. The next
representative is the batching row. The map concerns positions and prices only.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.RowBlocks

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open PathBudget (Fits atNode lookup onDraw)
open SheetExtraction (withSheetsSpec withSheetsError)
open CrossingRegistration.AdmittedShape (Auxiliary)
open Classical

/-- A cut in an ordered ledger. The two coefficient rows must be adjacent. -/
structure Cut where
  pre : List Ledger.Epoch1.Node
  native : Ledger.Epoch1.Node
  gamma : Option Ledger.Epoch1.Node
  tail : List Ledger.Epoch1.Node

def total (xs : List Ledger.Epoch1.Node) : ℝ≥0∞ := (xs.map (·.price.error)).sum

namespace Cut

variable (b : Cut)

def full := ((b.pre ++ [b.native]) ++ b.gamma.toList) ++ b.tail

def compressed := (b.pre ++ [b.native]) ++ b.tail

def unused := total b.gamma.toList

/-- The representative of position j is also the exclusive end of the first
j blocks. The extra row is covered only after reaching the native draw. -/
def rep (j : ℕ) := j + if b.pre.length < j then b.gamma.toList.length else 0

def block (j : ℕ) : Set ℕ := {r | b.rep j ≤ r ∧ r < b.rep (j + 1)}

theorem before_cut {j : ℕ} (h : j ≤ b.pre.length) : b.rep j = j := by
  rw [rep, ite_eq_right (Nat.not_lt.mpr h), Nat.add_zero]

theorem after_cut {j : ℕ} (h : b.pre.length < j) :
    b.rep j = j + b.gamma.toList.length := by
  rw [rep, ite_eq_left h]

theorem no_gamma (h : b.gamma = none) (j : ℕ) : b.rep j = j := by
  simp [rep, h]

theorem one_gamma {g : Ledger.Epoch1.Node} (h : b.gamma = some g) (j : ℕ) :
    b.rep j = if j ≤ b.pre.length then j else j + 1 := by
  by_cases le : j ≤ b.pre.length
  · rw [b.before_cut le, ite_eq_left le]
  · rw [b.after_cut (Nat.lt_of_not_ge le), ite_eq_right le, h]
    rfl

theorem strict : StrictMono b.rep := by
  intro j k lt
  unfold rep
  split_ifs <;> omega

theorem injective : Function.Injective b.rep := b.strict.injective

theorem complete : b.rep b.compressed.length = b.full.length := by
  simp only [rep, compressed, full, List.length_append, List.length_cons, List.length_nil]
  split <;> omega

theorem size (j : ℕ) :
    b.rep (j + 1) = b.rep j + 1 + if j = b.pre.length then b.gamma.toList.length else 0 := by
  unfold rep
  split_ifs <;> omega

theorem disjoint {j k : ℕ} (ne : j ≠ k) : Disjoint (b.block j) (b.block k) := by
  apply Set.disjoint_left.mpr
  intro r hj hk
  rcases lt_or_gt_of_ne ne with lt | gt
  · exact (not_lt_of_ge ((b.strict.monotone (Nat.succ_le_of_lt lt)).trans hk.1)) hj.2
  · exact (not_lt_of_ge ((b.strict.monotone (Nat.succ_le_of_lt gt)).trans hj.1)) hk.2

/-- Every prefix is covered without holes, even when it ends at the cut. -/
theorem covers (n r : ℕ) : (∃ j < n, r ∈ b.block j) ↔ r < b.rep n := by
  induction n with
  | zero => simp [b.before_cut (Nat.zero_le _)]
  | succ n ih =>
    constructor
    · rintro ⟨j, hj, hr⟩
      exact lt_of_lt_of_le hr.2 (b.strict.monotone (Nat.succ_le_of_lt hj))
    · intro hr
      by_cases earlier : r < b.rep n
      · obtain ⟨j, hj, hit⟩ := ih.mpr earlier
        exact ⟨j, Nat.lt_succ_of_lt hj, hit⟩
      · exact ⟨n, Nat.lt_succ_self n, Nat.le_of_not_lt earlier, hr⟩

theorem partition (n r : ℕ) (hr : r < b.rep n) :
    ∃! j, j < n ∧ r ∈ b.block j := by
  obtain ⟨j, hj, hit⟩ := (b.covers n r).mpr hr
  refine ⟨j, ⟨hj, hit⟩, fun k hk => ?_⟩
  exact Classical.byContradiction fun ne => Set.disjoint_left.mp (b.disjoint ne) hk.2 hit

theorem prefix_count (n : ℕ) (bound : n ≤ b.compressed.length) :
    (b.full.take (b.rep n)).length =
      n + (if b.pre.length < n then b.gamma.toList.length else 0) := by
  have le := b.strict.monotone bound
  rw [b.complete] at le
  rw [List.length_take, min_eq_left le]
  rfl

theorem pre_at {j : ℕ} (lt : j < b.pre.length) :
    b.full[b.rep j]? = b.pre[j]? := by
  rw [b.before_cut lt.le, full, List.append_assoc, List.append_assoc,
    List.getElem?_append_left lt]

theorem native_at : b.full[b.pre.length]? = some b.native := by
  rw [full, List.append_assoc, List.append_assoc, List.getElem?_append_right (le_refl b.pre.length),
    Nat.sub_self]
  rfl

theorem gamma_at {g : Ledger.Epoch1.Node} (h : b.gamma = some g) :
    b.full[b.pre.length + 1]? = some g := by
  have len : (b.pre ++ [b.native]).length = b.pre.length + 1 := by simp
  rw [full, List.append_assoc, List.getElem?_append_right len.le, len, Nat.sub_self, h]
  rfl

theorem native_budget :
    lookup b.full (b.rep b.pre.length) + b.unused = total ([b.native] ++ b.gamma.toList) := by
  rw [b.before_cut le_rfl]
  simp only [lookup, b.native_at, Option.map_some, Option.getD_some, unused, total,
    List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero]

theorem gamma_unpaid {g : Ledger.Epoch1.Node} (h : b.gamma = some g) (j : ℕ) :
    b.rep j ≠ b.pre.length + 1 := by
  rw [b.one_gamma h]
  split <;> omega

/-- This is equality of the entire optional row, including its identifier.
It holds beyond the end as well, so lookup keeps its missing-row penalty. -/
theorem representative (j : ℕ) : b.full[b.rep j]? = b.compressed[j]? := by
  have len : (b.pre ++ [b.native]).length = b.pre.length + 1 := by simp
  by_cases le : j ≤ b.pre.length
  · have lt : j < (b.pre ++ [b.native]).length := by omega
    rw [b.before_cut le, full, List.append_assoc, compressed,
      List.getElem?_append_left lt, List.getElem?_append_left lt]
  · have after : (b.pre ++ [b.native]).length ≤ j := by omega
    have shift : ((b.pre ++ [b.native]) ++ b.gamma.toList).length ≤ j + b.gamma.toList.length := by
      rw [List.length_append]
      exact Nat.add_le_add_right after _
    have index : j + b.gamma.toList.length - ((b.pre ++ [b.native]) ++ b.gamma.toList).length =
        j - (b.pre ++ [b.native]).length := by
      rw [List.length_append]
      omega
    rw [b.after_cut (Nat.lt_of_not_ge le), full, compressed, List.getElem?_append_right shift,
      List.getElem?_append_right after, index]

theorem tail_at (k : ℕ) :
    b.full[b.rep (b.pre.length + 1 + k)]? = b.tail[k]? := by
  have len : (b.pre ++ [b.native]).length = b.pre.length + 1 := by simp
  have past : (b.pre ++ [b.native]).length ≤ b.pre.length + 1 + k := by omega
  rw [b.representative, compressed, List.getElem?_append_right past, len, Nat.add_sub_cancel_left]

theorem price (j : ℕ) : lookup b.full (b.rep j) = lookup b.compressed j := by
  simp only [lookup, b.representative]

theorem balance : total b.full = total b.compressed + b.unused := by
  simp only [total, full, compressed, unused, List.map_append, List.sum_append]
  ac_rfl

/-- A prefix ending just before the native draw reserves no gamma price.
The first prefix including the draw accounts for the whole block. -/
theorem prefix_cost (n : ℕ) :
    (∑ r ∈ Finset.range (b.rep n), lookup b.full r) =
      (∑ j ∈ Finset.range n, lookup b.compressed j) +
        (if b.pre.length < n then b.unused else 0) := by
  induction n with
  | zero => simp [b.before_cut (Nat.zero_le _)]
  | succ n ih =>
    by_cases here : n = b.pre.length
    · subst n
      rw [ite_eq_right (Nat.lt_irrefl b.pre.length), add_zero] at ih
      rw [b.size, ite_eq_left (rfl : b.pre.length = b.pre.length),
        ite_eq_left (Nat.lt_succ_self b.pre.length)]
      cases h : b.gamma with
      | none =>
        have zero : b.unused = 0 := by simp [unused, h, total]
        rw [Option.toList_none, List.length_nil, Nat.add_zero, Finset.sum_range_succ, ih,
          b.price, Finset.sum_range_succ, zero, add_zero]
      | some g =>
        have last : lookup b.full (b.rep b.pre.length + 1) = g.price.error := by
          rw [b.before_cut le_rfl, lookup, b.gamma_at h]
          rfl
        have spare : b.unused = g.price.error := by simp [unused, h, total]
        rw [Option.toList_some, List.length_cons, List.length_nil, Finset.sum_range_succ,
          Finset.sum_range_succ, ih, b.price, last, Finset.sum_range_succ, spare]
    · have unchanged : (if b.pre.length < n + 1 then b.unused else 0) =
          (if b.pre.length < n then b.unused else 0) := by
        by_cases past : b.pre.length < n
        · rw [ite_eq_left (Nat.lt_succ_of_lt past), ite_eq_left past]
        · have before : ¬ b.pre.length < n + 1 := by omega
          rw [ite_eq_right before, ite_eq_right past]
      rw [b.size, ite_eq_right here, Nat.add_zero, Finset.sum_range_succ, ih,
        b.price, Finset.sum_range_succ, unchanged]
      ac_rfl

variable {p : OracleProtocolSpec} (u : Choreo.UniformChallenges p)

/-- Read the public ledger at the representative, keeping singleton challenges
free. The equality does not rely on the length of either list. -/
theorem reindex :
    atNode u b.compressed = onDraw u (fun j => lookup b.full (b.rep j)) := by
  funext c
  simp only [atNode, onDraw, b.price]

theorem paid_block (fit : Fits u b.compressed) (c : ChallengeNode oracleRoles p)
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles p).Range c)) :
    let j := phasePosition u c
    b.rep j ∈ b.block j ∧ ∀ r ∈ b.block j, r < b.full.length := by
  intro j
  have lt : j < b.compressed.length := (PathBudget.fits_iff u _).mp fit c charged
  have bound := (b.strict.monotone (Nat.succ_le_of_lt lt)).trans_eq b.complete
  exact ⟨⟨le_rfl, b.strict (Nat.lt_succ_self j)⟩, fun _ hr => lt_of_lt_of_le hr.2 bound⟩

theorem paid_lookup (fit : Fits u b.compressed) (c : ChallengeNode oracleRoles p)
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles p).Range c)) :
    ∃ row, b.full[b.rep (phasePosition u c)]? = some row ∧
      atNode u b.compressed c = row.price.error := by
  rw [b.representative]
  exact PathBudget.lookup_safe fit c charged

/-- Only challenges that spend a row participate in the injection. A
deterministic challenge may share its position with the following draw. -/
def paid (path : Path p) : Set (ChallengeNode oracleRoles p) :=
  {c | c ∈ challengeNodesOn oracleRoles p path ∧
    ¬ Subsingleton ((challengeSpec oracleRoles p).Range c)}

theorem paid_injective (fit : Fits u b.compressed) (path : Path p) :
    Set.InjOn (fun c => b.rep (phasePosition u c)) (paid path) := by
  intro c hc d hd eq
  have same : phasePosition u c = phasePosition u d := b.injective eq
  obtain ⟨_, _, count⟩ := PathBudget.positions u b.compressed fit path
  have bound := count (phasePosition u c)
  have one : ((challengeNodesOn oracleRoles p path).filter fun x =>
      ¬ Subsingleton ((challengeSpec oracleRoles p).Range x) ∧
        phasePosition u x = phasePosition u c).card ≤ 1 := by
    rw [bound]
    split <;> decide
  exact Finset.card_le_one.mp one c (Finset.mem_filter.mpr ⟨hc.1, hc.2, rfl⟩)
    d (Finset.mem_filter.mpr ⟨hd.1, hd.2, same.symm⟩)

theorem paid_disjoint (fit : Fits u b.compressed) (path : Path p)
    {c d : ChallengeNode oracleRoles p} (hc : c ∈ paid path) (hd : d ∈ paid path)
    (ne : c ≠ d) :
    Disjoint (b.block (phasePosition u c)) (b.block (phasePosition u d)) :=
  b.disjoint fun eq => ne (b.paid_injective u fit path hc hd (congrArg b.rep eq))

open private PathBudget.sum_lookup from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PathBudget

/-- The compressed path uses exactly an initial segment of the ordered blocks.
The comparison on the right counts the corresponding public prefix, without
reassigning any price to a different site. -/
theorem path_cut (fit : Fits u b.compressed) (path : Path p) :
    ∃ n ≤ b.compressed.length, b.rep n ≤ b.full.length ∧
      (∑ c ∈ challengeNodesOn oracleRoles p path, atNode u b.compressed c) +
        (if b.pre.length < n then b.unused else 0) =
        (∑ r ∈ Finset.range (b.rep n), lookup b.full r) ∧
      (∑ r ∈ Finset.range (b.rep n), lookup b.full r) ≤ total b.full := by
  obtain ⟨n, size, cost⟩ := PathBudget.path_prefix u b.compressed fit path
  have le := (b.strict.monotone size).trans_eq b.complete
  refine ⟨n, size, le, ?_, ?_⟩
  · rw [b.prefix_cost]
    exact congrArg (· + (if b.pre.length < n then b.unused else 0))
      (cost ℝ≥0∞ (lookup b.compressed))
  · rw [total, ← PathBudget.sum_lookup]
    exact Finset.sum_le_sum_of_subset (Finset.range_mono le)

/-- Even a path stopping before the cut leaves the gamma price available.
No subtraction or finiteness of the remaining costs is required. -/
theorem path_le (fit : Fits u b.compressed) (path : Path p) :
    (∑ c ∈ challengeNodesOn oracleRoles p path, atNode u b.compressed c) +
      b.unused ≤ total b.full := by
  rw [b.balance]
  exact add_le_add (PathBudget.path_le u b.compressed fit path) le_rfl

end Cut

section Public

open CrossingRegistration
open Reduce.Ports.Epoch1 (crossingClaimCount)
open private PublicLedger.linear_node PublicLedger.crossing_present from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicLedger

def nativeRow : Ledger.Epoch1.Node := ⟨.draw (.challenges .reduction) 0, .binary 1⟩
def gammaRow : Ledger.Epoch1.Node := ⟨.draw (.familyGammas .straddle) 0, .binary 1⟩
def batchRow : Ledger.Epoch1.Node := ⟨.draw (.batching .reduction) 0, .binary 1⟩

/-- A single straddle group, even when both families are reserved.
Capacity one and positive reservations with no live ranks still count. -/
def familyRow (s : Spec.Epoch1.Shape) : Option Ledger.Epoch1.Node :=
  if PublicRows.ranks s .load != 0 || PublicRows.ranks s .store != 0 then some gammaRow else none

private def firstNative : List Ledger.Epoch1.Node → ℕ
  | [] => 0
  | x :: xs => if x.id = nativeRow.id then 0 else firstNative xs + 1

private theorem locate (xs ys : List Ledger.Epoch1.Node)
    (unique : ((xs ++ (nativeRow :: ys)).map (·.id)).Nodup) :
    firstNative (xs ++ (nativeRow :: ys)) = xs.length := by
  induction xs with
  | nil => simp [firstNative]
  | cons x xs ih =>
    rw [List.cons_append, List.map_cons, List.nodup_cons] at unique
    have ne : x.id ≠ nativeRow.id := by
      intro same
      exact unique.1 (List.mem_map.mpr ⟨nativeRow, by simp, same.symm⟩)
    rw [List.cons_append, firstNative, ite_eq_right ne, ih unique.2, List.length_cons]

/-- Select the cut by public ID. The selection is used below only after
proving the decomposition at an admitted instance without an M reservation. -/
def selected (s : Spec.Epoch1.Shape) : Cut :=
  let xs := Configured.publicNodes s
  let k := firstNative xs
  ⟨xs.take k, nativeRow, familyRow s, xs.drop (k + 1 + (familyRow s).toList.length)⟩

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

/-- Everything through bytecode, including the original adaptive slot budget. -/
def preceding (s : Spec.Epoch1.Shape) (r : ReplayShape) : List Ledger.Epoch1.Node :=
  (PublicRows.outerRows s ++ PublicRows.slotRows s).map Prod.snd ++
    (r.cycleEvents ++ r.readEvents ++ r.imageEvents ++ r.valueEvents ++
      r.bytecodeEvents).flatMap Event.nodes

private theorem family_nodes (off : s.placement.integer = none) :
    let r := AdmittedShape.replay i a
    (r.familyGroups.flatMap fun (family, tensor, deferred) =>
      draw (.familyGammas family) .plain [group (.linear (tensor + deferred)) 0]).flatMap
        Event.nodes = (familyRow s).toList := by
  intro r
  obtain ⟨_, _, _, _, absent, _, count⟩ :=
    AdmittedShape.unreserved i a (i.placed.integer_none_iff.mp off)
  have groups : r.familyReduction = (!r.crossings.isEmpty) := by
    have products : r.products = [] := rfl
    rw [ReplayShape.familyReduction, absent, products]
    rfl
  have active : (!r.crossings.isEmpty) = decide (crossingClaimCount (.ofPlaced i.frame) ≠ 0) := by
    rw [← groups, PublicLedger.family_present i a, count, Nat.zero_add]
  have pick : familyRow s = if !r.crossings.isEmpty then some gammaRow else none := by
    rw [active, ← PublicLedger.crossing_present]
    rfl
  have gf : r.gf = none := rfl
  have cl : r.cl = none := rfl
  rw [pick, ReplayShape.familyGroups, groups, gf, cl, absent]
  cases empty : r.crossings.isEmpty with
  | true => rfl
  | false =>
    have pos : r.store.isSome.toNat + r.families.straddleEndpoints +
        r.families.straddleDeferred ≠ 0 := by
      rw [AdmittedShape.family_count i a]
      rw [empty] at active
      exact of_decide_eq_true active.symm
    change ((plainLinear (.familyGammas .straddle)
      (r.store.isSome.toNat + r.families.straddleEndpoints + r.families.straddleDeferred) ++
        []).flatMap Event.nodes) = [gammaRow]
    rw [List.append_nil]
    exact PublicLedger.linear_node (.familyGammas .straddle) _ pos

/-- The native row is followed immediately by the optional family row and
the batching row. The remaining rounds and opening are left untouched.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted` -/
theorem ordered (off : s.placement.integer = none) :
    ∃ tail : List Ledger.Epoch1.Node, Configured.publicNodes s =
      preceding s (AdmittedShape.replay i a) ++
        (nativeRow :: ((familyRow s).toList ++ (batchRow :: tail))) := by
  have positive : (AdmittedShape.replay i a).reduceChallenges ≠ 0 := by
    unfold ReplayShape.reduceChallenges
    omega
  have batch (k : ℕ) :
      (plainLinear (.batching .reduction) (4 + k)).flatMap Event.nodes = [batchRow] :=
    PublicLedger.linear_node (.batching .reduction) (4 + k) (by omega)
  have head : ∃ rest : List Ledger.Epoch1.Node,
      (AdmittedShape.replay i a).reductionEvents.flatMap Event.nodes =
        nativeRow :: ((familyRow s).toList ++ (batchRow :: rest)) := by
    simp only [ReplayShape.reductionEvents, List.flatMap_append]
    rw [PublicLedger.linear_node (.challenges .reduction) _ positive, family_nodes i a off, batch]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
    exact ⟨_, rfl⟩
  obtain ⟨rest, cut⟩ := head
  refine ⟨rest ++ (AdmittedShape.replay i a).openingEvents.flatMap Event.nodes, ?_⟩
  rw [PublicRows.noM i a off]
  simp only [PublicRows.later, preceding, List.flatMap_append, cut, List.append_assoc,
    List.cons_append]

theorem selection (off : s.placement.integer = none) :
    ∃ tail : List Ledger.Epoch1.Node,
      selected s = ⟨preceding s (AdmittedShape.replay i a), nativeRow, familyRow s, batchRow :: tail⟩ ∧
      Configured.publicNodes s = (selected s).full := by
  obtain ⟨tail, order⟩ := ordered i a off
  have unique := Configured.publicNodes_nodup s
  rw [order] at unique
  have chosen : selected s =
      ⟨preceding s (AdmittedShape.replay i a), nativeRow, familyRow s, batchRow :: tail⟩ := by
    simp only [selected, order, locate _ _ unique, List.take_left]
    rw [← List.drop_drop, ← List.drop_drop, List.drop_left]
    change (Cut.mk _ _ _ (((familyRow s).toList ++ (batchRow :: tail)).drop
      (familyRow s).toList.length)) = _
    rw [List.drop_left]
  refine ⟨tail, chosen, ?_⟩
  rw [chosen, order, Cut.full]
  simp only [List.append_assoc, List.cons_append, List.nil_append]

/-- The only spare loss is the one family coefficient charge. It is never
used as the price of the first sumcheck round. -/
theorem unused_price (s : Spec.Epoch1.Shape) :
    (selected s).unused =
      if PublicRows.ranks s .load != 0 || PublicRows.ranks s .store != 0
      then nodeError 1 else 0 := by
  change total (familyRow s).toList = _
  unfold familyRow
  split
  · simp only [total, Option.toList_some, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, add_zero]
    rfl
  · rfl

include i a

theorem public_balance (off : s.placement.integer = none) :
    total (selected s).compressed + (selected s).unused = Configured.publicError s := by
  obtain ⟨_, _, full⟩ := selection i a off
  change _ = total (Configured.publicNodes s)
  rw [full, (selected s).balance]

variable {p : OracleProtocolSpec} (u : Choreo.UniformChallenges p)

/-- A path fitting the compressed schedule spends the very same local costs.
Each charged challenge owns a disjoint public block, pays its first node,
and leaves any extra coefficient charge in the public budget. -/
theorem public_path (off : s.placement.integer = none)
    (fit : Fits u (selected s).compressed) (path : Path p) :
    let b := selected s
    atNode u b.compressed =
      onDraw u (fun j => lookup (Configured.publicNodes s) (b.rep j)) ∧
    (∀ c ∈ Cut.paid path, ∃ row,
      (Configured.publicNodes s)[b.rep (phasePosition u c)]? = some row ∧
        atNode u b.compressed c = row.price.error) ∧
    (∀ c ∈ Cut.paid path, ∀ r ∈ b.block (phasePosition u c),
      r < (Configured.publicNodes s).length) ∧
    (∀ c ∈ Cut.paid path, ∀ d ∈ Cut.paid path, c ≠ d →
      Disjoint (b.block (phasePosition u c)) (b.block (phasePosition u d))) ∧
    (∑ c ∈ challengeNodesOn oracleRoles p path, atNode u b.compressed c) +
      b.unused ≤ Configured.publicError s := by
  intro b
  obtain ⟨_, _, full⟩ := selection i a off
  rw [Configured.publicError, full]
  exact ⟨b.reindex u, fun c hc => b.paid_lookup u fit c hc.2,
    fun c hc => (b.paid_block u fit c hc.2).2,
    fun _ hc _ hd ne => b.paid_disjoint u fit path hc hd ne, b.path_le u fit path⟩

/-- The initial sheet message contributes no charge. The unchanged replay
total bounds the compressed path even with the spare price added back. -/
theorem withSheets_replay (off : s.placement.integer = none)
    (fit : Fits u (selected s).compressed) (path : Path (withSheetsSpec s p)) :
    (∑ c ∈ challengeNodesOn oracleRoles (withSheetsSpec s p) path,
      withSheetsError s (atNode u (selected s).compressed) c) +
        (selected s).unused ≤ (AdmittedShape.replay i a).ledgerError := by
  rw [← Configured.publicError_eq i a, ← public_balance i a off]
  exact add_le_add (PathBudget.withSheets_path_le s u _ fit path) le_rfl

end Public

end BinaryJoltQed.Piop.Composition.Epoch1.RowBlocks
