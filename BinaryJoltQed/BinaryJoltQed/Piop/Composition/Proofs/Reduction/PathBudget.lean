import BinaryJoltQed.Piop.Composition.Defs.Protocol
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AppendPrice
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SheetExtraction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.VectorPrice

/-!
# Prefix budgets for epoch-1 challenge paths

A branch can stop at a rejected message. Its charged positions still form an initial
interval, with each position visited exactly once. Singleton draws remain in the
protocol tree and do not advance the position. The bound uses no acceptance test.

`Fits` certifies space for the draws. Identifying the ordered events, sample types
and local errors of the full public continuation remains a separate obligation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PathBudget

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Ledger Ledger.Epoch1
open Classical

variable {p : OracleProtocolSpec}

/-- Each message chooses a child with the same available rows. Only a receiver
with more than one possible outcome must have a first row and remove it.
A terminal branch can leave any number of unused rows. -/
def Fits : {s : OracleProtocolSpec} → Choreo.UniformChallenges s →
    List Ledger.Epoch1.Node → Prop
  | _, .done, _ => True
  | _, .message _ next, ns => ∀ x, Fits (next x) ns
  | _, .oracle _ _ next, ns => Fits next ns
  | _, @Choreo.UniformChallenges.challenge X _ _ next, ns =>
    if Subsingleton X then Fits next ns else 0 < ns.length ∧ Fits next ns.tail

/-- A missing row is prohibitively expensive, even for a draw of zero loss. -/
def lookup (ns : List Ledger.Epoch1.Node) (i : ℕ) : ℝ≥0∞ :=
  (ns[i]?.map fun n => n.price.error).getD ⊤

/-- Apply a function of the charged position, skipping deterministic challenges. -/
def onDraw {M : Type} [Zero M] (u : Choreo.UniformChallenges p) (f : ℕ → M)
    (c : ChallengeNode oracleRoles p) : M :=
  if Subsingleton ((challengeSpec oracleRoles p).Range c) then 0 else f (phasePosition u c)

/-- A whole vector takes one price, irrespective of its number of coordinates. -/
def atNode (u : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node)
    (c : ChallengeNode oracleRoles p) : ℝ≥0∞ :=
  onDraw u (lookup ns) c

/-- Structural fit is equivalent to safe indexing at all charged nodes. This
includes nodes whose remaining message types might have no inhabitants. -/
theorem fits_iff (u : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node) :
    Fits u ns ↔ ∀ c : ChallengeNode oracleRoles p,
      ¬ Subsingleton ((challengeSpec oracleRoles p).Range c) →
        phasePosition u c < ns.length := by
  induction u generalizing ns with
  | done =>
    exact ⟨fun _ c => c.val.elim, fun _ => trivial⟩
  | message _ _ ih =>
    constructor
    · rintro h ⟨_ | ⟨x, c⟩, hc⟩
      · exact nomatch hc
      · exact (ih x ns).mp (h x) ⟨c, hc⟩
    · intro h x
      exact (ih x ns).mpr fun c => h ⟨.inr ⟨x, c.val⟩, c.property⟩
  | oracle _ _ _ ih =>
    constructor
    · rintro h ⟨_ | ⟨⟨⟩, c⟩, hc⟩
      · exact nomatch hc
      · exact (ih ns).mp h ⟨c, hc⟩
    · intro h
      exact (ih ns).mpr fun c => h ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩
  | challenge X next ih =>
    rw [Fits]
    by_cases single : Subsingleton X
    · rw [ite_eq_left single]
      constructor
      · rintro h ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩ charged
        · exact (charged single).elim
        · rw [phasePosition, ite_eq_left single, Nat.zero_add]
          exact (ih ns).mp h ⟨c, hc⟩ charged
      · intro h
        refine (ih ns).mpr fun c charged => ?_
        have bound : (if Subsingleton X then 0 else 1) + phasePosition next c < ns.length :=
          h ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩ charged
        rw [ite_eq_left single, Nat.zero_add] at bound
        exact bound
    · rw [ite_eq_right single]
      constructor
      · rintro ⟨pos, fit⟩ ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩ charged
        · exact pos
        · have bound := (ih ns.tail).mp fit ⟨c, hc⟩ charged
          rw [phasePosition, ite_eq_right single]
          rw [List.length_tail] at bound
          omega
      · intro h
        refine ⟨h ⟨.inl ⟨⟩, rfl⟩ single, (ih ns.tail).mpr fun c charged => ?_⟩
        have bound : (if Subsingleton X then 0 else 1) + phasePosition next c < ns.length :=
          h ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩ charged
        rw [ite_eq_right single] at bound
        rw [List.length_tail]
        omega

/-- A compositional uniform sampler and a directly constructed sampler on
the same tree give identical positions. No equality of sampler data is needed. -/
theorem uniform_independent (u v : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node) :
    (Fits u ns ↔ Fits v ns) ∧ atNode u ns = atNode v ns := by
  have same (c : ChallengeNode oracleRoles p) : phasePosition u c = phasePosition v c :=
    (before_eq u c).symm.trans (before_eq v c)
  constructor
  · simp only [fits_iff, same]
  · funext c
    simp only [atNode, onDraw, same]

/-- A charged node reads the actual row at its position, including its identifier. -/
theorem lookup_safe {u : Choreo.UniformChallenges p} {ns : List Ledger.Epoch1.Node}
    (fit : Fits u ns) (c : ChallengeNode oracleRoles p)
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles p).Range c)) :
    ∃ n, ns[phasePosition u c]? = some n ∧ atNode u ns c = n.price.error := by
  have found := List.getElem?_eq_getElem ((fits_iff u ns).mp fit c charged)
  refine ⟨_, found, ?_⟩
  simp only [atNode, onDraw, ite_eq_right charged, lookup, found, Option.map_some, Option.getD_some]

/-- A singleton receiver has no cost, including when there is no next row. -/
theorem deterministic (u : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node)
    (c : ChallengeNode oracleRoles p)
    (single : Subsingleton ((challengeSpec oracleRoles p).Range c)) :
    atNode u ns c = 0 := by
  simp only [atNode, onDraw, ite_eq_left single]

/-- Every path consumes an initial interval. The same cut works for every
weight function, so equal prices cannot hide duplicated or skipped positions. -/
theorem path_prefix (u : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node)
    (h : Fits u ns) (path : Path p) :
    ∃ k ≤ ns.length, ∀ (M : Type) [AddCommMonoid M] (f : ℕ → M),
      (∑ c ∈ challengeNodesOn oracleRoles p path, onDraw u f c) =
        ∑ i ∈ Finset.range k, f i := by
  induction u generalizing ns with
  | done =>
    refine ⟨0, Nat.zero_le _, ?_⟩
    intro M _ f
    simp [OracleProtocolSpec.done, challengeNodesOn]
  | message _ _ ih =>
    obtain ⟨x, path⟩ := path
    obtain ⟨k, bound, total⟩ := ih x ns (h x) path
    refine ⟨k, bound, ?_⟩
    intro M _ f
    rw [sum_challengeNodesOn_sender rfl]
    exact total M f
  | oracle _ _ _ ih =>
    obtain ⟨⟨⟩, path⟩ := path
    obtain ⟨k, bound, total⟩ := ih ns h path
    refine ⟨k, bound, ?_⟩
    intro M _ f
    rw [sum_challengeNodesOn_sender rfl]
    exact total M f
  | @challenge X _ rest next ih =>
    obtain ⟨⟨⟩, path⟩ := path
    rw [Fits] at h
    by_cases single : Subsingleton X
    · rw [ite_eq_left single] at h
      obtain ⟨k, bound, total⟩ := ih ns h path
      refine ⟨k, bound, ?_⟩
      intro M _ f
      rw [sum_challengeNodesOn_receiver rfl]
      change (if Subsingleton X then 0 else f 0) +
        (∑ c ∈ challengeNodesOn oracleRoles rest path,
          onDraw next (fun i => f ((if Subsingleton X then 0 else 1) + i)) c) = _
      rw [ite_eq_left single, zero_add]
      simp only [ite_eq_left single, Nat.zero_add]
      exact total M f
    · rw [ite_eq_right single] at h
      obtain ⟨pos, tail⟩ := h
      obtain ⟨k, bound, total⟩ := ih ns.tail tail path
      rw [List.length_tail] at bound
      refine ⟨k + 1, by omega, ?_⟩
      intro M _ f
      rw [sum_challengeNodesOn_receiver rfl]
      change (if Subsingleton X then 0 else f 0) +
        (∑ c ∈ challengeNodesOn oracleRoles rest path,
          onDraw next (fun i => f ((if Subsingleton X then 0 else 1) + i)) c) = _
      simp only [ite_eq_right single, Nat.one_add]
      rw [Finset.sum_range_succ', add_comm]
      exact congrArg (· + f 0) (total M (fun i => f (i + 1)))

private theorem sum_lookup (ns : List Ledger.Epoch1.Node) :
    (∑ i ∈ Finset.range ns.length, lookup ns i) = (ns.map fun n => n.price.error).sum := by
  induction ns with
  | nil => simp
  | cons n ns ih =>
    rw [List.length_cons, Finset.sum_range_succ', List.map_cons, List.sum_cons, add_comm]
    simp only [lookup, List.getElem?_cons_succ] at ih ⊢
    exact congrArg (n.price.error + ·) ih

/-- All typed paths fit the single ledger, including paths ending at a rejection. -/
theorem path_le (u : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node)
    (h : Fits u ns) (path : Path p) :
    (∑ c ∈ challengeNodesOn oracleRoles p path, atNode u ns c) ≤
      (ns.map fun n => n.price.error).sum := by
  obtain ⟨k, bound, total⟩ := path_prefix u ns h path
  rw [← sum_lookup]
  exact (total ℝ≥0∞ (lookup ns)).le.trans (Finset.sum_le_sum_of_subset (Finset.range_mono bound))

/-- Every position below the cut has a unique charged preimage. A later
position has none, even if the ledger still contains the corresponding row. -/
theorem positions (u : Choreo.UniformChallenges p) (ns : List Ledger.Epoch1.Node)
    (fit : Fits u ns) (path : Path p) :
    ∃ k ≤ ns.length, ∀ i : ℕ,
      ((challengeNodesOn oracleRoles p path).filter fun c =>
        ¬ Subsingleton ((challengeSpec oracleRoles p).Range c) ∧ phasePosition u c = i).card =
          if i < k then 1 else 0 := by
  obtain ⟨k, bound, total⟩ := path_prefix u ns fit path
  refine ⟨k, bound, fun i => ?_⟩
  have hits := total ℕ (fun j => if j = i then 1 else 0)
  simp only [Finset.sum_ite_eq', Finset.mem_range] at hits
  have test (c : ChallengeNode oracleRoles p) :
      onDraw u (fun j => if j = i then (1 : ℕ) else 0) c =
        if ¬ Subsingleton ((challengeSpec oracleRoles p).Range c) ∧ phasePosition u c = i
        then 1 else 0 := by
    by_cases one : Subsingleton ((challengeSpec oracleRoles p).Range c) <;> simp [onDraw, one]
  simp only [test, Finset.sum_boole, Nat.cast_id] at hits
  exact hits

section Sheets

open SheetExtraction

/-- The initial oracle send leaves every charge at its original position. -/
theorem withSheets_atNode (s : Spec.Epoch1.Shape) (u : Choreo.UniformChallenges p)
    (ns : List Ledger.Epoch1.Node) :
    atNode (.oracle s.Sheets (sheetInterface s) u) ns =
      withSheetsError s (atNode u ns) := by
  funext c
  rcases c with ⟨_ | ⟨⟨⟩, child⟩, hc⟩
  · exact nomatch hc
  · exact (withSheetsError_tail s (atNode u ns) ⟨child, hc⟩).symm

/-- The sheet commitment never spends a row. No soundness or completeness
hypothesis on the continuation is needed to bound its assigned prices. -/
theorem withSheets_path_le (s : Spec.Epoch1.Shape) (u : Choreo.UniformChallenges p)
    (ns : List Ledger.Epoch1.Node) (h : Fits u ns) (path : Path (withSheetsSpec s p)) :
    (∑ c ∈ challengeNodesOn oracleRoles (withSheetsSpec s p) path,
      withSheetsError s (atNode u ns) c) ≤ (ns.map fun n => n.price.error).sum := by
  rw [← withSheets_atNode]
  exact path_le (.oracle s.Sheets (sheetInterface s) u) ns h path

/-- Specialization to the replay ledger. Supplying the actual ordered schedule
for a public shape, and matching its local errors, are separate tasks. -/
theorem replay_path_le (s : Spec.Epoch1.Shape) (u : Choreo.UniformChallenges p)
    (r : ReplayShape) (h : Fits u r.nodes) (path : Path (withSheetsSpec s p)) :
    (∑ c ∈ challengeNodesOn oracleRoles (withSheetsSpec s p) path,
      withSheetsError s (atNode u r.nodes) c) ≤ r.ledgerError :=
  withSheets_path_le s u r.nodes h path

end Sheets

section Binary

variable {rows : List (ℕ × Ledger.Epoch1.Node)}

/-- On a binary schedule every receiver is charged. The local index counts
exactly the earlier nonsingleton draws, including on every message branch. -/
theorem binary_row (u : Choreo.UniformChallenges p) (draws : BinaryDraws p rows)
    (c : ChallengeNode oracleRoles p) :
    ∃ row, rows[phasePosition u c]? = some row ∧
      BinarySample ((challengeSpec oracleRoles p).Range c) row.1 ∧
      BinaryDraws.price rows c = row.2.price.error := by
  rw [← before_eq u c, ← (draws.sample_at c).1]
  exact draws.price_at c

/-- An arbitrary unused suffix is harmless on a fixed binary schedule. -/
theorem binary_fits_append (u : Choreo.UniformChallenges p) (draws : BinaryDraws p rows)
    (later : List Ledger.Epoch1.Node) : Fits u (rows.map Prod.snd ++ later) := by
  refine (fits_iff u _).mpr fun c _ => ?_
  obtain ⟨row, found, _⟩ := binary_row u draws c
  have lt : phasePosition u c < rows.length := (List.getElem?_eq_some_iff.mp found).choose
  rw [List.length_append, List.length_map]
  exact lt.trans_le (Nat.le_add_right _ _)

/-- The exact binary rows suffice without padding. -/
theorem binary_fits (u : Choreo.UniformChallenges p) (draws : BinaryDraws p rows) :
    Fits u (rows.map Prod.snd) := by
  simpa only [List.append_nil] using binary_fits_append u draws []

/-- Pointwise agreement with the local assignment. The lookup witnesses both
its width and its entry before the prices are compared. -/
theorem binary_price_append (u : Choreo.UniformChallenges p) (draws : BinaryDraws p rows)
    (later : List Ledger.Epoch1.Node) :
    atNode u (rows.map Prod.snd ++ later) = BinaryDraws.price rows := by
  funext c
  obtain ⟨row, found, sample, price⟩ := binary_row u draws c
  have lt : phasePosition u c < (rows.map Prod.snd).length := by
    rw [List.length_map]
    exact (List.getElem?_eq_some_iff.mp found).choose
  simp only [atNode, onDraw, ite_eq_right sample.charged, lookup, List.getElem?_append_left lt,
    List.getElem?_map, found, Option.map_some, Option.getD_some, price]

theorem binary_price (u : Choreo.UniformChallenges p) (draws : BinaryDraws p rows) :
    atNode u (rows.map Prod.snd) = BinaryDraws.price rows := by
  simpa only [List.append_nil] using binary_price_append u draws []

open Router.Cycles (ConfiguredOracles)
open Reduce.Cycles (TableView)

/-- The checked cycle fragment charges the actual link, batching, rounds and
crossing vector, for every reservation count. Later rows are left untouched. -/
theorem checked_cycle_budget {a : Admitted} {o : ConfiguredOracles a}
    {view : TableView a o.bundle} {placed : Placement view} {host : JoinHost a o}
    {shape : ReplayShape} (source : CycleSource host placed) (dims : CycleDimensions host shape)
    (u : Choreo.UniformChallenges source.checkedSpec) (later : List Ledger.Epoch1.Node) :
    let ns := (checkedCycleEvents shape).flatMap Event.nodes ++ later
    Fits u ns ∧ atNode u ns =
      CrossingRegistration.cycleWeightError source (nodeError (phaseLoss shape.linkGroups)) := by
  intro ns
  have draws := source.run_prices dims
  unfold ns
  rw [← cycleRows_nodes]
  exact ⟨binary_fits_append u draws later,
    (binary_price_append u draws later).trans (source.cycle_weight_error_eq dims).symm⟩

end Binary

section Coverage

open CrossingRegistration.AdmittedShape
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

/-- The membership point and the subsequent vector of endpoint and membership
coefficients. Both receivers exist even at one physical rank.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def coverageUniform (m e : ℕ) : Choreo.UniformChallenges (coverageProtocolSpec m e) :=
  @Choreo.UniformChallenges.challenge (Fin m → F128) inferInstance _
    (@Choreo.UniformChallenges.challenge (Fin (e + 2) → F128) inferInstance _ .done)

/-- The ledger omits the empty point but always prices the gather. -/
def coverageNodes (m : ℕ) : List Ledger.Epoch1.Node :=
  (if m = 0 then [] else [⟨.draw .membership 0, .binary m⟩]) ++
    [⟨.draw .gather 0, .binary 1⟩]

private theorem empty_point : Subsingleton (Fin 0 → F128) :=
  ⟨fun _ _ => funext fun i => Fin.elim0 i⟩

theorem coverage_fits (m e : ℕ) : Fits (coverageUniform m e) (coverageNodes m) := by
  have coeff := (BinarySample.vector (show 0 < e + 2 by omega)).charged
  cases m with
  | zero =>
    rw [coverageUniform, Fits, ite_eq_left empty_point, Fits, ite_eq_right coeff]
    exact ⟨Nat.succ_pos 0, trivial⟩
  | succ m =>
    rw [coverageUniform, Fits, ite_eq_right (BinarySample.vector (Nat.succ_pos m)).charged,
      Fits, ite_eq_right coeff]
    exact ⟨Nat.succ_pos 1, Nat.succ_pos 0, trivial⟩

/-- Pointwise equality to the actual coverage error, including the zero cost
of the empty point and the positive-width coefficient draw at position zero. -/
theorem coverage_price_eq (m e : ℕ) :
    atNode (coverageUniform m e) (coverageNodes m) = coverageRbrError m e := by
  have coeff := (BinarySample.vector (show 0 < e + 2 by omega)).charged
  funext c
  rcases c with ⟨⟨⟩ | ⟨⟨⟩, ⟨⟩ | ⟨⟨⟩, child⟩⟩, hc⟩
  · change (if Subsingleton (Fin m → F128) then 0 else lookup (coverageNodes m) 0) =
      nodeError m
    cases m with
    | zero => rw [ite_eq_left empty_point]; simp [nodeError]
    | succ m =>
      exact ite_eq_right (BinarySample.vector (Nat.succ_pos m)).charged
  · change (if Subsingleton (Fin (e + 2) → F128) then 0 else
      lookup (coverageNodes m) ((if Subsingleton (Fin m → F128) then 0 else 1) + 0)) =
        (Fintype.card F128 : ℝ≥0∞)⁻¹
    rw [ite_eq_right coeff, ← nodeError_one]
    cases m with
    | zero =>
      simp only [ite_eq_left empty_point]
      rfl
    | succ m =>
      simp only [ite_eq_right (BinarySample.vector (Nat.succ_pos m)).charged]
      rfl
  · cases child

/-- Obtain the rows from the admitted replay's slot input events. Only the row
decomposition of `coverage_price` is used, independently of its sum formula. -/
theorem admitted_coverage {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)
    {placement : Spec.IntegerPlacement} {b : Spec.BitzPlan}
    (hp : s.placement.integer = some placement) (hb : s.bitzPlan = some b) :
    let w := windows i placement b
    let events := coverageInputs (CrossingRegistration.AdmittedShape.replay i a)
    let ns := events.flatMap Event.nodes
    (∃ rest, (CrossingRegistration.AdmittedShape.replay i a).slotInputEvents = events ++ rest) ∧
      Fits (coverageUniform w.logRecords w.endpoints) ns ∧
      atNode (coverageUniform w.logRecords w.endpoints) ns =
        coverageRbrError w.logRecords w.endpoints := by
  intro w events ns
  obtain ⟨start, rows, _⟩ := coverage_price i a hp hb ⟨⟨⟩, ⟨⟩, ⟨⟩⟩
  have eq : ns = coverageNodes w.logRecords := by
    dsimp only [ns, events]
    rw [← cycleRows_nodes, rows]
    by_cases zero : (windows i placement b).logRecords = 0 <;>
      simp [coverageNodes, w, bridgeOf, zero]
  rw [eq]
  exact ⟨start, coverage_fits _ _, coverage_price_eq _ _⟩

end Coverage

section Crossing

open CrossingRegistration CrossingRegistration.AdmittedShape
open private squeeze_rows cycleRows_append from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-- With a store still to follow, a load has an ordinary three-field gather.
The check and absorb between the draws contribute no nodes. -/
theorem load_nodes (m : ℕ) :
    (exchange .load m false).flatMap Event.nodes =
      [⟨.draw (.straddleValue .load) 0, .binary (m + 6)⟩,
       ⟨.draw (.straddleGather .load) 0, .binary 1⟩] := by
  have pos : 0 < m + 6 := by omega
  have value := squeeze_rows (.straddleValue .load) (.phase 1) (group (.point (m + 6)) 0)
    rfl (group_coordinates (.point (m + 6)) 0) pos
  have loss : phaseLoss (group (.point (m + 6)) 0) = m + 6 := by
    simp [group, GroupKind.len, phaseLoss, GroupKind.loss, relationBit]
  rw [loss] at value
  rw [← cycleRows_nodes, exchange, cycleRows_append, cycleRows_append,
    straddleValueWidth, value]
  rfl

private theorem fits_draw {X : Type} [SampleableType X]
    {u : Choreo.UniformChallenges p} (charged : ¬ Subsingleton X)
    (n : Ledger.Epoch1.Node) {ns : List Ledger.Epoch1.Node} (fit : Fits u ns) :
    Fits (@Choreo.UniformChallenges.challenge X inferInstance p u) (n :: ns) := by
  rw [Fits, ite_eq_right charged]
  exact ⟨Nat.succ_pos _, fit⟩

/-- A nonclosing load can be put before any fitting store continuation.
Only a decoded response reaches that continuation, after paying for the gather. -/
theorem load_fits (frame : Spec.Epoch1.PlacedHeader) [u : Choreo.HasUniformChallenges p]
    (ns : List Ledger.Epoch1.Node) (fit : Fits u.uniform ns) :
    Fits (oneUniform frame .load p).uniform
      ((exchange .load (frame.logRecords .load) false).flatMap Event.nodes ++ ns) := by
  rw [load_nodes]
  let gather : Ledger.Epoch1.Node := ⟨.draw (.straddleGather .load) 0, .binary 1⟩
  have branch (answer : Option (Straddle.ValueFields F128)) :
      Fits (afterUniform p answer).uniform (gather :: ns) := by
    cases answer with
    | none => exact True.intro
    | some _ => exact fits_draw (not_subsingleton (Fin 3 → F128)) gather fit
  have pos : 0 < frame.logRecords .load + 6 := by omega
  have charged : ¬ Subsingleton (Point frame .load) := (BinarySample.vector pos).charged
  refine fits_draw charged _ ?_
  intro msg
  exact branch (decode .load msg)

/-- A rejecting response leaves only the value point on the path, even with
an arbitrary priced continuation. This is the actual dependent message branch.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem failed_load (frame : Spec.Epoch1.PlacedHeader) (tail : OracleProtocolSpec)
    [Choreo.HasUniformChallenges tail] (later : List Ledger.Epoch1.Node)
    (msg : Message .load) (bad : decode .load msg = none)
    (rest : Path (afterSpec tail (decode .load msg))) :
    let ns := (exchange .load (frame.logRecords .load) false).flatMap Event.nodes ++ later
    (∑ c ∈ challengeNodesOn oracleRoles (oneSpec frame .load tail) ⟨⟨⟩, msg, rest⟩,
      atNode (oneUniform frame .load tail).uniform ns c) =
        nodeError (frame.logRecords .load + 6) := by
  intro ns
  have empty : ∀ c : ChallengeNode oracleRoles (afterSpec tail (decode .load msg)), False := by
    rw [bad]
    exact fun c => c.val.elim
  have stopped : challengeNodesOn oracleRoles (afterSpec tail (decode .load msg)) rest = ∅ :=
    Finset.eq_empty_iff_forall_notMem.mpr fun c _ => (empty c).elim
  erw [sum_challengeNodesOn_receiver rfl, sum_challengeNodesOn_sender rfl,
    stopped, Finset.sum_empty, add_zero]
  change (if Subsingleton (Point frame .load) then 0 else lookup ns 0) = _
  have pos : 0 < frame.logRecords .load + 6 := by omega
  have charged : ¬ Subsingleton (Point frame .load) := (BinarySample.vector pos).charged
  unfold ns
  rw [ite_eq_right charged, load_nodes]
  rfl

/-- A concrete misaligned load on an admitted two-family replay. The budget
retains both exchanges. Neither the load coefficients nor the store are reached.
No price agreement for the split closing gather is inferred. -/
theorem rejected_exchange {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)
    (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store ≠ 0)
    (tail : OracleProtocolSpec) [Choreo.HasUniformChallenges tail] :
    let r := CrossingRegistration.AdmittedShape.replay i a
    let events := exchange .load (i.frame.logRecords .load) false ++
      exchange .store (i.frame.logRecords .store) true
    let msg : Message .load := ![1, 0, 0]
    let next := oneSpec i.frame .store tail
    r.slotInputEvents = coverageInputs r ++ events ∧
      bothSpec i.frame tail = oneSpec i.frame .load next ∧
      decode .load msg = none ∧
      ∃ rest : Path (afterSpec next (decode .load msg)),
        (∑ c ∈ challengeNodesOn oracleRoles (oneSpec i.frame .load next) ⟨⟨⟩, msg, rest⟩,
          atNode (oneUniform i.frame .load next).uniform (events.flatMap Event.nodes) c) =
            nodeError (i.frame.logRecords .load + 6) := by
  intro r events msg next
  obtain ⟨_, _, inputs, spec⟩ := both_occupied i a load store tail
  have bad : decode .load msg = none := by
    change Straddle.readValues .load [(1 : F128), 0, 0] = none
    simp [Straddle.readValues]
  have stopped : Nonempty (Path (afterSpec next (decode .load msg))) := by
    rw [bad]
    exact ⟨⟨⟩⟩
  obtain ⟨rest⟩ := stopped
  refine ⟨inputs, spec, bad, rest, ?_⟩
  unfold events
  rw [List.flatMap_append]
  exact failed_load i.frame next _ msg bad rest

end Crossing

end BinaryJoltQed.Piop.Composition.Epoch1.PathBudget
