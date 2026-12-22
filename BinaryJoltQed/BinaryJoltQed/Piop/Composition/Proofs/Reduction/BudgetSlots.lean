import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BindOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows

/-!
# Public challenge prices through the grouped slot return

The value point always consumes one row. The response selects either a stop,
which may leave the whole suffix unused, or the gather. Only an earlier load
has a separate triple. The closing coefficients and lanes share a draw and
the slot mix starts the virtual prefix. The continuation restarts at row zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.BudgetSlots

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open PathBudget (Fits atNode)
open Router.Slots (Errors)
open Router.Slots.Virtual (nilProtocolSpec nilRoundError batchProtocolSpec batchRoundError
  prefixRoundError)
open Memory.Bytecode.HostComposition (errors)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open Commitment (closingChild closingSpec closingUniform closingSpecUniform)
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open Reduce.Ports.StraddleFamily (headerFamily)
open VirtualOperands (ExitShape)
open Classical

variable {p q : OracleProtocolSpec} {ns : List Ledger.Epoch1.Node} {ready : Prop}
    {s : Spec.Epoch1.Shape} {f : Family}

/-- Fit propagates from the tail. The pointwise equation holds even without
that premise, preserving both deterministic draws and missing-row penalties. -/
abbrev Split (ready : Prop) (u : Choreo.UniformChallenges p)
    (ns : List Ledger.Epoch1.Node) (rate : Errors p) : Prop :=
  (ready → Fits u ns) ∧ atNode u ns = rate

private theorem start (u : Choreo.UniformChallenges q) (ns : List Ledger.Epoch1.Node) :
    Split (Fits u ns) u ns (atNode u ns) := ⟨id, rfl⟩

private theorem replaceUniform {u : Choreo.UniformChallenges p} {rate : Errors p}
    (w : Choreo.UniformChallenges p) (h : Split ready u ns rate) :
    Split ready w ns rate := by
  obtain ⟨fit, price⟩ := PathBudget.uniform_independent w u ns
  exact ⟨fun ok => fit.mpr (h.1 ok), price.trans h.2⟩

/-- Charge one vector at its root. Every later challenge keeps its own rate. -/
def drawRate (X : Type) (rate : ℝ≥0∞) (rest : Errors p) :
    Errors (OracleProtocolSpec.challenge X p) := by
  rintro ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩
  · exact rate
  · exact rest ⟨c, hc⟩

/-- A sender selects the remaining prices without consuming a ledger row. -/
def reply {X : Type} (next : X → OracleProtocolSpec) (rest : ∀ x, Errors (next x)) :
    Errors (OracleProtocolSpec.message X next) := by
  rintro ⟨_ | ⟨x, c⟩, hc⟩
  · exact nomatch hc
  · exact rest x ⟨c, hc⟩

private theorem draw_split {X : Type} [SampleableType X] {u : Choreo.UniformChallenges p}
    {rest : Errors p} (charged : ¬ Subsingleton X) (n : Ledger.Epoch1.Node)
    (h : Split ready u ns rest) :
    Split ready (@Choreo.UniformChallenges.challenge X inferInstance p u)
      (n :: ns) (drawRate X n.price.error rest) := by
  constructor
  · intro ok
    rw [Fits, ite_eq_right charged]
    exact ⟨Nat.succ_pos _, h.1 ok⟩
  · rw [← h.2]
    funext c
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩
    · change (if Subsingleton X then 0 else PathBudget.lookup (n :: ns) 0) = n.price.error
      rw [ite_eq_right charged]
      rfl
    · have step (k : ℕ) :
          PathBudget.lookup (n :: ns) ((if Subsingleton X then 0 else 1) + k) =
            PathBudget.lookup ns k := by
        rw [ite_eq_right charged, Nat.add_comm 1 k]
        simp only [PathBudget.lookup, List.getElem?_cons_succ]
      unfold atNode PathBudget.onDraw
      rw [phasePosition, step]
      rfl

private theorem reply_split {X : Type} (next : X → OracleProtocolSpec)
    (v : ∀ x, Choreo.HasUniformChallenges (next x)) (rest : ∀ x, Errors (next x))
    (h : ∀ x, Split ready (v x).uniform ns (rest x)) :
    Split ready (@Choreo.HasUniformChallenges.message X next v).uniform ns
      (reply next rest) := by
  refine ⟨fun ok x => (h x).1 ok, ?_⟩
  funext c
  rcases c with ⟨_ | ⟨x, c⟩, hc⟩
  · exact nomatch hc
  · exact congrFun (h x).2 ⟨c, hc⟩

private theorem stopped (ready : Prop) (ns : List Ledger.Epoch1.Node) :
    Split ready Choreo.UniformChallenges.done ns (fun _ => 0) :=
  ⟨fun _ => trivial, funext fun c => c.val.elim⟩

private theorem block {rows : List PublicRows.Row} {u : Choreo.UniformChallenges q}
    {rest : Errors q} {rate : Errors p} (w : Choreo.UniformChallenges (p.append fun _ => q))
    (draws : BinaryDraws p rows) (priced : BinaryDraws.price rows = rate)
    (h : Split ready u ns rest) :
    Split ready w (rows.map Prod.snd ++ ns) (errors (p := p) rate rest) := by
  refine ⟨fun ok => PathBudget.prepend_binary u w rows ns draws (h.1 ok), ?_⟩
  rw [PathBudget.atNode_prepend_binary u w draws ns, priced, h.2]

private theorem binary_lookup {rows : List PublicRows.Row} (draws : BinaryDraws p rows)
    (c : ChallengeNode oracleRoles p) :
    BinaryDraws.price rows c =
      ((rows[before c]?).map fun row => row.2.price.error).getD ⊤ := by
  obtain ⟨row, found, _, paid⟩ := draws.price_at c
  rw [(draws.sample_at c).1] at found
  simp only [paid, found, Option.map_some, Option.getD_some]

/-- The point row charges the record coordinates and the six or seven value
coordinates together. Even capacity one has a nonsingleton value point. -/
private theorem point_split (i : Spec.Epoch1.Instance s) (f : Family)
    (next : Message f → OracleProtocolSpec) (v : ∀ m, Choreo.HasUniformChallenges (next m))
    (rest : ∀ m, Errors (next m)) (h : ∀ m, Split ready (v m).uniform ns (rest m)) :
    Split ready
      (@Choreo.HasUniformChallenges.challenge (Point i.frame f) inferInstance _
        (@Choreo.HasUniformChallenges.message (Message f) next v)).uniform
      ((PublicRows.valueRow (headerFamily f) (Nat.clog 2 (PublicRows.ranks s f))).2 :: ns)
      (drawRate (Point i.frame f) (nodeError (i.frame.logRecords f + f.valueBits))
        (reply next rest)) := by
  have pos : 0 < i.frame.logRecords f + f.valueBits := by
    cases f <;> exact Nat.succ_pos _
  have rate : (PublicRows.valueRow (headerFamily f)
      (Nat.clog 2 (PublicRows.ranks s f))).2.price.error =
        nodeError (i.frame.logRecords f + f.valueBits) := by cases f <;> rfl
  rw [← rate]
  exact draw_split (BinarySample.vector pos).charged
    (PublicRows.valueRow (headerFamily f) (Nat.clog 2 (PublicRows.ranks s f))).2
    (reply_split next v rest h)

/-- The final coefficients are drawn only under a successfully decoded response.
The price on the grouped child is the one used by the slot certificate. -/
def closingRate (f : Family) (e : ExitShape) (rest : Errors q) :
    (answer : Option (ValueFields F128)) → Errors (closingChild e q answer)
  | none => fun _ => 0
  | some _ => errors (p := FinalGather.groupedSpec e) (FinalGather.charges f e) rest

def closingPrice (frame : PlacedHeader) (f : Family) (rest : Errors q) :
    Errors (closingSpec frame f q) :=
  drawRate (Point frame f) (nodeError (frame.logRecords f + f.valueBits))
    (reply (fun m : Message f => closingChild (families frame).exitShape q (decode f m))
      fun m => closingRate f (families frame).exitShape rest (decode f m))

/-- Expose both inputs to the checked point and response rules. -/
theorem closing_children (frame : PlacedHeader) (f : Family) (rest : Errors q) :
    let rate := closingPrice frame f rest
    rate ⟨.inl ⟨⟩, rfl⟩ = nodeError (frame.logRecords f + f.valueBits) ∧
    ∀ (x : Point frame f) (m : Message f),
      errChild oracleRoles (errChild oracleRoles rate x) m =
        closingRate f (families frame).exitShape rest (decode f m) :=
  ⟨rfl, fun _ _ => rfl⟩

variable (i : Spec.Epoch1.Instance s)

private theorem closing_block
    (draws : BinaryDraws (FinalGather.groupedSpec (families i.frame).exitShape)
      (FinalGather.rows f))
    (u : Choreo.UniformChallenges q) (w : Choreo.UniformChallenges (closingSpec i.frame f q))
    (ns : List Ledger.Epoch1.Node) :
    Split (Fits u ns) w ((PublicRows.closingRows s f).map Prod.snd ++ ns)
      (closingPrice i.frame f (atNode u ns)) := by
  let : Choreo.HasUniformChallenges q := ⟨u⟩
  let e := (families i.frame).exitShape
  have branch (answer : Option (ValueFields F128)) :
      Split (Fits u ns) (closingUniform e q answer).uniform
        ((FinalGather.rows f).map Prod.snd ++ ns) (closingRate f e (atNode u ns) answer) := by
    cases answer with
    | none => exact stopped _ _
    | some sent =>
      have priced : BinaryDraws.price (s := FinalGather.groupedSpec e) (FinalGather.rows f) =
          FinalGather.charges f e := funext (binary_lookup draws)
      exact block (p := FinalGather.groupedSpec e) (q := q)
        (closingUniform e q (some sent)).uniform draws priced (start u ns)
  exact replaceUniform w (point_split i f
    (fun m => closingChild e q (decode f m)) (fun m => closingUniform e q (decode f m))
    (fun m => closingRate f e (atNode u ns) (decode f m)) (fun m => branch (decode f m)))

/-- Closing load, store alone, or store after a checked load. The rates still
apply to all messages at this point, independently of the supplied history. -/
theorem closing (a : Auxiliary) (history : FinalGather.History i.frame f)
    (u : Choreo.UniformChallenges q) (w : Choreo.UniformChallenges (closingSpec i.frame f q))
    (ns : List Ledger.Epoch1.Node) :
    Split (Fits u ns) w ((PublicRows.closingRows s f).map Prod.snd ++ ns)
      (closingPrice i.frame f (atNode u ns)) := by
  obtain ⟨_, _, _, _, _, _, _, draws, _⟩ := FinalGather.prices i a rfl history
  exact closing_block i draws u w ns

/-- On the successful child the five-field draw, the mix and the seventeen
rounds together cost 36 units. The remainder is the actual suffix path,
which may stop short of the end of its budget. -/
theorem grouped_path (a : Auxiliary) (history : FinalGather.History i.frame f)
    (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (ActualGather.together (families i.frame).exitShape q))
    (ns : List Ledger.Epoch1.Node)
    (path : Path (ActualGather.together (families i.frame).exitShape q)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      atNode w ((FinalGather.rows f).map Prod.snd ++ ns) c) =
      nodeError 36 + ∑ c ∈ challengeNodesOn oracleRoles q
        (Path.split (FinalGather.groupedSpec (families i.frame).exitShape) (fun _ => q) path).2,
          atNode u ns c := by
  obtain ⟨_, _, _, _, _, _, _, draws, _, paths⟩ := FinalGather.prices i a rfl history
  let p := FinalGather.groupedSpec (families i.frame).exitShape
  have priced : BinaryDraws.price (s := p) (FinalGather.rows f) =
      FinalGather.charges f (families i.frame).exitShape := funext (binary_lookup draws)
  rw [PathBudget.atNode_prepend_binary u w draws ns, priced, errors,
    sum_challengeNodesOn_combineDraw]
  exact congrArg₂ (fun x y : ℝ≥0∞ => x + y) (paths (Path.split p (fun _ => q) path).1).2 rfl

/-- The nonclosing load uses a standalone triple before the store point.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
def earlierRate (rest : Errors q) :
    (answer : Option (ValueFields F128)) → Errors (afterSpec q answer)
  | none => fun _ => 0
  | some _ => drawRate (Fin 3 → F128) (nodeError 1) rest

def earlierPrice (frame : PlacedHeader) (rest : Errors q) :
    Errors (oneSpec frame .load q) :=
  drawRate (Point frame .load) (nodeError (frame.logRecords .load + 6))
    (reply (fun m : Message .load => afterSpec q (decode .load m))
      fun m => earlierRate rest (decode .load m))

theorem earlier_children (frame : PlacedHeader) (rest : Errors q) :
    let rate := earlierPrice frame rest
    rate ⟨.inl ⟨⟩, rfl⟩ = nodeError (frame.logRecords .load + 6) ∧
    (∀ (x : Point frame .load) (m : Message .load),
      errChild oracleRoles (errChild oracleRoles rate x) m = earlierRate rest (decode .load m)) ∧
    ∀ sent,
      let triple := earlierRate rest (some sent)
      triple ⟨.inl ⟨⟩, rfl⟩ = nodeError 1 ∧
      ∀ z, errChild oracleRoles triple z = rest :=
  ⟨rfl, fun _ _ => rfl, fun _ => ⟨rfl, fun _ => rfl⟩⟩

theorem earlier {u : Choreo.UniformChallenges q} {rest : Errors q}
    (w : Choreo.UniformChallenges (oneSpec i.frame .load q)) (tail : Split ready u ns rest) :
    Split ready w ((PublicRows.earlierLoad s).map Prod.snd ++ ns) (earlierPrice i.frame rest) := by
  let : Choreo.HasUniformChallenges q := ⟨u⟩
  let gather : Ledger.Epoch1.Node := ⟨.draw (.straddleGather .load) 0, .binary 1⟩
  have branch (answer : Option (ValueFields F128)) :
      Split ready (afterUniform q answer).uniform (gather :: ns) (earlierRate rest answer) := by
    cases answer with
    | none => exact stopped _ _
    | some _ => exact draw_split (BinarySample.vector (by decide : 0 < 3)).charged gather tail
  exact replaceUniform w (point_split i .load
    (fun m => afterSpec q (decode .load m)) (fun m => afterUniform q (decode .load m))
    (fun m => earlierRate rest (decode .load m)) (fun m => branch (decode .load m)))

/-- Reservation alone fixes the two-family budget. In particular, pricing
the continuation of the load does not require postulating a checked sample. -/
theorem both (a : Auxiliary) (store : i.frame.ranks .store ≠ 0)
    (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (oneSpec i.frame .load (closingSpec i.frame .store q)))
    (ns : List Ledger.Epoch1.Node) :
    Split (Fits u ns) w
      ((PublicRows.earlierLoad s ++ PublicRows.closingRows s .store).map Prod.snd ++ ns)
      (earlierPrice i.frame (closingPrice i.frame .store (atNode u ns))) := by
  let : Choreo.HasUniformChallenges q := ⟨u⟩
  have last := (AdmittedShape.closing_iff i a .store).mpr ⟨store, by intro h; cases h⟩
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, draws, _⟩ :=
    grouped_mix_slot_ledger _ _ last (families i.frame).exitShape
  rw [List.map_append, List.append_assoc]
  exact earlier i w (closing_block i (f := .store) draws u
    (closingSpecUniform i.frame .store q).uniform ns)

section Plain

open private PathBudget.nil_degrees from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget
open private CrossingRegistration.lookup_rate CrossingRegistration.prefix_rate from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.LedgerPrefix
open private Configured.LinkProof.end_charge from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

private theorem nil_rows : PublicRows.plainRows false = PathBudget.nilRows := by
  rw [PathBudget.nilRows, Ledger.Epoch1.Window.nodes, PathBudget.nil_degrees]
  rfl

/-- With M coverage but no crossing, the lanes have their own two-field
draw. Its child has the same virtual prefix prices as a closing gather. -/
theorem batch_price (e : ExitShape) :
    BinaryDraws.price (s := batchProtocolSpec e) (PublicRows.plainRows true) =
      batchRoundError e := by
  have draws := PublicRows.prefixed_draws e
  have rates : ((PublicRows.plainRows true).map fun row => row.2.price.error) =
      nodeError 1 :: nodeError 1 :: List.replicate 17 (nodeError 2) := by rfl
  funext c
  rw [binary_lookup draws c, CrossingRegistration.lookup_rate draws rates c]
  rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, hc⟩
  · exact nodeError_one
  · exact (Configured.LinkProof.end_charge (prefixRoundError e)
      (fun j => if 1 + j < 2 then nodeError 1 else nodeError 2)
      (CrossingRegistration.prefix_rate e) ⟨child, hc⟩).symm

/-- Select the certificate for the actual plain slot tree after coverage. -/
def plainPrice (e : ExitShape) :
    (hasM : Bool) → Errors (if hasM then batchProtocolSpec e else nilProtocolSpec)
  | false => nilRoundError
  | true => batchRoundError e

private theorem plain (e : ExitShape) (hasM : Bool) (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges
      (FreeM.append (if hasM then batchProtocolSpec e else nilProtocolSpec) fun _ => q))
    (ns : List Ledger.Epoch1.Node) :
    Split (Fits u ns) w ((PublicRows.plainRows hasM).map Prod.snd ++ ns)
      (errors (p := if hasM then batchProtocolSpec e else nilProtocolSpec)
        (plainPrice e hasM) (atNode u ns)) := by
  cases hasM with
  | false =>
    rw [nil_rows]
    exact block (p := nilProtocolSpec) w PathBudget.nil_draws PathBudget.nil_price (start u ns)
  | true =>
    exact block (p := batchProtocolSpec e) w (PublicRows.prefixed_draws e)
      (batch_price e) (start u ns)

end Plain

/-- Transport prices along exactly the equality used by the exchange script. -/
def along (eq : p = q) (rate : Errors q) : Errors p :=
  cast (congrArg Errors eq.symm) rate

private theorem along_split (eq : p = q) (w : Choreo.UniformChallenges p)
    {rate : Errors q} (h : ∀ v : Choreo.UniformChallenges q, Split ready v ns rate) :
    Split ready w ns (along eq rate) := by
  subst q
  exact h w

/-- Price the entire exchange from reservation, even if the live count is zero.
The tail is used only beyond the slot return.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def wirePrice (frame : PlacedHeader) (rest : Errors q) : Errors (GroupedSlots.wire frame q) :=
  if l : frame.ranks .load = 0 then
    if st : frame.ranks .store = 0 then
      along (GroupedSlots.wire_neither frame q l st)
        (errors (p := GroupedSlots.bare frame)
          (plainPrice (families frame).exitShape frame.placement.integer.isSome) rest)
    else along (GroupedSlots.wire_store frame q l st) (closingPrice frame .store rest)
  else if st : frame.ranks .store = 0 then
    along (GroupedSlots.wire_load frame q l st) (closingPrice frame .load rest)
  else along (GroupedSlots.wire_both frame q l st)
    (earlierPrice frame (closingPrice frame .store rest))

/-- All four masks at the public cut immediately after any M coverage.
No message, sampler outcome or successful check is required to choose a mask. -/
theorem wire (a : Auxiliary) (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (GroupedSlots.wire i.frame q)) (ns : List Ledger.Epoch1.Node) :
    Split (Fits u ns) w ((PublicRows.slotRows s).map Prod.snd ++ ns)
      (wirePrice i.frame (atNode u ns)) := by
  rw [PublicRows.slotRows, wirePrice]
  by_cases l : PublicRows.ranks s .load = 0
  · rw [ite_eq_left l, dite_eq_left (show i.frame.ranks .load = 0 from l)]
    by_cases st : PublicRows.ranks s .store = 0
    · rw [ite_eq_left st, dite_eq_left (show i.frame.ranks .store = 0 from st)]
      refine along_split (GroupedSlots.wire_neither i.frame q l st) w fun v => ?_
      exact plain (families i.frame).exitShape s.placement.integer.isSome u v ns
    · rw [ite_eq_right st, dite_eq_right (show i.frame.ranks .store ≠ 0 from st)]
      exact along_split (GroupedSlots.wire_store i.frame q l st) w fun v =>
        closing i a (.storeOnly l st) u v ns
  · rw [ite_eq_right l, dite_eq_right (show i.frame.ranks .load ≠ 0 from l)]
    by_cases st : PublicRows.ranks s .store = 0
    · rw [ite_eq_left st, dite_eq_left (show i.frame.ranks .store = 0 from st)]
      exact along_split (GroupedSlots.wire_load i.frame q l st) w fun v =>
        closing i a (.loadOnly l st) u v ns
    · rw [ite_eq_right st, dite_eq_right (show i.frame.ranks .store ≠ 0 from st)]
      exact along_split (GroupedSlots.wire_both i.frame q l st) w fun v =>
        both i a st u v ns

/-- Without M coverage the outer batch leads directly into the exchange.
The only budget premise left is fit from the cycle batch onwards. -/
theorem public_noM (a : Auxiliary) (off : s.placement.integer = none)
    (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (OuterBind.spec s (GroupedSlots.wire i.frame q))) :
    let later := PublicRows.later (AdmittedShape.replay i a)
    Split (Fits u later) w (Configured.publicNodes s)
      (errors (p := IndexedOuter.spec s) (BinaryDraws.price (PublicRows.outerRows s))
        (wirePrice i.frame (atNode u later))) := by
  intro later
  let : Choreo.HasUniformChallenges q := ⟨u⟩
  have slots := wire i a u (GroupedSlots.wireUniform i.frame q).uniform later
  rw [PublicRows.noM i a off, List.map_append, List.append_assoc]
  exact block (p := IndexedOuter.spec s) w (PublicRows.outer_draws s) rfl slots

open SheetExtraction (withSheetsSpec withSheetsError)

/-- The original sheet commitment consumes no row. A done continuation
satisfies the fit premise for every list of unused cycle and opening rows. -/
theorem withSheets_noM (a : Auxiliary) (off : s.placement.integer = none)
    (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (OuterBind.spec s (GroupedSlots.wire i.frame q)))
    (tail : Fits u (PublicRows.later (AdmittedShape.replay i a)))
    (path : Path (withSheetsSpec s (OuterBind.spec s (GroupedSlots.wire i.frame q)))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      withSheetsError s (errors (p := IndexedOuter.spec s) (BinaryDraws.price (PublicRows.outerRows s))
        (wirePrice i.frame (atNode u (PublicRows.later (AdmittedShape.replay i a))))) c) ≤
      Configured.publicError s := by
  obtain ⟨fit, price⟩ := public_noM i a off u w
  rw [← price]
  exact PathBudget.withSheets_path_le s w _ (fit tail) path

end BinaryJoltQed.Piop.Composition.Epoch1.BudgetSlots
