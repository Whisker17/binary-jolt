import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Position.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Position.Native
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PathBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
import BinaryJoltQed.Piop.Composition.Proofs.Windows

/-!
# Prices of the original opening after the cycle reduction

The public cut counts ledger nodes through reduction. The cut in the typed
finish counts challenges of the reduction protocol. These offsets need not
coincide. The opening starts at local position zero in each representation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.WindowPrices

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1 Reduce.Cycles Openings
open Reduce.Ports.Epoch1 (crossingClaimCount)
open Router.Slots (Errors Checked)
open Memory.Bytecode.HostComposition (errors)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open PublicRows (Row rows rows_nodes rows_append roundRows roundNodes)
open BinaryDraws (price)
open PathBudget (Fits atNode)
open private PublicRows.linear PublicRows.native_rounds PublicRows.quadratic_draws
  PublicRows.round_count from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
open private Composition.Configured.column_cost from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private CrossingRegistration.columnCount CrossingRegistration.finishMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private CrossingRegistration.column_moves CrossingRegistration.checked_opening
  CrossingRegistration.opening_follows CrossingRegistration.move_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked

local notation "replay" => AdmittedShape.replay

/-- The column coefficients are a single vector, followed by the scale and
one scalar per round. The round indices restart at zero. -/
def columnRows (width rounds : ℕ) : List Row :=
  (width, ⟨.draw (.challenges .columns) 0, .binary 1⟩) ::
  (1, ⟨.draw (.batching .columns) 0, .binary 1⟩) :: roundRows .columns rounds 2

/-- Absorbing the partials and checking the endpoint add no rows. On the
direct branch the commitment opening owns both unpriced sites.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream` -/
theorem opening_rows (r : ReplayShape) :
    rows r.openingEvents =
      if r.grows then columnRows r.traceColumns (8 + r.logCommittedSheets) else [] := by
  cases h : r.grows with
  | false =>
    have empty := rows_nodes r.openingEvents
    simp only [PublicLedger.opening_nodes, h, Bool.false_eq_true, ite_false] at empty
    apply List.length_eq_zero_iff.mp
    simpa only [List.length_map, List.length_nil] using congrArg List.length empty
  | true =>
    have pos : 0 < r.traceColumns := by unfold ReplayShape.traceColumns; positivity
    have endpoint : rows [.absorb .columnPartials, .check .columnEndpoint] = [] := rfl
    have size : 8 + r.logCommittedSheets ≠ 0 := by omega
    simp only [ReplayShape.openingEvents, h, ite_true, rows_append,
      PublicRows.linear (.challenges .columns) r.traceColumns pos,
      PublicRows.linear (.batching .columns) 1 Nat.one_pos,
      PublicRows.native_rounds .columns _ 2 size, endpoint, List.append_nil,
      List.cons_append, List.nil_append, columnRows]

/-- The ledger offset uses every preceding event block, including the family
coefficient groups of the reduction. -/
def preceding (r : ReplayShape) : List Ledger.Epoch1.Node :=
  (r.frontEvents ++ r.outerEvents ++ r.slotEvents ++ r.cycleEvents ++ r.readEvents ++
    r.imageEvents ++ r.valueEvents ++ r.bytecodeEvents ++ r.reductionEvents).flatMap Event.nodes

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (x : Auxiliary)

theorem public_cut :
    (Configured.publicNodes s).drop (preceding (replay i x)).length =
      (rows (replay i x).openingEvents).map Prod.snd := by
  have split : Configured.publicNodes s =
      preceding (replay i x) ++ (replay i x).openingEvents.flatMap Event.nodes := by
    rw [Configured.publicNodes_eq i x, PublicLedger.nodes_split]
    simp only [PublicLedger.body, preceding, List.flatMap_append, List.append_assoc]
  rw [split, List.drop_left, rows_nodes]

theorem trace_zero : (replay i x).logSheets = 0 := by
  change s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat = 0
  apply Nat.eq_zero_of_le_zero
  apply Nat.clog_le_of_le_pow
  have fits : Protocol.Layout.Admissible (s.placement.widths s.logKBytecode s.logKRam.toNat) :=
    i.placement.2.1.2.1
  unfold Protocol.Layout.Admissible Protocol.Layout.width at fits
  omega

/-- The sheet fold is empty on the admitted native layout. The eight late
coordinates remain in the transcript with the opening guard, outside the PIOP.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
theorem direct (h : (replay i x).grows = false) :
    (replay i x).openingEvents =
      [.squeeze ⟨.rho, .binary, .opening, [group (.point 8) 0], []⟩] ∧
    rows (replay i x).openingEvents = [] ∧
    (replay i x).openingEvents.flatMap Event.nodes = [] := by
  refine ⟨?_, ?_, ?_⟩
  · have skip : draw .sheetFold .opening [group (.point 0) 0] = [] := rfl
    have late : draw .rho .opening [group (.point 8) 0] =
        [.squeeze ⟨.rho, .binary, .opening, [group (.point 8) 0], []⟩] := rfl
    simp only [ReplayShape.openingEvents, h, Bool.false_eq_true, ite_false, trace_zero i x,
      skip, late, List.nil_append]
  · simp only [opening_rows, h, Bool.false_eq_true, ite_false]
  · simp only [PublicLedger.opening_nodes, h, Bool.false_eq_true, ite_false]

private abbrev roundsSpec (n : ℕ) :=
  FreeM.append (columnCodec.sumcheckProtocolSpec n) fun _ => OracleProtocolSpec.done

private theorem rounds_draws (n : ℕ) : BinaryDraws (roundsSpec n) (roundRows .columns n 2) := by
  have draws := PublicRows.quadratic_draws n _ (PublicRows.round_count .columns n 2)
  have full := draws.append BinaryDraws.done
  rw [List.append_nil] at full
  exact full

private theorem rounds_price (n : ℕ) :
    price (s := roundsSpec n) (roundRows .columns n 2) =
      errors (q := OracleProtocolSpec.done) (columnCodec.sumcheckRbrError n) (fun _ => 0) := by
  funext c
  obtain ⟨hi, cost⟩ := Composition.Configured.column_cost n c
  obtain ⟨row, found, _, paid⟩ := (rounds_draws n).price_at c
  have inside : PhaseMap.localIndex c < (List.replicate n 2).length := by
    rw [List.length_replicate]
    exact hi
  simp only [roundRows, roundNodes, List.getElem?_map, List.getElem?_zipIdx,
    List.getElem?_eq_getElem inside, List.getElem_replicate, Option.map_some] at found
  cases Option.some.inj found
  exact paid.trans cost.symm

variable {a : Admitted} {O : OracleBundle}

/-- The exact two binds of the column proof, including the scale even at zero.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnMix::draw` -/
theorem column_prices (v : TableView a O) :
    BinaryDraws (openColumnsProtocolSpec v) (columnRows v.traceColumns (columnRounds v)) ∧
    price (s := openColumnsProtocolSpec v) (columnRows v.traceColumns (columnRounds v)) =
      openColumnsRoundError v := by
  have pos : 0 < v.traceColumns := by unfold TableView.traceColumns; positivity
  refine ⟨.vector pos (.scalar (rounds_draws _)), ?_⟩
  let delta : Row := (v.traceColumns, ⟨.draw (.challenges .columns) 0, .binary 1⟩)
  let scale : Row := (1, ⟨.draw (.batching .columns) 0, .binary 1⟩)
  have first : BinaryDraws (deltaProtocolSpec v) [delta] := .vector pos .done
  have second : BinaryDraws (scaleProtocolSpec F128) [scale] := .scalar .done
  have firstPrice : price (s := deltaProtocolSpec v) [delta] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    first.price_singleton.trans (funext fun _ => nodeError_one)
  have secondPrice : price (s := scaleProtocolSpec F128) [scale] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    second.price_singleton.trans (funext fun _ => nodeError_one)
  have scaled := second.price_append (roundsSpec (columnRounds v))
    (roundRows .columns (columnRounds v) 2)
  rw [secondPrice, rounds_price] at scaled
  have joined := first.price_append
    (FreeM.append (scaleProtocolSpec F128) fun _ => roundsSpec (columnRounds v))
    ([scale] ++ roundRows .columns (columnRounds v) 2)
  rw [firstPrice, scaled] at joined
  exact joined

private theorem aligned (v : TableView a O) (r : ReplayShape) (b : Bool)
    (gate : b = r.grows) (width : r.traceColumns = v.traceColumns)
    (height : r.logCommittedSheets = v.logCommittedSheets) :
    BinaryDraws (openingProtocolSpec v b) (rows r.openingEvents) ∧
    price (s := openingProtocolSpec v b) (rows r.openingEvents) = openingRoundError v b := by
  rw [opening_rows, ← gate, width, height]
  cases b with
  | false => exact ⟨.done, funext fun c => c.val.elim⟩
  | true => exact column_prices v

variable (prog : Memory.Bytecode.NativeConfiguration a)

/-- No integer reservation leaves exactly the placed crossing claims. -/
theorem deferred_eq (off : s.placement.integer = none) :
    (tableWindows prog (Original.table i.frame a) (portGeometry i.frame)).deferred
      (crossingClaimCount (.ofPlaced i.frame)) = (replay i x).grows := by
  have zero := (AdmittedShape.unreserved i x (i.placed.integer_none_iff.mp off)).2.2.2.2.2.2
  have gate := PublicLedger.deferred_eq i x
    (tableWindows prog (Original.table i.frame a) (portGeometry i.frame)) rfl rfl
  rw [zero, Nat.zero_add] at gate
  exact gate

include prog in
/-- Price the actual opening batch before the final discard. The number of
added columns affects only the preceding cycle reduction. -/
theorem original_prices (off : s.placement.integer = none) (columns : ℕ) :
    let v := Original.table i.frame a
    let sh := reductionShape a columns (crossingClaimCount (.ofPlaced i.frame))
    let b := familyDeferred v sh
    BinaryDraws (openingProtocolSpec v b) (rows (replay i x).openingEvents) ∧
    price (s := openingProtocolSpec v b) (rows (replay i x).openingEvents) =
      openingRoundError v b := by
  intro v sh b
  refine aligned v (replay i x) b (deferred_eq i x prog off) ?_ rfl
  exact congrArg (fun n : ℕ => 256 * 2 ^ n) (trace_zero i x)

/-- The precise continuation selected by the original column access. -/
def window : Moves :=
  let w := tableWindows prog (Original.table i.frame a) (portGeometry i.frame)
  let opening := LastOpening.original (Original.access i.frame a)
  (w.opening (crossingClaimCount (.ofPlaced i.frame)) opening.hasAuxiliary).followedBy .done

private def raw (v : TableView a O) (sh : BatchShape a) : Moves :=
  (Moves.batch (openingProtocolSpec v (familyDeferred v sh))).followedBy .done

private def rawErrors (v : TableView a O) (sh : BatchShape a) : Errors (raw v sh).spec :=
  errors (q := OracleProtocolSpec.done) (openingRoundError v (familyDeferred v sh)) (fun _ => 0)

private theorem to_window (columns : ℕ) :
    raw (Original.table i.frame a)
      (reductionShape a columns (crossingClaimCount (.ofPlaced i.frame))) = window i prog := by
  let w := tableWindows prog (Original.table i.frame a) (portGeometry i.frame)
  exact congrArg (fun m : Moves => m.followedBy .done)
    (CrossingRegistration.column_moves prog (Original.table i.frame a) (portGeometry i.frame)
      (w.deferred (crossingClaimCount (.ofPlaced i.frame))))

private theorem transport {m n : Moves} (eq : m = n) (es : List Event) (err : Errors m.spec)
    (draws : BinaryDraws m.spec (rows es)) (cost : price (s := m.spec) (rows es) = err) :
    BinaryDraws n.spec (rows es) ∧ Fits n.uniform (es.flatMap Event.nodes) ∧
    atNode n.uniform (es.flatMap Event.nodes) =
      cast (congrArg (fun w : Moves => Errors w.spec) eq) err := by
  subst n
  rw [← rows_nodes]
  exact ⟨draws, PathBudget.binary_fits m.uniform draws,
    (PathBudget.binary_price m.uniform draws).trans cost⟩

/-- Fit and exact price on the public window, including the deterministic
return. The schedule equality transports the sampler together with the tree. -/
theorem window_budget (off : s.placement.integer = none) (columns : ℕ) :
    let v := Original.table i.frame a
    let sh := reductionShape a columns (crossingClaimCount (.ofPlaced i.frame))
    let es := (replay i x).openingEvents
    let m := window i prog
    BinaryDraws m.spec (rows es) ∧ Fits m.uniform (es.flatMap Event.nodes) ∧
    atNode m.uniform (es.flatMap Event.nodes) =
      cast (congrArg (fun w : Moves => Errors w.spec) (to_window i prog columns))
        (rawErrors v sh) := by
  intro v sh es m
  obtain ⟨draws, cost⟩ := original_prices i x prog off columns
  refine transport (to_window i prog columns) es (rawErrors v sh) ?_ ?_
  · have full := draws.append BinaryDraws.done
    rw [List.append_nil] at full
    exact full
  · have paid := draws.price_done
    rw [cost] at paid
    exact paid

/-- Fit and pointwise prices after dropping the actual public prefix.
The public list ends here, even when the commitment still has work to do. -/
theorem public_budget (off : s.placement.integer = none) :
    let r := replay i x
    let m := window i prog
    let ns := (Configured.publicNodes s).drop (preceding r).length
    BinaryDraws m.spec (rows r.openingEvents) ∧ Fits m.uniform ns ∧
      atNode m.uniform ns = price (s := m.spec) (rows r.openingEvents) := by
  intro r m ns
  have draws : BinaryDraws m.spec (rows r.openingEvents) :=
    (window_budget i x prog off (CrossingRegistration.columnCount i.frame)).1
  have cut : ns = (rows r.openingEvents).map Prod.snd := public_cut i x
  rw [cut]
  exact ⟨draws, PathBudget.binary_fits m.uniform draws, PathBudget.binary_price m.uniform draws⟩

/-- On the direct path even the final discard has no challenge to price. -/
theorem direct_empty (off : s.placement.integer = none) (h : (replay i x).grows = false) :
    IsEmpty (ChallengeNode oracleRoles (window i prog).spec) := by
  refine ⟨fun c => ?_⟩
  obtain ⟨row, found, _⟩ := (public_budget i x prog off).1.price_at c
  have lt := (List.getElem?_eq_some_iff.mp found).choose
  rw [(direct i x h).2.1] at lt
  exact Nat.not_lt_zero _ lt

/-- Every output and datum returned by the reduction uses this same budget.
The checked opening still requires its actual output-language root.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem checked_window (off : s.placement.integer = none) (ht : i.frame.logT = a.logT)
    (columns : ℕ)
    (out : CyclesOutput (Original.table i.frame a)
      (reductionShape a columns (crossingClaimCount (.ofPlaced i.frame))))
    (d : i.frame.Sheets) :
    let sh := reductionShape a columns (crossingClaimCount (.ofPlaced i.frame))
    let opening := LastOpening.original (Original.access i.frame a)
    let m := window i prog
    let runs := LastOpening.follows prog (portGeometry i.frame) columns
      (crossingClaimCount (.ofPlaced i.frame)) out opening
    @Checked (Original.bundle i.frame) .empty Unit m.spec ⟨m.uniform⟩
      ((LastOpening.run sh out opening).run m.spec runs) d
      ((out, d) ∈ outputLanguage (Original.table i.frame a) sh) (fun _ _ => True)
      (atNode m.uniform ((replay i x).openingEvents.flatMap Event.nodes)) := by
  intro sh opening m runs
  have paid := (window_budget i x prog off columns).2.2
  rw [paid]
  exact CrossingRegistration.move_checked (LastOpening.run sh out opening)
    (to_window i prog columns)
    (CrossingRegistration.opening_follows (Original.access i.frame a) out) runs d _
    (rawErrors (Original.table i.frame a) sh)
    (CrossingRegistration.checked_opening (Original.agrees i.frame a ht) out d)

private theorem cast_bind (p : Moves) {m n : Moves} (eq : m = n) (e : Errors p.spec)
    (f : Errors m.spec) :
    cast (congrArg (fun w : Moves => Errors w.spec) (congrArg (Moves.followedBy p) eq))
      (errors e f) =
    errors e (cast (congrArg (fun w : Moves => Errors w.spec) eq) f) := by
  subst n
  rfl

variable (ht : i.frame.logT = a.logT) (hr : i.frame.logKRam = a.logKRam)
    (hw : i.frame.widths = a.widths)

/-- Split the transported error at the actual bind. Only the preceding
reduction retains its local assignment. The opening reads the public suffix. -/
theorem placed_split (off : s.placement.integer = none) :
    let v := Original.table i.frame a
    let sh := reductionShape a (CrossingRegistration.columnCount i.frame)
      (crossingClaimCount (.ofPlaced i.frame))
    let p := Original.placement i.frame a ht hr hw
    let o := Original.oracles i.frame a ht
    placedFinishErrors (o := o) prog p =
      errors (reduceCyclesRoundError v sh)
        (atNode (window i prog).uniform ((replay i x).openingEvents.flatMap Event.nodes)) := by
  intro v sh p o
  let columns := CrossingRegistration.columnCount i.frame
  have paid := (window_budget i x prog off columns).2.2
  rw [paid]
  exact cast_bind (Moves.batch (reduceCyclesProtocolSpec v sh)) (to_window i prog columns)
    (reduceCyclesRoundError v sh) (rawErrors v sh)

open private width from BinaryJoltQed.Piop.Composition.Proofs.Position.Path

/-- Only a count is required of the first batch. In particular, the carrier
of its first draw may be a product of several coefficient vectors. -/
private theorem after_count {p : OracleProtocolSpec} {n : ℕ} (count : Count p n)
    (q : OracleProtocolSpec) (j : ℕ) :
    ∀ c : ChallengeNode oracleRoles (p.append fun _ => q), before c = n + j →
      ∃ d : ChallengeNode oracleRoles q, before d = j ∧
        (challengeSpec oracleRoles (p.append fun _ => q)).Range c =
          (challengeSpec oracleRoles q).Range d ∧
        ∀ (e : Errors p) (f : Errors q), errors e f c = f d := by
  induction count with
  | done =>
    intro c pos
    exact ⟨c, pos.trans (Nat.zero_add j), rfl, fun _ _ => rfl⟩
  | @message X _ rest k _ ih =>
    rintro ⟨_ | ⟨x, child⟩, h⟩ pos
    · exact nomatch h
    change 0 + before (s := (rest x).append fun _ => q) ⟨child, h⟩ = k + j at pos
    rw [Nat.zero_add] at pos
    obtain ⟨d, index, carrier, cost⟩ := ih x ⟨child, h⟩ pos
    exact ⟨d, index, carrier, fun e f => cost (fun z => e ⟨.inr ⟨x, z.val⟩, z.property⟩) f⟩
  | @oracle X _ I rest k _ ih =>
    rintro ⟨_ | ⟨⟨⟩, child⟩, h⟩ pos
    · exact nomatch h
    change 0 + before (s := rest.append fun _ => q) ⟨child, h⟩ = k + j at pos
    rw [Nat.zero_add] at pos
    obtain ⟨d, index, carrier, cost⟩ := ih ⟨child, h⟩ pos
    exact ⟨d, index, carrier, fun e f => cost (fun z => e ⟨.inr ⟨⟨⟩, z.val⟩, z.property⟩) f⟩
  | @challenge X _ rest k _ ih =>
    rintro ⟨⟨⟩ | ⟨⟨⟩, child⟩, h⟩ pos
    · change 0 = 1 + k + j at pos
      omega
    change width (.challenge X) + before (s := rest.append fun _ => q) ⟨child, h⟩ =
      1 + k + j at pos
    rw [width, ite_eq_right (not_subsingleton X), Nat.add_assoc 1 k j] at pos
    obtain ⟨d, index, carrier, cost⟩ := ih ⟨child, h⟩ (Nat.add_left_cancel pos)
    exact ⟨d, index, carrier, fun e f => cost (fun z => e ⟨.inr ⟨⟨⟩, z.val⟩, z.property⟩) f⟩

/-- Recover the actual local row from a challenge of the full finish.
There is no such challenge in the direct branch. -/
theorem placed_node (off : s.placement.integer = none) (j : ℕ) :
    let o := Original.oracles i.frame a ht
    let p := Original.placement i.frame a ht hr hw
    let m := CrossingRegistration.finishMoves (oracles := o) prog p
    ∀ c : ChallengeNode oracleRoles m.spec, phasePosition m.uniform c = 2 + a.logT + j →
      ∃ row, (rows (replay i x).openingEvents)[j]? = some row ∧
        BinarySample ((challengeSpec oracleRoles m.spec).Range c) row.1 ∧
        placedFinishErrors (o := o) prog p c = row.2.price.error := by
  intro o p m c pos
  let v := Original.table i.frame a
  let w := tableWindows prog v (portGeometry i.frame)
  let columns := CrossingRegistration.columnCount i.frame
  let tensors := crossingClaimCount (.ofPlaced i.frame)
  let sh := reductionShape a columns tensors
  let tail := window i prog
  let es := (replay i x).openingEvents
  obtain ⟨d, index, carrier, cost⟩ := after_count (w.count_reduction columns tensors)
    tail.spec j c ((before_eq m.uniform c).trans pos)
  have draws : BinaryDraws tail.spec (rows es) := (window_budget i x prog off columns).1
  obtain ⟨row, found, sample, paid⟩ := draws.price_at d
  rw [(draws.sample_at d).1, index] at found
  refine ⟨row, found, ?_, ?_⟩
  · change BinarySample ((challengeSpec oracleRoles
      ((w.reduction columns tensors).spec.append fun _ => tail.spec)).Range c) row.1
    rw [carrier]
    exact sample
  · have localCost : atNode tail.uniform (es.flatMap Event.nodes) d = row.2.price.error := by
      rw [← rows_nodes, PathBudget.binary_price tail.uniform draws]
      exact paid
    have split := placed_split i x prog ht hr hw off
    exact (congrFun split c).trans
      ((cost (reduceCyclesRoundError v sh) (atNode tail.uniform (es.flatMap Event.nodes))).trans
        localCost)

/-- All opening rows are reached exactly once on any path through the typed
finish. The public ledger and protocol positions use their respective cuts. -/
theorem placed_rows (off : s.placement.integer = none) {j : ℕ} {row : Row}
    (found : (rows (replay i x).openingEvents)[j]? = some row) :
    let o := Original.oracles i.frame a ht
    let p := Original.placement i.frame a ht hr hw
    let m := CrossingRegistration.finishMoves (oracles := o) prog p
    (Configured.publicNodes s)[(preceding (replay i x)).length + j]? = some row.2 ∧
    ∀ path : Path m.spec, ∃! c : ChallengeNode oracleRoles m.spec,
      c ∈ challengeNodesOn oracleRoles m.spec path ∧
      phasePosition m.uniform c = 2 + a.logT + j ∧
      BinarySample ((challengeSpec oracleRoles m.spec).Range c) row.1 ∧
      placedFinishErrors (o := o) prog p c = row.2.price.error := by
  intro o p m
  constructor
  · have entry := congrArg (fun ns : List Ledger.Epoch1.Node => ns[j]?) (public_cut i x)
    simpa only [List.getElem?_drop, List.getElem?_map, found, Option.map_some] using entry
  intro path
  let w := tableWindows prog (Original.table i.frame a) (portGeometry i.frame)
  let tensors := crossingClaimCount (.ofPlaced i.frame)
  let columns := CrossingRegistration.columnCount i.frame
  have growth : (replay i x).grows = true := by
    cases h : (replay i x).grows with
    | true => rfl
    | false =>
      have lt := (List.getElem?_eq_some_iff.mp found).choose
      rw [(direct i x h).2.1] at lt
      exact False.elim (Nat.not_lt_zero j lt)
  have count : Count (window i prog).spec (2 + (8 + w.sheets)) := by
    have gate : w.deferred tensors = true := (deferred_eq i x prog off).trans growth
    have size := w.count_opening tensors false
    rw [ite_eq_left gate] at size
    exact size.append Count.done
  have bound : j < 2 + (8 + w.sheets) := by
    have lt := (List.getElem?_eq_some_iff.mp found).choose
    rw [opening_rows, ite_eq_left growth] at lt
    simp only [columnRows, List.length_cons, roundRows, List.length_map,
      PublicRows.round_count] at lt
    change j < 2 + (8 + (replay i x).logCommittedSheets)
    omega
  have names := ((w.count_reduction columns tensors).hosted .reduceCycles).append
    (count.hosted .openColumns)
  have inside : 2 + a.logT + j <
      (hostedIds .reduceCycles 2 w.cycles ++ hostedIds .openColumns 2 (8 + w.sheets)).length := by
    simp only [List.length_append, hostedIds, List.length_map, List.length_range]
    exact Nat.add_lt_add_left bound _
  obtain ⟨c, ⟨mem, _, pos⟩, unique⟩ := names.ordered path (2 + a.logT + j) inside
  have index : phasePosition m.uniform c = 2 + a.logT + j :=
    (before_eq m.uniform c).symm.trans pos
  obtain ⟨entry, lookup, sample, paid⟩ := placed_node i x prog ht hr hw off j c index
  rw [found] at lookup
  obtain rfl := Option.some.inj lookup
  refine ⟨c, ⟨mem, index, sample, paid⟩, ?_⟩
  rintro d ⟨onPath, atIndex, widthOk, _⟩
  exact unique d ⟨onPath, widthOk.charged, (before_eq m.uniform d).trans atIndex⟩

end BinaryJoltQed.Piop.Composition.Epoch1.WindowPrices
