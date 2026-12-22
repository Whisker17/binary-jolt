import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FinalGather
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicLedger

/-!
# Public ledger rows through the slot return

The front and outer batch precede coverage, then the load and store exchanges,
then the slot rounds. The remaining list starts with the cycle batch. A closing
squeeze contributes two parts with different widths, even though the two losses
agree. The rows describe the ordered ledger. A rejected value message need not
visit the remaining rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PublicRows

open Interactive Interaction PFunctor FreeM Verifier.Transcript
open Ledger Ledger.Epoch1
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary coverageInputs exchange)
open Reduce.Ports.StraddleFamily (headerFamily)
open Router.Slots (quadraticCodec routerSlotsProtocolSpec foldProtocolSpec slotsShape)
open Router.Slots.Virtual (nilProtocolSpec batchProtocolSpec prefixProtocolSpec jointShape
  exitMessagesSpec valuesSpec)
open Hosted (hostProtocolSpec hostRoundsProtocolSpec hostTerminalProtocolSpec
  prefixHeadProtocolSpec prefixTailProtocolSpec)
open Integer.Bridge (wordBits)
open private squeeze_rows linear_rows from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private CrossingRegistration.scheduled_draws from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.LedgerPrefix
open private CrossingRegistration.IntegerHost.kinds from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

local notation "replay" => AdmittedShape.replay

abbrev Row := ℕ × Ledger.Epoch1.Node

/-- Attach widths to the very parts that receive identifiers. In particular
the grouped closing draw has widths five and two, never seven and seven.
A phase entry records the width of the groups it covers. -/
def eventRows : Event → List Row
  | .squeeze d => ((d.parts.filter (coordinates · ≠ 0)).map coordinates).zip d.nodes
  | .rounds w => w.nodes.map fun node => (1, node)
  | .phase site gs => [(coordinates gs, ⟨.draw site 0, .binary (phaseLoss gs)⟩)]
  | .absorb _ | .check _ => []

def rows (es : List Event) : List Row := es.flatMap eventRows

private theorem event_nodes (e : Event) : (eventRows e).map Prod.snd = e.nodes := by
  cases e with
  | squeeze d =>
    simp only [eventRows, Event.nodes]
    apply List.map_snd_zip
    unfold Squeeze.nodes
    split
    · exact Nat.zero_le _
    · simp only [List.length_map, List.length_zipIdx, le_refl]
  | rounds w => simp [eventRows, Event.nodes, Function.comp_def]
  | phase | check | absorb => rfl

theorem rows_nodes (es : List Event) : (rows es).map Prod.snd = es.flatMap Event.nodes := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    change (eventRows e ++ rows es).map Prod.snd = e.nodes ++ es.flatMap Event.nodes
    rw [List.map_append, event_nodes, ih]

theorem rows_append (xs ys : List Event) : rows (xs ++ ys) = rows xs ++ rows ys := by
  simp only [rows, List.flatMap_append]

private theorem one_part (site : Site) (guard : Guard) (gs : List ChallengeGroup)
    (priced : guard.priced = true) :
    rows (draw site guard [gs]) = cycleRows (draw site guard [gs]) := by
  by_cases h : coordinates gs = 0 <;>
    simp [rows, eventRows, cycleRows, draw, fieldDraw, h, Squeeze.nodes, Event.nodes,
      Squeeze.coordinates, Squeeze.groups, priced]

private theorem point (site : Site) (n : ℕ) (pos : 0 < n) :
    rows (draw site (.phase 1) [group (.point n) 0]) =
      [(n, ⟨.draw site 0, .binary n⟩)] := by
  rw [one_part site (.phase 1) _ rfl, squeeze_rows site (.phase 1) _ rfl
    (group_coordinates (.point n) 0) pos]
  simp [group, GroupKind.len, pos.ne', phaseLoss, GroupKind.loss, relationBit]

private theorem linear (site : Site) (n : ℕ) (pos : 0 < n) :
    rows (plainLinear site n) = [(n, ⟨.draw site 0, .binary 1⟩)] := by
  have same : rows (plainLinear site n) = cycleRows (plainLinear site n) :=
    one_part site .plain (group (.linear n) 0) rfl
  rw [same, linear_rows site pos]
  simp [group, GroupKind.len, pos.ne', phaseLoss, GroupKind.loss, relationBit]

private theorem exit_rows (r : ReplayShape) (stage : Stage) : rows (r.exit stage) = [] := rfl

/-- Round indices restart at zero for each batch. -/
def roundNodes (stage : Stage) (n degree : ℕ) : List Ledger.Epoch1.Node :=
  (List.replicate n degree).zipIdx.map fun (d, j) => ⟨.round stage j, .binary d⟩

def roundRows (stage : Stage) (n degree : ℕ) : List Row :=
  (roundNodes stage n degree).map fun node => (1, node)

private theorem round_count (stage : Stage) (n d : ℕ) :
    (roundNodes stage n d).length = n := by
  simp only [roundNodes, List.length_map, List.length_zipIdx, List.length_replicate]

private theorem native_rounds (stage : Stage) (n d : ℕ) (pos : n ≠ 0) :
    rows (sumcheck ⟨stage, .binary, n, d, [], [], []⟩) = roundRows stage n d := by
  have deg : (⟨stage, .binary, n, d, [], [], []⟩ : Ledger.Epoch1.Window).degrees =
      List.replicate n d := by
    simp only [Window.degrees, List.getD_nil, Nat.max_zero]
    rw [List.zipIdx_map_fst]
    simp [hostedDegrees, Hosted.paddedDegree, List.ofFn_const]
  rw [rounds_native, ite_eq_right pos]
  simp only [rows, List.flatMap_cons, List.flatMap_nil, List.append_nil, eventRows,
    Window.nodes, deg, Field.price, roundRows, roundNodes]

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

/-- Remaining ledger after slots, beginning with the cycle link phase.
The auxiliary WHIR tail has no PIOP nodes. -/
def later (r : ReplayShape) : List Ledger.Epoch1.Node :=
  (r.cycleEvents ++ r.readEvents ++ r.imageEvents ++ r.valueEvents ++
    r.bytecodeEvents ++ r.reductionEvents ++ r.openingEvents).flatMap Event.nodes

/-- Expose the first block of the suffix in the representation used by cycle prices. -/
theorem cycle_cut (r : ReplayShape) :
    ∃ rest, later r = (cycleRows (checkedCycleEvents r)).map Prod.snd ++ rest := by
  obtain ⟨tail, eq⟩ := checkedCycleEvents_prefix r
  refine ⟨(tail ++ r.readEvents ++ r.imageEvents ++ r.valueEvents ++
    r.bytecodeEvents ++ r.reductionEvents ++ r.openingEvents).flatMap Event.nodes, ?_⟩
  simp only [later, eq, cycleRows_nodes, List.flatMap_append, List.append_assoc]

theorem decomposition :
    let r := replay i a
    Configured.publicNodes s = (r.frontEvents ++ r.outerEvents).flatMap Event.nodes ++
      r.slotEvents.flatMap Event.nodes ++ later r := by
  intro r
  rw [Configured.publicNodes_eq i a, PublicLedger.nodes_split]
  simp only [r, PublicLedger.body, later, List.flatMap_append, List.append_assoc]

/-- The same cut keeps the widths of each slot part and locates each slot
identifier outside both the preceding events and the cycle suffix. -/
theorem slot_cut :
    let r := replay i a
    let pre := (r.frontEvents ++ r.outerEvents).flatMap Event.nodes
    let ns := (rows r.slotEvents).map Prod.snd
    Configured.publicNodes s = pre ++ ns ++ later r ∧
      (ns.map (·.id)).Nodup ∧ List.Disjoint (ns.map (·.id)) ((pre ++ later r).map (·.id)) := by
  intro r pre ns
  have cut : Configured.publicNodes s = pre ++ ns ++ later r := by
    rw [show ns = r.slotEvents.flatMap Event.nodes from rows_nodes _]
    exact decomposition i a
  have unique := Configured.publicNodes_nodup s
  rw [cut, List.map_append, List.map_append, List.nodup_append', List.nodup_append'] at unique
  refine ⟨cut, unique.1.2.1, ?_⟩
  intro id hit other
  rw [List.map_append] at other
  rcases List.mem_append.mp other with left | right
  · exact unique.1.2.2 left hit
  · exact unique.2.2 (List.mem_append.mpr (.inr hit)) right

/-- F2 is followed by the single native claim coefficient and the cubic window.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def outerRows (s : Spec.Epoch1.Shape) : List Row :=
  let n := 6 + s.logT
  (n, ⟨.draw .f2 0, .binary n⟩) :: (1, ⟨.draw (.batching .outer) 0, .binary 1⟩) ::
    roundRows .outer n 3

/-- Disabled M and the enabled pointer check both project to the empty list.
A reserved table with zero live rows is excluded by the placement test. -/
theorem noM_outer (off : s.placement.integer = none) :
    let r := replay i a
    rows r.frontEvents = [] ∧ rows r.outerEvents = outerRows s := by
  intro r
  obtain ⟨_, _, _, table, _, hf, _⟩ := AdmittedShape.unreserved i a
    (i.placed.integer_none_iff.mp off)
  have front : r.front = none := hf
  have products : r.products = [] := rfl
  have members : r.outerMembers = [] := by
    simp only [ReplayShape.outerMembers, front, products, Option.map_none, Option.getD_none,
      List.map_nil, List.nil_append]
  have f2 : r.f2Groups = group (.point (6 + s.logT)) 0 := by
    rw [ReplayShape.f2Groups, products]
    exact List.append_nil _
  constructor
  · rw [ReplayShape.frontEvents, table]
    cases s.configuration.m <;> rfl
  · rw [ReplayShape.outerEvents, front, members, f2]
    have pos : 0 < 6 + s.logT := by omega
    change rows ([] ++ draw .f2 (.phase 1) [group (.point (6 + s.logT)) 0] ++
      plainLinear (.batching .outer) 1 ++
      sumcheck ⟨.outer, .binary, 6 + s.logT, 3, [], [], []⟩ ++ r.exit .outer) = _
    rw [List.nil_append, rows_append, rows_append, rows_append, point _ _ pos,
      linear _ 1 (by decide), native_rounds _ _ _ pos.ne', exit_rows, List.append_nil]
    rfl

/-- One physical rank has no membership coordinates. Both membership
coefficients are still present in the endpoint vector.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def coverageAt (m endpoints : ℕ) : List Row :=
  (if m = 0 then [] else [(m, ⟨.draw .membership 0, .binary m⟩)]) ++
  [(endpoints + 2, ⟨.draw .gather 0, .binary 1⟩)]

def coverageRows (b : BridgePlan) : List Row := coverageAt b.logRecords b.endpointCount

/-- Count only native endpoints. The PC, samples and private reports do not
enter the selected layout. -/
def shapeCoverage (s : Spec.Epoch1.Shape) : List Row :=
  s.placement.integer.toList.flatMap fun p =>
    s.bitzPlan.toList.flatMap fun b =>
      let layout := b.boundLayout s.integerCapacity (fun j => s.records.liveCount (.m j))
      let claims := CrossingRegistration.IntegerHost.kinds layout
      coverageAt (Nat.clog 2 p.ranks) (claims.filter fun x => x.router.isSome).length

theorem public_coverage :
    (replay i a).reserved.toList.flatMap coverageRows = shapeCoverage s := by
  rcases Nat.eq_zero_or_pos (Full.Epoch1.familyCapacity s.records .integerM) with h | h
  · obtain ⟨off, _, _, _, absent, _⟩ := AdmittedShape.unreserved i a h
    simp only [absent, shapeCoverage, off, Option.toList_none, List.flatMap_nil]
  · obtain ⟨_, p, b, hp, hb, _, _, _, _, present, _⟩ := AdmittedShape.reserved i a h
    simp only [present, Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      shapeCoverage, hp, hb]
    rfl

theorem coverage (r : ReplayShape) :
    rows (coverageInputs r) = r.reserved.toList.flatMap coverageRows := by
  unfold coverageInputs
  cases r.reserved with
  | none => rfl
  | some b =>
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      rows_append, coverageRows, coverageAt]
    rw [linear .gather (b.endpointCount + 2) (by omega)]
    by_cases h : b.logRecords = 0
    · simp only [h]
      rfl
    · rw [ite_eq_right h, point _ _ (Nat.pos_of_ne_zero h)]

/-- Slot rounds have the same ordered prices whether or not there is a send
after round six. The exit metadata remains in the window. -/
theorem slot_rounds :
    let r := replay i a
    rows r.slotEvents = rows r.slotInputEvents ++ roundRows .slots 17 2 := by
  intro r
  obtain ⟨w, atSlot, events, field, degrees, _⟩ := AdmittedShape.slot_window i a
  have stage : w.stage = .slots := by
    unfold ReplayShape.windowAt at atSlot
    simpa using List.find?_some atSlot
  have ns : w.nodes = roundNodes .slots 17 2 := by
    rw [Window.nodes, degrees, stage, field]
    rfl
  rw [events, rows_append, exit_rows, List.append_nil, rows_append]
  simp only [r, rows, List.flatMap_cons, List.flatMap_nil, eventRows, List.append_nil,
    ns, roundRows]

def plainRows (hasM : Bool) : List Row :=
  (2, ⟨.draw .slotLanes 0, .binary 1⟩) ::
  (1 + hasM.toNat, ⟨.draw .slotMix 0, .binary 1⟩) :: roundRows .slots 17 2

/-- With no crossing, the lanes have a dedicated draw. The mix is a scalar without
gathers and a pair with the shared M multiplier otherwise.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
theorem separate (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0) :
    let r := replay i a
    rows r.slotEvents = rows (coverageInputs r) ++ plainRows s.placement.integer.isSome := by
  intro r
  obtain ⟨_, _, _, _, _, inputs⟩ := AdmittedShape.neither i a load store OracleProtocolSpec.done
  rw [slot_rounds i a, inputs, rows_append, rows_append, linear _ 2 (by decide),
    linear .slotMix _ (Nat.add_pos_left Nat.one_pos _), (AdmittedShape.occupancy i a).2.1,
    List.append_assoc]
  rfl

/-- Point first, before the value identity check. Load has six extra
coordinates and store has seven.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::point_width` -/
def valueRow (f : Spec.StraddleFamily) (m : ℕ) : Row :=
  let n := straddleValueWidth f m
  (n, ⟨.draw (.straddleValue f) 0, .binary n⟩)

def gatherRows (f : Spec.StraddleFamily) (last : Bool) : List Row :=
  let site := Site.straddleGather f
  if last then [(5, ⟨.draw site 0, .binary 1⟩), (2, ⟨.draw site 1, .binary 1⟩)]
  else [(3, ⟨.draw site 0, .binary 1⟩)]

/-- Only the closing family includes the lanes in part zero and has a part one.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
theorem exchange_rows (f : Spec.StraddleFamily) (m : ℕ) (last : Bool) :
    rows (exchange f m last) = valueRow f m :: gatherRows f last := by
  have pos : 0 < straddleValueWidth f m := by
    cases f <;> exact Nat.succ_pos _
  rw [exchange, rows_append, rows_append, point _ _ pos]
  cases last <;> rfl

/-- The grouped closing block already contains all seventeen slot rounds. -/
theorem final_rows (f : Straddle.Family) :
    FinalGather.rows f = gatherRows (headerFamily f) true ++ roundRows .slots 17 2 := by
  let w : Ledger.Epoch1.Window :=
    ⟨.slots, .binary, 17, 2, [], List.replicate 6 2, [(6, [.slotExit, .slotMemory])]⟩
  have deg : w.degrees = List.replicate 17 2 := by unfold w; decide
  have ns : w.nodes = roundNodes .slots 17 2 := by
    rw [Window.nodes, deg]
    rfl
  let d : Squeeze := ⟨.straddleGather (headerFamily f), .binary, .phase 1,
    gatherParts [] 3 true, []⟩
  change (d.parts.map coordinates).zip d.nodes ++ (w.nodes.map fun node => (1, node)) = _
  rw [ns]
  rfl

/-- The public index uses reservations, including idle ones. -/
def ranks (s : Spec.Epoch1.Shape) (f : Straddle.Family) : ℕ :=
  Full.Epoch1.familyCapacity s.records (Spec.Epoch1.familyKind f)

def closingRows (s : Spec.Epoch1.Shape) (f : Straddle.Family) : List Row :=
  valueRow (headerFamily f) (Nat.clog 2 (ranks s f)) :: FinalGather.rows f

def earlierLoad (s : Spec.Epoch1.Shape) : List Row :=
  [valueRow .load (Nat.clog 2 (ranks s .load)), (3, ⟨.draw (.straddleGather .load) 0, .binary 1⟩)]

/-- Rows after any M coverage. When both families are occupied, the load
triple precedes the store point. No separate lane or mix row follows it.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def slotRows (s : Spec.Epoch1.Shape) : List Row :=
  if ranks s .load = 0 then
    if ranks s .store = 0 then plainRows s.placement.integer.isSome else closingRows s .store
  else if ranks s .store = 0 then closingRows s .load
  else earlierLoad s ++ closingRows s .store

theorem slots :
    let r := replay i a
    rows r.slotEvents = rows (coverageInputs r) ++ slotRows s := by
  intro r
  unfold slotRows
  by_cases l : ranks s .load = 0
  · rw [ite_eq_left l]
    by_cases st : ranks s .store = 0
    · rw [ite_eq_left st]
      exact separate i a l st
    · obtain ⟨_, _, inputs, _⟩ := AdmittedShape.store_only i a l st OracleProtocolSpec.done
      rw [ite_eq_right st, slot_rounds i a, inputs, rows_append, exchange_rows,
        List.append_assoc, closingRows, final_rows]
      rfl
  · rw [ite_eq_right l]
    by_cases st : ranks s .store = 0
    · obtain ⟨_, _, inputs, _⟩ := AdmittedShape.load_only i a l st OracleProtocolSpec.done
      rw [ite_eq_left st, slot_rounds i a, inputs, rows_append, exchange_rows,
        List.append_assoc, closingRows, final_rows]
      rfl
    · obtain ⟨_, _, inputs, _⟩ := AdmittedShape.both_occupied i a l st OracleProtocolSpec.done
      rw [ite_eq_right st, slot_rounds i a, inputs, rows_append, rows_append, exchange_rows,
        exchange_rows, List.append_assoc, List.append_assoc, closingRows, final_rows]
      rfl

/-- A single ordered split for all four masks, with any reserved M coverage
charged exactly once between the outer return and the first slot input. -/
theorem public_slots :
    let r := replay i a
    Configured.publicNodes s = (r.frontEvents ++ r.outerEvents).flatMap Event.nodes ++
      (r.reserved.toList.flatMap coverageRows).map Prod.snd ++
      (slotRows s).map Prod.snd ++ later r := by
  intro r
  rw [decomposition i a, ← rows_nodes r.slotEvents, slots i a, coverage, List.map_append,
    ← List.append_assoc]

/-- The entire slot segment, including widths, is determined by the public shape. -/
theorem shape_rows : rows (replay i a).slotEvents = shapeCoverage s ++ slotRows s := by
  rw [slots i a, coverage, public_coverage i a]

theorem shape_slots :
    let r := replay i a
    Configured.publicNodes s = (r.frontEvents ++ r.outerEvents).flatMap Event.nodes ++
      (shapeCoverage s ++ slotRows s).map Prod.snd ++ later r := by
  intro r
  rw [decomposition i a, ← rows_nodes r.slotEvents, shape_rows i a]

theorem noM (off : s.placement.integer = none) :
    Configured.publicNodes s =
      (outerRows s ++ slotRows s).map Prod.snd ++ later (replay i a) := by
  obtain ⟨front, outer⟩ := noM_outer i a off
  have empty : shapeCoverage s = [] := by
    simp only [shapeCoverage, off, Option.toList_none, List.flatMap_nil]
  rw [shape_slots i a, ← rows_nodes, rows_append, front, outer, List.nil_append, empty,
    List.nil_append, List.map_append]

theorem nil_slots (off : s.placement.integer = none)
    (load : ranks s .load = 0) (store : ranks s .store = 0) :
    Configured.publicNodes s =
      (outerRows s ++ plainRows false).map Prod.snd ++ later (replay i a) := by
  rw [noM i a off, slotRows, ite_eq_left load, ite_eq_left store, off, Option.isSome_none]

theorem coverage_only (on : s.placement.integer.isSome = true)
    (load : ranks s .load = 0) (store : ranks s .store = 0) :
    let r := replay i a
    rows r.slotEvents = rows (coverageInputs r) ++ plainRows true := by
  intro r
  rw [slots i a, slotRows, ite_eq_left load, ite_eq_left store, on]

/-! ### Fixed binary blocks

These facts match carriers to the rows above. No fixed list is assigned to
the adaptive value-message continuation. -/

/-- The public outer tree with no hosted members. The batching draw has
one coordinate, while each round challenge is a scalar. -/
theorem outer_draws (s : Spec.Epoch1.Shape) :
    BinaryDraws (OracleProtocolSpec.challenge (Fin (6 + s.logT) → F128)
      (hostProtocolSpec (outerShape s.logT) [])) (outerRows s) := by
  have terminal : BinaryDraws (hostTerminalProtocolSpec (outerShape s.logT) []) [] :=
    .message fun _ => .message fun _ => .done
  have rounds : BinaryDraws (hostRoundsProtocolSpec (outerShape s.logT) [])
      (roundRows .outer (6 + s.logT) 3) :=
    CrossingRegistration.scheduled_draws _ _ _ _ (round_count .outer (6 + s.logT) 3)
  have rest := rounds.append terminal
  rw [List.append_nil] at rest
  exact .vector (Nat.add_pos_left (by decide : 0 < 6) _) (.vector Nat.one_pos rest)

private theorem quadratic_draws (n : ℕ) (ns : List Ledger.Epoch1.Node)
    (size : ns.length = n) :
    BinaryDraws (quadraticCodec.sumcheckProtocolSpec n) (ns.map fun node => (1, node)) := by
  induction n generalizing ns with
  | zero =>
    rw [List.length_eq_zero_iff.mp size]
    exact .done
  | succ n ih =>
    cases ns with
    | nil => simp at size
    | cons node ns =>
      have step : BinaryDraws quadraticCodec.roundProtocolSpec [(1, node)] :=
        .message fun _ => .scalar .done
      exact step.append (ih ns (Nat.succ.inj size))

/-- The plain slot scale is a scalar. The fold message adds no row.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem nil_draws : BinaryDraws nilProtocolSpec (plainRows false) := by
  have folds : BinaryDraws foldProtocolSpec [] := .message fun _ => .done
  have rounds := (quadratic_draws 17 _ (round_count .slots 17 2)).append folds
  rw [List.append_nil] at rounds
  have native : BinaryDraws routerSlotsProtocolSpec (plainRows false) :=
    .vector (by decide : 0 < 2) (.scalar rounds)
  have result := native.append BinaryDraws.done
  rw [List.append_nil] at result
  exact result

/-- Coverage alone still exits at six. The two messages there consume no
challenge index. This block begins after the membership and gather vectors. -/
theorem prefixed_draws (exit : VirtualOperands.ExitShape) :
    BinaryDraws (batchProtocolSpec exit) (plainRows true) := by
  let ns := roundNodes .slots 17 2
  have size : ns.length = 17 := round_count _ _ _
  have head : BinaryDraws (prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
      ((ns.take 6).map fun node => (1, node)) :=
    CrossingRegistration.scheduled_draws _ _ _ _ (by simp [size, wordBits])
  have tail : BinaryDraws (prefixTailProtocolSpec slotsShape wordBits)
      ((ns.drop 6).map fun node => (1, node)) :=
    CrossingRegistration.scheduled_draws _ _ _ _ (by rw [List.length_drop, size]; rfl)
  have messages : BinaryDraws (exitMessagesSpec exit) [] :=
    .message fun _ => .message fun _ => .done
  have values : BinaryDraws valuesSpec [] := .message fun _ => .done
  have rest := head.append (messages.append (tail.append values))
  rw [List.append_nil, List.nil_append, ← List.map_append, List.take_append_drop] at rest
  have mix : BinaryDraws (prefixProtocolSpec exit)
      ((2, ⟨.draw .slotMix 0, .binary 1⟩) :: roundRows .slots 17 2) :=
    .vector (by decide : 0 < 2) rest
  have result := mix.append BinaryDraws.done
  rw [List.append_nil] at result
  exact .vector (by decide : 0 < 2) result

/-- At positive record dimension both coverage vectors are nonempty. -/
theorem positive_coverage (b : BridgePlan) (pos : 0 < b.logRecords) :
    BinaryDraws (Integer.Bridge.coverageProtocolSpec b.logRecords b.endpointCount)
      (coverageRows b) := by
  rw [coverageRows, coverageAt, ite_eq_right pos.ne']
  exact .vector pos (.vector (by omega : 0 < b.endpointCount + 2) .done)

/-- With a singleton membership point, only the following vector has a row. -/
theorem singleton_coverage (b : BridgePlan) (zero : b.logRecords = 0) :
    coverageRows b = [(b.endpointCount + 2, ⟨.draw .gather 0, .binary 1⟩)] ∧
    BinaryDraws (OracleProtocolSpec.challenge (Fin (b.endpointCount + 2) → F128)
      OracleProtocolSpec.done) (coverageRows b) := by
  rw [coverageRows, coverageAt, ite_eq_left zero]
  exact ⟨rfl, .vector (by omega : 0 < b.endpointCount + 2) .done⟩

/-- The public closing suffix has the same nineteen rows as the grouped
protocol after successful decoding, including the two parts at one site. -/
theorem closing_draws {f : Straddle.Family} (h : FinalGather.History i.frame f) :
    BinaryDraws (FinalGather.groupedSpec (CrossingRegistration.families i.frame).exitShape)
      (gatherRows (headerFamily f) true ++ roundRows .slots 17 2) := by
  rw [← final_rows f]
  obtain ⟨_, _, _, _, _, _, _, draws, _⟩ :=
    FinalGather.prices i ⟨⟨0, 0⟩, 0, []⟩ rfl h
  exact draws

end BinaryJoltQed.Piop.Composition.Epoch1.PublicRows
