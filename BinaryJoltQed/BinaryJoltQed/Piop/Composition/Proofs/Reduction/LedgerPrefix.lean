import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FusedPrices
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GroupedMix
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PricesPhases

/-!
# Local ledger of the grouped crossing and virtual slot prefix

After the final value check the closing squeeze and the slot window are consecutive.
The five-coordinate challenge consumes the first part of that squeeze. The virtual
prefix starts with the second part. Its exit, port and fold messages consume no rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open Integer.Bridge (wordBits)
open Router.Slots (Errors slotsShape)
open Router.Slots.Virtual (prefixProtocolSpec prefixRoundError prefixDegreeSchedule_joint
  jointShape exitMessagesSpec valuesSpec)
open VirtualOperands (ExitShape)
open Hosted (degreeLeftOf scheduledSumcheckProtocolSpec scheduledRbrError nativeMaxDegree
  prefixHeadProtocolSpec prefixTailProtocolSpec prefixDegreeSchedule prefixTailDegreeSchedule)
open private Configured.LinkProof.scheduled_cost Configured.LinkProof.end_charge from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

private theorem closing_suffix (s : ReplayShape) (family : Spec.StraddleFamily)
    (last : s.finalCrossing = some family) :
    let d : Squeeze := ⟨.straddleGather family, .binary, .phase 1, gatherParts [] 3 true, []⟩
    let w : Ledger.Epoch1.Window :=
      ⟨.slots, .binary, 17, 2, [], List.replicate 6 2, [(6, [.slotExit, .slotMemory])]⟩
    (∃ earlier : List Event, s.slotInputEvents = earlier ++ [.squeeze d]) ∧
      s.slotEvents = s.slotInputEvents ++ [.rounds w] ++ s.exit .slots := by
  intro d w
  have endOfList : ∃ (pre : List (Spec.StraddleFamily × ℕ)) (n : ℕ),
      s.crossings = pre ++ [(family, n)] := by
    unfold ReplayShape.finalCrossing at last
    generalize s.crossings = xs at last ⊢
    induction xs with
    | nil => cases last
    | cons x xs ih =>
      cases xs with
      | nil =>
        obtain ⟨f, n⟩ := x
        have eq : f = family := Option.some.inj last
        exact ⟨[], n, congrArg (fun g => [(g, n)]) eq⟩
      | cons y ys =>
        obtain ⟨pre, n, h⟩ := ih last
        exact ⟨x :: pre, n, congrArg (x :: ·) h⟩
  obtain ⟨pre, n, split⟩ := endOfList
  have occupied : s.crossings.isEmpty = false := by rw [split]; cases pre <;> rfl
  have gathered : s.gathered = true := by simp [ReplayShape.gathered, occupied]
  have pending : s.pending = true := by simp [ReplayShape.pending, gathered]
  constructor
  · have closing : decide (s.finalCrossing = some family) = true := decide_eq_true last
    rw [ReplayShape.slotInputEvents, ite_eq_left gathered, List.append_nil, split]
    simp only [List.flatMap_append, List.append_nil,
      List.flatMap_cons, List.flatMap_nil, closing, ← List.append_assoc]
    exact ⟨_, rfl⟩
  · simp only [ReplayShape.slotEvents, ite_eq_left pending, occupied, Bool.false_eq_true, ite_false]
    rfl

private theorem ledger_segment (s : ReplayShape) (d : Squeeze) (w : Ledger.Epoch1.Window)
    (inputs : ∃ earlier : List Event, s.slotInputEvents = earlier ++ [.squeeze d])
    (slots : s.slotEvents = s.slotInputEvents ++ [.rounds w] ++ s.exit .slots) :
    let ns := d.nodes ++ w.nodes
    (∃ pre post : List Ledger.Epoch1.Node, s.nodes = pre ++ ns ++ post ∧
      List.Disjoint (ns.map (·.id)) ((pre ++ post).map (·.id))) ∧
    (ns.map (·.id)).Nodup ∧ (ns.map (·.price.error)).sum ≤ s.ledgerError := by
  intro ns
  obtain ⟨earlier, inputs⟩ := inputs
  let pre := (s.frontEvents ++ s.outerEvents ++ earlier).flatMap Event.nodes
  let post := (s.cycleEvents ++ s.readEvents ++ s.imageEvents ++ s.valueEvents ++
    s.bytecodeEvents ++ s.reductionEvents ++ s.openingEvents ++
    (s.front.map FrontShape.openingEvents).getD []).flatMap Event.nodes
  have segment : s.nodes = pre ++ ns ++ post := by
    have terminal : (s.exit .slots).flatMap Event.nodes = [] := rfl
    simp only [ReplayShape.nodes, ReplayShape.schedule, slots, inputs, List.flatMap_append,
      terminal, List.flatMap_cons, List.flatMap_nil, Event.nodes, List.append_nil, pre, ns,
      post, List.append_assoc, List.nil_append]
  have unique := s.node_ids_nodup
  rw [segment, List.map_append, List.map_append, List.nodup_append', List.nodup_append'] at unique
  refine ⟨⟨pre, post, segment, ?_⟩, unique.1.2.1, ?_⟩
  · intro id hit other
    rw [List.map_append] at other
    rcases List.mem_append.mp other with left | right
    · exact unique.1.2.2 left hit
    · exact unique.2.2 (List.mem_append.mpr (.inr hit)) right
  · conv_rhs =>
      rw [ReplayShape.ledgerError, segment, List.map_append, List.map_append, List.sum_append,
        List.sum_append]
    exact le_add_self.trans le_self_add

private theorem scheduled_draws (bound : ℕ) (deg : ℕ → ℕ) (n : ℕ)
    (nodes : List Ledger.Epoch1.Node) (size : nodes.length = n) :
    BinaryDraws (scheduledSumcheckProtocolSpec bound deg n) (nodes.map fun node => (1, node)) := by
  induction n generalizing nodes with
  | zero =>
    rw [List.length_eq_zero_iff.mp size]
    exact .done
  | succ n ih =>
    cases nodes with
    | nil => simp at size
    | cons node nodes =>
      have step : BinaryDraws (Hosted.scheduledCodec bound (deg n)).roundProtocolSpec
          [(1, node)] := .message fun _ => .scalar .done
      exact step.append (ih nodes (Nat.succ.inj size))

private theorem slot_draws (exit : ExitShape) (first mix : Ledger.Epoch1.Node)
    (nodes : List Ledger.Epoch1.Node) (size : nodes.length = 17) :
    BinaryDraws (OracleProtocolSpec.challenge (Fin 5 → F128)
      (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done))
      ((5, first) :: (2, mix) :: nodes.map fun node => (1, node)) := by
  have head : BinaryDraws (prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
      ((nodes.take 6).map fun node => (1, node)) :=
    scheduled_draws _ _ _ _ (by simp [size, wordBits])
  have tail : BinaryDraws (prefixTailProtocolSpec slotsShape wordBits)
      ((nodes.drop 6).map fun node => (1, node)) :=
    scheduled_draws _ _ _ _ (by rw [List.length_drop, size]; rfl)
  have messages : BinaryDraws (exitMessagesSpec exit) [] :=
    .message fun _ => .message fun _ => .done
  have values : BinaryDraws valuesSpec [] := .message fun _ => .done
  have rest := head.append (messages.append (tail.append values))
  rw [List.append_nil, List.nil_append, ← List.map_append, List.take_append_drop] at rest
  have prefixDraws : BinaryDraws (prefixProtocolSpec exit)
      ((2, mix) :: nodes.map fun node => (1, node)) := .vector (by decide) rest
  have bound := prefixDraws.append BinaryDraws.done
  rw [List.append_nil] at bound
  exact .vector (by decide) bound

set_option maxHeartbeats 800000 in
private theorem prefix_rate (exit : ExitShape)
    (c : ChallengeNode oracleRoles (prefixProtocolSpec exit)) :
    prefixRoundError exit c =
      if 1 + PhaseMap.localIndex c < 2 then nodeError 1 else nodeError 2 := by
  rcases c with ⟨_ | ⟨⟨⟩, child⟩, h⟩
  · exact nodeError_one.symm
  let tail := degreeLeftOf (prefixTailDegreeSchedule slotsShape wordBits)
  let finish := FreeM.append (prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec
  let rest := FreeM.append (exitMessagesSpec exit) fun _ => finish
  let cost := combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (prefixTailProtocolSpec slotsShape wordBits) (fun _ => valuesSpec)
    (scheduledRbrError (nativeMaxDegree slotsShape) tail 11) (fun _ _ => 0)
  let extra := combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (exitMessagesSpec exit)
    (fun _ => finish) (fun _ => 0) (fun _ => cost)
  have tail_cost (t : ChallengeNode oracleRoles rest) :
      PhaseMap.localIndex t < 11 ∧ extra t = nodeError 2 := by
    rcases t with ⟨_ | ⟨_, _ | ⟨_, t⟩⟩, ht⟩
    · exact nomatch ht
    · exact nomatch ht
    have degree (i : ℕ) (hi : i < 11) : tail i = 2 := by
      unfold tail degreeLeftOf
      rw [dite_eq_left (show i < slotsShape.rounds - wordBits from hi)]
      rfl
    obtain ⟨lt, eq⟩ := Configured.LinkProof.scheduled_cost (nativeMaxDegree slotsShape)
      tail 11 degree valuesSpec (fun _ => 0) 0 (by
        rintro ⟨_ | ⟨_, e⟩, he⟩
        · exact nomatch he
        · cases e) ⟨t, ht⟩
    exact ⟨lt_of_eq_of_lt (Nat.zero_add _) (lt_of_eq_of_lt (Nat.zero_add _) lt), eq⟩
  let ds := degreeLeftOf (prefixDegreeSchedule slotsShape [jointShape] wordBits)
  let high := Finset.univ.sup (prefixDegreeSchedule slotsShape [jointShape] wordBits)
  have degree (i : ℕ) (hi : i < wordBits) : ds i = 2 := by
    unfold ds degreeLeftOf
    rw [dite_eq_left hi]
    exact prefixDegreeSchedule_joint _
  let n : ChallengeNode oracleRoles (FreeM.append
    (prefixHeadProtocolSpec slotsShape [jointShape] wordBits) fun _ => rest) := ⟨child, h⟩
  have eq := (Configured.LinkProof.scheduled_cost high ds wordBits degree rest extra 11
    tail_cost n).2
  change _ = if 1 + (1 + PhaseMap.localIndex n) < 2 then _ else _
  rw [ite_eq_right (by omega)]
  exact eq

section Positions

variable {p : OracleProtocolSpec} {rows : List (ℕ × Ledger.Epoch1.Node)}

private theorem position_hits (draws : BinaryDraws p rows) (path : Path p) (i : ℕ) :
    (∑ c ∈ challengeNodesOn oracleRoles p path,
      if PhaseMap.localIndex c = i then 1 else 0 : ℕ) = if i < rows.length then 1 else 0 := by
  induction draws generalizing i with
  | done => simp [OracleProtocolSpec.done, challengeNodesOn]
  | @message X rest rows _ ih =>
    obtain ⟨x, path⟩ := path
    rw [sum_challengeNodesOn_sender rfl]
    change (∑ c ∈ challengeNodesOn oracleRoles (rest x) path,
      if 0 + PhaseMap.localIndex c = i then 1 else 0 : ℕ) = _
    simp only [Nat.zero_add]
    exact ih x path i
  | @scalar rest row rows _ ih | @vector rest row rows _ _ _ ih =>
    obtain ⟨⟨⟩, path⟩ := path
    rw [sum_challengeNodesOn_receiver rfl]
    change (if 0 = i then 1 else 0) + (∑ c ∈ challengeNodesOn oracleRoles rest path,
      if 1 + PhaseMap.localIndex c = i then 1 else 0 : ℕ) = _
    cases i with
    | zero => simp [Nat.one_add]
    | succ i =>
      simp only [Nat.one_add, Nat.succ.injEq, show (0 : ℕ) ≠ i.succ by omega, ↓reduceIte,
        Nat.zero_add, List.length_cons, Nat.succ_lt_succ_iff]
      exact ih path i

private theorem position_once (draws : BinaryDraws p rows) (path : Path p) (i : ℕ)
    (hi : i < rows.length) :
    ∃! c : ChallengeNode oracleRoles p,
      c ∈ challengeNodesOn oracleRoles p path ∧ before c = i := by
  have hits := position_hits draws path i
  rw [ite_eq_left hi, Finset.sum_boole, Nat.cast_id] at hits
  obtain ⟨c, singleton⟩ := Finset.card_eq_one.mp hits
  have mem (d : ChallengeNode oracleRoles p) :
      (d ∈ challengeNodesOn oracleRoles p path ∧ before d = i) ↔ d = c := by
    simpa only [Finset.mem_filter, (draws.sample_at d).1, Finset.mem_singleton] using
      (Finset.ext_iff.mp singleton d)
  exact ⟨c, (mem c).mpr rfl, fun d hd => (mem d).mp hd⟩

private theorem lookup_rate (draws : BinaryDraws p rows)
    (rates : (rows.map fun row => row.2.price.error) =
      nodeError 1 :: nodeError 1 :: List.replicate 17 (nodeError 2))
    (c : ChallengeNode oracleRoles p) :
    ((rows[before c]?).map fun row => row.2.price.error).getD ⊤ =
      if PhaseMap.localIndex c < 2 then nodeError 1 else nodeError 2 := by
  obtain ⟨index, row, found, _⟩ := draws.sample_at c
  have lt := (List.getElem?_eq_some_iff.mp found).choose
  have size := congrArg List.length rates
  simp only [List.length_map, List.length_cons, List.length_replicate] at size
  rw [index, ← List.getElem?_map, rates]
  generalize before c = i at lt ⊢
  cases i with
  | zero => rfl
  | succ i =>
    cases i with
    | zero => rfl
    | succ i =>
      rw [List.getElem?_cons_succ, List.getElem?_cons_succ,
        List.getElem?_eq_getElem (by rw [List.length_replicate]; omega), List.getElem_replicate,
        ite_eq_right (by omega)]
      rfl

private theorem prefix_sum (draws : BinaryDraws p rows) (path : Path p) (k : ℕ) :
    (∑ c ∈ challengeNodesOn oracleRoles p path, if before c < k then
      ((rows[before c]?).map fun row => row.2.price.error).getD ⊤ else 0) =
      ((rows.take k).map fun row => row.2.price.error).sum := by
  rw [← draws.prefix_error path k]
  refine Finset.sum_congr rfl ?_
  intro c _
  obtain ⟨index, row, found, _⟩ := draws.sample_at c
  change _ = ((((rows.take k)[PhaseMap.localIndex c]?).map fun row => row.2.price.error).getD 0)
  rw [index, List.getElem?_take]
  by_cases hit : before c < k <;> simp [hit, found]

private theorem total_sum (draws : BinaryDraws p rows) (path : Path p) :
    (∑ c ∈ challengeNodesOn oracleRoles p path,
      ((rows[before c]?).map fun row => row.2.price.error).getD ⊤) =
      (rows.map fun row => row.2.price.error).sum := by
  have all := prefix_sum draws path rows.length
  rw [List.take_length] at all
  refine Eq.trans (Finset.sum_congr rfl ?_) all
  intro c _
  obtain ⟨_, _, found, _⟩ := draws.sample_at c
  exact (ite_eq_left (List.getElem?_eq_some_iff.mp found).choose).symm

end Positions

private theorem total_rate :
    (nodeError 1 :: nodeError 1 :: List.replicate 17 (nodeError 2)).sum = nodeError 36 := by
  rw [List.sum_cons, List.sum_cons, List.sum_replicate, nsmul_eq_mul]
  unfold nodeError
  push_cast
  simp only [div_eq_mul_inv]
  ring

set_option maxHeartbeats 1600000 in
/-- At the last occupied crossing, ledger lookup supplies both error premises of
`grouped_mix_checked` for every exit shape. The two parts of the closing squeeze
have widths five and two. The six joint and eleven native rounds each cost two
field shares. Every path pays each row exactly once, for a total of 36 field shares.
Prefix lengths count whole challenges. The local path ends at the slot return.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
theorem grouped_mix_slot_ledger (s : ReplayShape) (family : Spec.StraddleFamily)
    (last : s.finalCrossing = some family) (exit : ExitShape) :
    let spec := OracleProtocolSpec.challenge (Fin 5 → F128)
      (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done)
    let site := Site.straddleGather family
    let d : Squeeze := ⟨site, .binary, .phase 1, gatherParts [] 3 true, []⟩
    let w : Ledger.Epoch1.Window :=
      ⟨.slots, .binary, 17, 2, [], List.replicate 6 2, [(6, [.slotExit, .slotMemory])]⟩
    let rows := (d.parts.map coordinates).zip d.nodes ++ w.nodes.map fun node => (1, node)
    let err : Errors spec := fun c => ((rows[before c]?).map fun row => row.2.price.error).getD ⊤
    let ns := rows.map Prod.snd
    err ⟨.inl ⟨⟩, rfl⟩ = nodeError 1 ∧
    (∀ z, errChild oracleRoles err z =
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixProtocolSpec exit)
        (fun _ => OracleProtocolSpec.done) (prefixRoundError exit) fun _ _ => 0) ∧
    (∃ earlier : List Event, s.slotInputEvents = earlier ++ [.squeeze d]) ∧
    s.slotEvents = s.slotInputEvents ++ [.rounds w] ++ s.exit .slots ∧
    d.loss = 2 ∧ w.degrees = List.replicate 17 2 ∧
    ns = d.nodes ++ w.nodes ∧
    (∃ pre post : List Ledger.Epoch1.Node, s.nodes = pre ++ ns ++ post ∧
      List.Disjoint (ns.map (·.id)) ((pre ++ post).map (·.id))) ∧
    (ns.map (·.id)).Nodup ∧
    rows = (5, ⟨.draw site 0, .binary 1⟩) :: (2, ⟨.draw site 1, .binary 1⟩) ::
      (w.nodes.map fun node => (1, node)) ∧
    rows.length = 19 ∧ BinaryDraws spec rows ∧
    (∀ c : ChallengeNode oracleRoles spec, ∃ row, rows[before c]? = some row ∧
      BinarySample ((challengeSpec oracleRoles spec).Range c) row.1 ∧ err c = row.2.price.error) ∧
    (ns.map (·.price.error)).sum = nodeError 36 ∧
    (ns.map (·.price.error)).sum ≤ s.ledgerError ∧
    ∀ path : Path spec,
      (∀ i < rows.length, ∃! c : ChallengeNode oracleRoles spec,
        c ∈ challengeNodesOn oracleRoles spec path ∧ before c = i) ∧
      (∀ k : ℕ, (∑ c ∈ challengeNodesOn oracleRoles spec path, if before c < k then err c else 0) =
        ((ns.take k).map (·.price.error)).sum) ∧
      (∑ c ∈ challengeNodesOn oracleRoles spec path, err c) = (ns.map (·.price.error)).sum ∧
      (∑ c ∈ challengeNodesOn oracleRoles spec path, err c) ≤ s.ledgerError := by
  intro spec site d w rows err ns
  obtain ⟨inputs, slots⟩ := closing_suffix s family last
  obtain ⟨_, loss, _, parts, front, _⟩ := fused_prices s family last
  change ((d.parts.map coordinates).zip d.nodes).map Prod.snd = d.nodes at parts
  change (d.parts.map coordinates).zip d.nodes =
    [(5, ⟨.draw site 0, .binary 1⟩), (2, ⟨.draw site 1, .binary 1⟩)] at front
  have degrees : w.degrees = List.replicate 17 2 := by unfold w; decide
  have size : w.nodes.length = 17 := by
    rw [Ledger.Epoch1.Window.nodes, List.length_map, List.length_zipIdx, degrees,
      List.length_replicate]
  have shape : rows = (5, ⟨.draw site 0, .binary 1⟩) :: (2, ⟨.draw site 1, .binary 1⟩) ::
      w.nodes.map fun node => (1, node) := by
    unfold rows
    rw [front]
    rfl
  have count : rows.length = 19 := by
    rw [shape, List.length_cons, List.length_cons, List.length_map, size]
  have draws : BinaryDraws spec rows := by
    rw [shape]
    exact slot_draws exit _ _ _ size
  have rates : (rows.map fun row => row.2.price.error) =
      nodeError 1 :: nodeError 1 :: List.replicate 17 (nodeError 2) := by
    rw [shape, Ledger.Epoch1.Window.nodes, degrees]
    rfl
  have segment : ns = d.nodes ++ w.nodes := by
    unfold ns rows
    rw [List.map_append, parts, List.map_map]
    exact congrArg (d.nodes ++ ·) (List.map_id w.nodes)
  obtain ⟨located, unique, bound⟩ := ledger_segment s d w inputs slots
  rw [← segment] at located unique bound
  have cost : (ns.map (·.price.error)).sum = (rows.map fun row => row.2.price.error).sum := by
    unfold ns
    simp only [List.map_map, Function.comp_def]
  refine ⟨?_, ?_, inputs, slots, loss, degrees, segment, located, unique, shape, count, draws, ?_,
    cost.trans ((congrArg List.sum rates).trans total_rate), bound, ?_⟩
  · exact lookup_rate draws rates ⟨.inl ⟨⟩, rfl⟩
  · intro z
    funext c
    have child := Configured.LinkProof.end_charge (prefixRoundError exit)
      (fun i => if 1 + i < 2 then nodeError 1 else nodeError 2) (prefix_rate exit) c
    exact (lookup_rate draws rates ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩).trans child.symm
  · intro c
    obtain ⟨_, row, found, sample⟩ := draws.sample_at c
    refine ⟨row, found, sample, ?_⟩
    unfold err
    simp only [found, Option.map_some, Option.getD_some]
  · intro path
    have full : (∑ c ∈ challengeNodesOn oracleRoles spec path, err c) =
        (ns.map (·.price.error)).sum := (total_sum draws path).trans cost.symm
    refine ⟨position_once draws path, ?_, full, full.trans_le bound⟩
    intro k
    unfold ns
    rw [← List.map_take, List.map_map]
    exact prefix_sum draws path k

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
