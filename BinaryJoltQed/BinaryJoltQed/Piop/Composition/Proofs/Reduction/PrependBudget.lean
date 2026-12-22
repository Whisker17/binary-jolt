import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PathBudget

/-!
# Prepending an exact binary schedule to a path budget

A binary block spends all its rows on every branch reaching its return. The
continuation can have deterministic draws and message-dependent stops. Its
charged positions start again at zero in the remaining ledger.

The application identifies the slot segment with no M reservation and neither
crossing. Matching the rest of the public ledger is a separate obligation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PathBudget

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open Memory.Bytecode.HostComposition (errors)
open Classical

variable {p q : OracleProtocolSpec} {rows : List (ℕ × Ledger.Epoch1.Node)}

section Cut

open private width from BinaryJoltQed.Piop.Composition.Proofs.Position.Path

/-- Locate the original node independently of any particular choice of errors.
The second alternative shifts only the position, retaining the entire carrier. -/
private def Cut (p q : OracleProtocolSpec) (k : ℕ) : Prop :=
  ∀ c : ChallengeNode oracleRoles (p.append fun _ => q),
    (∃ d : ChallengeNode oracleRoles p,
      before c = before d ∧
      (challengeSpec oracleRoles (p.append fun _ => q)).Range c =
        (challengeSpec oracleRoles p).Range d ∧
      ∀ (e : ChallengeNode oracleRoles p → ℝ≥0∞) (f : ChallengeNode oracleRoles q → ℝ≥0∞),
        errors e f c = e d) ∨
    (∃ d : ChallengeNode oracleRoles q,
      before c = k + before d ∧
      (challengeSpec oracleRoles (p.append fun _ => q)).Range c =
        (challengeSpec oracleRoles q).Range d ∧
      ∀ (e : ChallengeNode oracleRoles p → ℝ≥0∞) (f : ChallengeNode oracleRoles q → ℝ≥0∞),
        errors e f c = f d)

private theorem cut_receiver {X : Type} {k : ℕ} (charged : ¬ Subsingleton X)
    (next : Cut p q k) : Cut (OracleProtocolSpec.challenge X p) q (k + 1) := by
  rintro ⟨⟨⟩ | ⟨⟨⟩, child⟩, hc⟩
  · exact .inl ⟨⟨.inl ⟨⟩, rfl⟩, rfl, rfl, fun _ _ => rfl⟩
  rcases next ⟨child, hc⟩ with ⟨d, pos, carrier, cost⟩ | ⟨d, pos, carrier, cost⟩
  · refine .inl ⟨⟨.inr ⟨⟨⟩, d.val⟩, d.property⟩,
      congrArg (width (.challenge X) + ·) pos, carrier, ?_⟩
    exact fun e f => cost (fun z => e ⟨.inr ⟨⟨⟩, z.val⟩, z.property⟩) f
  · refine .inr ⟨d, ?_, carrier, ?_⟩
    · change width (.challenge X) + before (s := p.append fun _ => q) ⟨child, hc⟩ = _
      rw [pos, width, ite_eq_right charged, ← Nat.add_assoc, Nat.add_comm 1]
    · exact fun e f => cost (fun z => e ⟨.inr ⟨⟨⟩, z.val⟩, z.property⟩) f

private theorem binary_cut (draws : BinaryDraws p rows) (q : OracleProtocolSpec) :
    Cut p q rows.length := by
  induction draws with
  | done =>
    intro c
    exact .inr ⟨c, (Nat.zero_add _).symm, rfl, fun _ _ => rfl⟩
  | @message X rest xs _ ih =>
    rintro ⟨_ | ⟨x, child⟩, hc⟩
    · exact nomatch hc
    rcases ih x ⟨child, hc⟩ with ⟨d, pos, carrier, cost⟩ | ⟨d, pos, carrier, cost⟩
    · refine .inl ⟨⟨.inr ⟨x, d.val⟩, d.property⟩, congrArg (0 + ·) pos, carrier, ?_⟩
      exact fun e f => cost (fun z => e ⟨.inr ⟨x, z.val⟩, z.property⟩) f
    · refine .inr ⟨d, (Nat.zero_add _).trans pos, carrier, ?_⟩
      exact fun e f => cost (fun z => e ⟨.inr ⟨x, z.val⟩, z.property⟩) f
  | scalar _ ih => exact cut_receiver BinarySample.scalar.charged ih
  | vector pos _ ih => exact cut_receiver (BinarySample.vector pos).charged ih

end Cut

/-- Each node either samples the exact width at a prefix row, or comes from
the continuation with its own carrier and price, shifted by the prefix length.
Even a deterministic child has an origin, though it consumes no row. -/
theorem prepend_node (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (p.append fun _ => q))
    (draws : BinaryDraws p rows) (ns : List Ledger.Epoch1.Node)
    (c : ChallengeNode oracleRoles (p.append fun _ => q)) :
    (∃ row, rows[phasePosition w c]? = some row ∧
      BinarySample ((challengeSpec oracleRoles (p.append fun _ => q)).Range c) row.1 ∧
      errors (p := p) (BinaryDraws.price rows) (atNode u ns) c = row.2.price.error) ∨
    (∃ d : ChallengeNode oracleRoles q,
      phasePosition w c = rows.length + phasePosition u d ∧
      (challengeSpec oracleRoles (p.append fun _ => q)).Range c =
        (challengeSpec oracleRoles q).Range d ∧
      errors (p := p) (BinaryDraws.price rows) (atNode u ns) c = atNode u ns d) := by
  rcases binary_cut draws q c with ⟨d, pos, carrier, cost⟩ | ⟨d, pos, carrier, cost⟩
  · obtain ⟨row, found, sample, paid⟩ := draws.price_at d
    refine .inl ⟨row, ?_, ?_, (cost (BinaryDraws.price rows) (atNode u ns)).trans paid⟩
    · rw [← before_eq w c, pos, ← (draws.sample_at d).1]
      exact found
    · rw [carrier]
      exact sample
  · refine .inr ⟨d, ?_, carrier, cost (BinaryDraws.price rows) (atNode u ns)⟩
    rw [← before_eq w c, ← before_eq u d, pos]

/-- A fitting continuation can follow an exact binary block. Each message
branch spends the same prefix, even when the continuation stops immediately. -/
theorem prepend_binary (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (FreeM.append p fun _ => q))
    (rows : List (ℕ × Ledger.Epoch1.Node)) (ns : List Ledger.Epoch1.Node)
    (draws : BinaryDraws p rows) (tail : Fits u ns) :
    Fits w (rows.map Prod.snd ++ ns) := by
  refine (fits_iff w _).mpr fun c charged => ?_
  rw [List.length_append, List.length_map]
  rcases prepend_node u w draws ns c with ⟨row, found, _⟩ | ⟨d, pos, carrier, _⟩
  · have lt : phasePosition w c < rows.length := (List.getElem?_eq_some_iff.mp found).choose
    exact lt.trans_le (Nat.le_add_right _ _)
  · rw [carrier] at charged
    rw [pos]
    exact Nat.add_lt_add_left ((fits_iff u ns).mp tail d charged) _

/-- Pointwise split, including zero on singleton challenges. This equality
also preserves the missing-row penalty if the tail has insufficient space. -/
theorem atNode_prepend_binary (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (FreeM.append p fun _ => q))
    (draws : BinaryDraws p rows) (ns : List Ledger.Epoch1.Node) :
    atNode w (rows.map Prod.snd ++ ns) =
      errors (p := p) (BinaryDraws.price rows) (atNode u ns) := by
  funext c
  rcases prepend_node u w draws ns c with ⟨row, found, sample, cost⟩ | ⟨d, pos, carrier, cost⟩
  · have lt : phasePosition w c < (rows.map Prod.snd).length := by
      rw [List.length_map]
      exact (List.getElem?_eq_some_iff.mp found).choose
    rw [cost]
    simp only [atNode, onDraw, ite_eq_right sample.charged, lookup, List.getElem?_append_left lt,
      List.getElem?_map, found, Option.map_some, Option.getD_some]
  · have shift : (rows.map Prod.snd ++ ns)[phasePosition w c]? = ns[phasePosition u d]? := by
      rw [pos, List.getElem?_append_right (by rw [List.length_map]; exact Nat.le_add_right _ _),
        List.length_map, Nat.add_sub_cancel_left]
    rw [cost]
    simp only [atNode, onDraw, lookup, carrier, shift]

/-- Every charged lookup succeeds and yields the node used by the split assignment. -/
theorem prepend_lookup (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (p.append fun _ => q))
    (draws : BinaryDraws p rows) {ns : List Ledger.Epoch1.Node} (tail : Fits u ns)
    (c : ChallengeNode oracleRoles (p.append fun _ => q))
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles (p.append fun _ => q)).Range c)) :
    ∃ n, (rows.map Prod.snd ++ ns)[phasePosition w c]? = some n ∧
      errors (p := p) (BinaryDraws.price rows) (atNode u ns) c = n.price.error := by
  rw [← atNode_prepend_binary u w draws ns]
  exact lookup_safe (prepend_binary u w rows ns draws tail) c charged

/-- A singleton must belong to the continuation. Its original position is
shifted by exactly the prefix length, and it still costs zero with no fit
hypothesis, even at the end of the available rows. -/
theorem prepend_singleton (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (p.append fun _ => q))
    (draws : BinaryDraws p rows) (ns : List Ledger.Epoch1.Node)
    (c : ChallengeNode oracleRoles (p.append fun _ => q))
    (single : Subsingleton ((challengeSpec oracleRoles (p.append fun _ => q)).Range c)) :
    ∃ d : ChallengeNode oracleRoles q,
      Subsingleton ((challengeSpec oracleRoles q).Range d) ∧
      phasePosition w c = rows.length + phasePosition u d ∧
      errors (p := p) (BinaryDraws.price rows) (atNode u ns) c = 0 := by
  rcases prepend_node u w draws ns c with ⟨_, _, sample, _⟩ | ⟨d, pos, carrier, cost⟩
  · exact (sample.charged single).elim
  · rw [carrier] at single
    exact ⟨d, single, pos, cost.trans (deterministic u ns d single)⟩

/-- The path pays for every prefix row and exactly the path taken in the
continuation. A stopping child can leave an arbitrary unused suffix. -/
theorem prepend_path (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (p.append fun _ => q))
    (draws : BinaryDraws p rows) (ns : List Ledger.Epoch1.Node)
    (path : Path (p.append fun _ => q)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, atNode w (rows.map Prod.snd ++ ns) c) =
      (rows.map fun row => row.2.price.error).sum +
        ∑ c ∈ challengeNodesOn oracleRoles q (Path.split p (fun _ => q) path).2, atNode u ns c := by
  rw [atNode_prepend_binary u w draws ns, errors, sum_challengeNodesOn_combineDraw]
  refine congrArg₂ (fun x y : ℝ≥0∞ => x + y) ?_ rfl
  have paid := draws.prefix_error (Path.split p (fun _ => q) path).1 rows.length
  rw [List.take_length] at paid
  exact paid

open SheetExtraction in
/-- The original sheet send leaves the split assignment within the same
combined budget on every path. -/
theorem withSheets_prepend_le (s : Spec.Epoch1.Shape)
    (u : Choreo.UniformChallenges q) (w : Choreo.UniformChallenges (p.append fun _ => q))
    (draws : BinaryDraws p rows) {ns : List Ledger.Epoch1.Node} (tail : Fits u ns)
    (path : Path (withSheetsSpec s (p.append fun _ => q))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      withSheetsError s (errors (p := p) (BinaryDraws.price rows) (atNode u ns)) c) ≤
        ((rows.map Prod.snd ++ ns).map fun n => n.price.error).sum := by
  rw [← atNode_prepend_binary u w draws ns]
  exact withSheets_path_le s w _ (prepend_binary u w rows ns draws tail) path

section NilSlots

open CrossingRegistration.AdmittedShape
local notation "replay" => CrossingRegistration.AdmittedShape.replay
open Router.Slots (slotCount quadraticCodec laneCoefficientProtocolSpec foldProtocolSpec
  routerSlotsProtocolSpec routerSlotsRoundError)
open Router.Slots.Virtual (nilProtocolSpec nilRoundError)
open BinaryDraws (price)
open private cycleRows_append linear_rows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

/-- The native window has no prefix exit and no hosted degrees. -/
def nilWindow : Ledger.Epoch1.Window := ⟨.slots, .binary, 17, 2, [], [], []⟩

/-- A single two-lane sample, the scalar native multiplier and the native rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
def nilRows : List (ℕ × Ledger.Epoch1.Node) :=
  (2, ⟨.draw .slotLanes 0, .binary 1⟩) :: (1, ⟨.draw .slotMix 0, .binary 1⟩) ::
    nilWindow.nodes.map fun node => (1, node)

private theorem nil_degrees : nilWindow.degrees = List.replicate 17 2 := by
  unfold nilWindow
  decide

theorem nil_widths :
    nilRows.map Prod.fst = 2 :: 1 :: List.replicate 17 1 ∧ nilRows.length = 19 := by
  rw [nilRows, Ledger.Epoch1.Window.nodes, nil_degrees]
  exact ⟨rfl, rfl⟩

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

/-- Both disabled and enabled-unreserved M give the same slot rows. The
hypotheses concern the selected reservations, not the number of live entries. -/
theorem nil_slot_rows (off : s.placement.integer = none)
    (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0) :
    cycleRows (replay i a).slotEvents = nilRows := by
  obtain ⟨_, _, _, pending, _, inputs⟩ := neither i a load store OracleProtocolSpec.done
  have absent := (unreserved i a (i.placed.integer_none_iff.mp off)).2.2.2.2.1
  have noPending : (replay i a).pending = false := by simp [pending, off]
  have plain : (replay i a).slotInputEvents =
      plainLinear .slotLanes 2 ++ plainLinear .slotMix 1 := by
    simp [inputs, coverageInputs, absent]
  have rounds : sumcheck nilWindow = [.rounds nilWindow] := rfl
  have finish : cycleRows ((replay i a).exit .slots) = [] := rfl
  simp only [ReplayShape.slotEvents, plain, noPending, Bool.false_eq_true, ite_false]
  change cycleRows ((plainLinear .slotLanes 2 ++ plainLinear .slotMix 1) ++
    sumcheck nilWindow ++ (replay i a).exit .slots) = _
  rw [cycleRows_append, cycleRows_append, cycleRows_append, rounds, finish, List.append_nil,
    linear_rows .slotLanes (by decide : 0 < 2), linear_rows .slotMix (by decide : 0 < 1)]
  have window : cycleRows [.rounds nilWindow] = nilWindow.nodes.map fun node => (1, node) := by
    simp only [cycleRows, List.flatMap_cons, List.flatMap_nil, List.append_nil, Event.nodes]
  rw [window]
  rfl

private theorem quadratic_rounds (n : ℕ) (nodes : List Ledger.Epoch1.Node)
    (size : nodes.length = n) :
    BinaryDraws (quadraticCodec.sumcheckProtocolSpec n) (nodes.map fun node => (1, node)) := by
  induction n generalizing nodes with
  | zero =>
    rw [List.length_eq_zero_iff.mp size]
    exact .done
  | succ n ih =>
    cases nodes with
    | nil => simp at size
    | cons node nodes =>
      have step : BinaryDraws quadraticCodec.roundProtocolSpec [(1, node)] :=
        .message fun _ => .scalar .done
      exact step.append (ih nodes (Nat.succ.inj size))

private abbrev nativeRounds :=
  FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ => foldProtocolSpec

private theorem native_draws :
    BinaryDraws nativeRounds (nilWindow.nodes.map fun node => (1, node)) := by
  have size : nilWindow.nodes.length = slotCount := by
    simp only [Ledger.Epoch1.Window.nodes, List.length_map, List.length_zipIdx, nil_degrees,
      List.length_replicate, slotCount]
  have folds : BinaryDraws foldProtocolSpec [] := .message fun _ => .done
  simpa only [List.append_nil] using (quadratic_rounds slotCount nilWindow.nodes size).append folds

private theorem router_draws : BinaryDraws routerSlotsProtocolSpec nilRows :=
  .vector (by decide) (.scalar native_draws)

/-- The guard against a port exit without gathers, the five folds and the
final return introduce no extra challenge. -/
theorem nil_draws : BinaryDraws nilProtocolSpec nilRows := by
  simpa only [List.append_nil] using router_draws.append BinaryDraws.done

private theorem native_price :
    price (s := nativeRounds) (nilWindow.nodes.map fun node => (1, node)) =
      errors (q := foldProtocolSpec) (quadraticCodec.sumcheckRbrError slotCount) (fun _ => 0) := by
  funext c
  obtain ⟨hi, cost⟩ := Configured.LinkProof.codec_cost quadraticCodec slotCount
    (BinaryJoltQed.Protocol.Router → F128) c
  obtain ⟨row, found, _, paid⟩ := native_draws.price_at c
  have inside : PhaseMap.localIndex c < (List.replicate 17 2).length := by
    rw [List.length_replicate]
    exact hi
  simp only [Ledger.Epoch1.Window.nodes, nil_degrees, List.getElem?_map, List.getElem?_zipIdx,
    List.getElem?_eq_getElem inside, List.getElem_replicate, Option.map_some] at found
  cases Option.some.inj found
  exact paid.trans cost.symm

private theorem router_price : price (s := routerSlotsProtocolSpec) nilRows =
    routerSlotsRoundError := by
  let lanes : Ledger.Epoch1.Node := ⟨.draw .slotLanes 0, .binary 1⟩
  let mix : Ledger.Epoch1.Node := ⟨.draw .slotMix 0, .binary 1⟩
  let rounds := nilWindow.nodes.map fun node => (1, node)
  have first : BinaryDraws laneCoefficientProtocolSpec [(2, lanes)] := .vector (by decide) .done
  have second : BinaryDraws (scaleProtocolSpec F128) [(1, mix)] := .scalar .done
  have lanePrice : price (s := laneCoefficientProtocolSpec) [(2, lanes)] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    first.price_singleton.trans (funext fun _ => nodeError_one)
  have mixPrice : price (s := scaleProtocolSpec F128) [(1, mix)] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    second.price_singleton.trans (funext fun _ => nodeError_one)
  have scale := second.price_append nativeRounds rounds
  unfold rounds at scale
  rw [mixPrice, native_price] at scale
  have joined := first.price_append (FreeM.append (scaleProtocolSpec F128) fun _ => nativeRounds)
    ([(1, mix)] ++ rounds)
  unfold rounds at joined
  rw [lanePrice, scale] at joined
  exact joined

/-- Pointwise equality to the error of the actual empty-gather script. -/
theorem nil_price : price (s := nilProtocolSpec) nilRows = nilRoundError := by
  have joined := router_draws.price_done
  rw [router_price] at joined
  exact joined

/-- Attach any fitting continuation at the native slot return. The local
assignment is the verifier's own error on slots and restarts on the tail. -/
theorem prepend_nil_slots (off : s.placement.integer = none)
    (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0)
    (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (nilProtocolSpec.append fun _ => q))
    (ns : List Ledger.Epoch1.Node) (tail : Fits u ns) :
    let budget := (replay i a).slotEvents.flatMap Event.nodes ++ ns
    Fits w budget ∧ atNode w budget = errors nilRoundError (atNode u ns) := by
  intro budget
  unfold budget
  rw [← cycleRows_nodes, nil_slot_rows i a off load store]
  refine ⟨prepend_binary u w nilRows ns nil_draws tail, ?_⟩
  rw [atNode_prepend_binary u w nil_draws ns, nil_price]

private theorem nil_total : (nilRows.map fun row => row.2.price.error).sum = nodeError 36 := by
  have rates : (nilRows.map fun row => row.2.price.error) =
      nodeError 1 :: nodeError 1 :: List.replicate 17 (nodeError 2) := by
    rw [nilRows, Ledger.Epoch1.Window.nodes, nil_degrees]
    rfl
  rw [rates, List.sum_cons, List.sum_cons, List.sum_replicate, nsmul_eq_mul]
  unfold nodeError
  push_cast
  simp only [div_eq_mul_inv]
  ring

/-- An arbitrary typed path pays 36 field shares through the slot return.
Only the path taken in the remaining tree is charged after that return. -/
theorem nil_slots_path (off : s.placement.integer = none)
    (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0)
    (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (nilProtocolSpec.append fun _ => q))
    (ns : List Ledger.Epoch1.Node) (path : Path (nilProtocolSpec.append fun _ => q)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      atNode w ((replay i a).slotEvents.flatMap Event.nodes ++ ns) c) =
      nodeError 36 + ∑ c ∈ challengeNodesOn oracleRoles q
        (Path.split nilProtocolSpec (fun _ => q) path).2, atNode u ns c := by
  rw [← cycleRows_nodes, nil_slot_rows i a off load store, prepend_path u w nil_draws ns,
    nil_total]

end NilSlots

end BinaryJoltQed.Piop.Composition.Epoch1.PathBudget
