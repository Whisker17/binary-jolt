import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Router
import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Schedule
import BinaryJoltQed.Piop.Ledger.Proofs.Statements

/-!
# Prices of the epoch-1 sites after the router

Each result gives the physical loss, the coordinate count or the degrees of one site or window
of the epoch-1 schedule after the router's cycle rounds, as in the price table of the epoch-1
plan. A product has record dimension $m_P$, the M table $m$; $t$, $a$, $b$ and $D$ are the
trace, RAM and program-table exponents and the reduction degree. The outer and router sites
are in `Piop/Ledger/Proofs/Epoch1/Router.lean`.

## Main results

* `ReplayShape.pointerCertificate_price`, `output_price`, `ramProtect_price`,
  `binaryRecords_price`, `ports_price`: the site prices.
* `ReplayShape.read_degrees`: GF pair reads raise the last $5 + t$ read rounds to degree 4.
* `ReplayShape.cycles_batching`, `bytecode_challenges`, `reduction_challenges`,
  `familyGammas_price`: the derived native and family coefficients.
* `ReplayShape.growth_columns`, `ReplayShape.direct_rho`: the two trace openings.
* `ReplayShape.base_binaryLossSum`: the base path costs $70 + (16 + D)t + 4a + 2b$.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

namespace ReplayShape

open private group_length pointer_losses linear_loss from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private mem_main mem_draw not_in_sumcheck in_branch mem_squeezes from
  BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Router

variable (shape : ReplayShape)

/-- The pointer certificate of a reserved M table costs $m + 3$: the source gathers, the
coverage coefficient, the record point and the mirrors in one relation. The column reads add
coordinates in a separate relation. -/
theorem pointerCertificate_price {bridge : BridgePlan} (hreserved : shape.reserved = some bridge)
    (hsources : 0 < bridge.sourceCount) (hmirrors : 0 < mirrorDraws bridge.widths) :
    ∃ squeeze, shape.squeezeAt .pointerCertificate = some squeeze ∧
      squeeze.loss = bridge.logRecords + 3 ∧
      squeeze.coordinates = bridge.sourceCount + 1 + bridge.logRecords +
        mirrorDraws bridge.widths + bridge.readCount := by
  have hc : coordinates bridge.sharedGroups = bridge.sourceCount + 1 + bridge.logRecords +
      mirrorDraws bridge.widths + bridge.readCount := by
    simp only [coordinates, BridgePlan.sharedGroups, BridgePlan.pointerGroups,
      List.map_append, List.sum_append, group_length]
    rfl
  refine ⟨_, shape.squeezeAt_of_draw (.phase 1) [bridge.sharedGroups]
    ((.recordCoefficients, bridge.sourceCount + 1) ::
      if bridge.readCount = 0 then [] else [(.columnReads, bridge.readCount)]) ?_
    (by simp only [List.flatten_singleton, hc]; omega), ?_, ?_⟩
  · intro f g ps sh
    simp [mem_main shape (site := .pointerCertificate) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, hreserved]
  · simpa only [Squeeze.loss, Squeeze.groups, List.flatten_singleton] using
      (pointer_losses hsources.ne' hmirrors.ne').2
  · simpa only [Squeeze.coordinates, Squeeze.groups, List.flatten_singleton] using hc

private theorem output_loss (a n : ℕ) :
    phaseLoss (group (.point a) 0 ++ group (.linear (3 + 3 * n)) 1) = max a 1 := by
  cases a <;> simp [group, GroupKind.len, phaseLoss, relationBit, GroupKind.loss]

/-- The output point carries the register reads as a disjoint tail, so it costs $\max(a, 1)$. -/
theorem output_price : ∃ squeeze, shape.squeezeAt .output = some squeeze ∧
    squeeze.loss = max shape.logKRam 1 ∧
    squeeze.coordinates = shape.logKRam + 3 + 3 * shape.pairReads.toNat := by
  let groups := group (.point shape.logKRam) 0 ++ group (.linear (3 + 3 * shape.pairReads.toNat)) 1
  have hc : coordinates groups = shape.logKRam + 3 + 3 * shape.pairReads.toNat := by
    simp only [groups, coordinates, List.map_append, List.sum_append, group_length, add_assoc]
    rfl
  refine ⟨_, shape.squeezeAt_of_draw (.phase 1) [groups]
    [] ?_
    (by simp only [List.flatten_singleton, hc]; omega), ?_, ?_⟩
  · intro f g ps sh
    simp [mem_main shape (site := .output) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, groups]
  · simpa only [Squeeze.loss, Squeeze.groups, List.flatten_singleton, groups] using
      output_loss shape.logKRam shape.pairReads.toNat
  · simpa only [Squeeze.coordinates, Squeeze.groups, List.flatten_singleton] using hc

/-- With crossings, `RamProtect` costs $a + 2$ when the store writes and 1 for loads alone. -/
theorem ramProtect_price (hcross : shape.crossings ≠ []) :
    ∃ squeeze, shape.squeezeAt .ramProtect = some squeeze ∧
      squeeze.loss = if shape.store.isSome then shape.logKRam + 2 else 1 := by
  have hp : 0 < coordinates shape.protectGroups ∧
      phaseLoss shape.protectGroups = if shape.store.isSome then shape.logKRam + 2 else 1 := by
    cases hw : shape.store.isSome <;> cases ha : shape.logKRam <;>
      simp [protectGroups, ramProtectGroups, hw, ha, coordinates, group, GroupKind.len,
        phaseLoss, relationBit, GroupKind.loss] <;> omega
  refine ⟨_, shape.squeezeAt_of_draw (.phase 1) [shape.protectGroups]
    [] ?_
    (by simpa using hp.1.ne'), ?_⟩
  · intro f g ps sh
    simp [mem_main shape (site := .ramProtect) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, hcross, List.isEmpty_iff]
  · simpa only [Squeeze.loss, Squeeze.groups, List.flatten_singleton] using hp.2

/-- A product's record phase costs $m_P + 2$: its source coefficients, its point and its
mirrors in one relation. -/
theorem binaryRecords_price {product : Product} {dims : ProductShape}
    (hmem : (product, dims) ∈ shape.products) (hmirrors : 0 < shape.productMirrors dims) :
    ∃ squeeze, shape.squeezeAt (.binaryRecords product) = some squeeze ∧
      squeeze.loss = dims.recordBits + 2 ∧
      squeeze.coordinates = product.recordCoefficients + dims.recordBits + shape.productMirrors dims := by
  have hcoeff : 0 < product.recordCoefficients := by cases product <;> decide
  have hc : coordinates (shape.recordGroups product dims) =
      product.recordCoefficients + dims.recordBits + shape.productMirrors dims := by
    simp only [coordinates, recordGroups, List.map_append, List.sum_append, group_length]
    rfl
  refine ⟨_, shape.squeezeAt_of_draw (.phase 1) [(shape.recordGroups product dims)]
    [] ?_
    (by simp only [List.flatten_singleton, hc]; omega), ?_, ?_⟩
  · intro f g ps sh
    simp only [mem_main shape (site := .binaryRecords product) rfl]
    cases product <;> cases ha : shape.gf <;> cases hb : shape.cl <;>
      simp [products, ha, hb] at hmem <;> subst_vars <;>
      simp [ha, hb, products, slotInputEvents, cycleEvents, readEvents,
        imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
        ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]
  · cases hr : dims.recordBits <;>
      simp [Squeeze.loss, Squeeze.groups, recordGroups, group, GroupKind.len, hcoeff.ne',
        hr, hmirrors.ne', phaseLoss, relationBit, GroupKind.loss] <;> omega
  · simpa only [Squeeze.coordinates, Squeeze.groups, List.flatten_singleton] using hc

/-- The port parameters cost the largest of $m + 3$ over load families and $m + 4$ over store
families, each family in its own relation. -/
theorem ports_price (hcross : shape.crossings ≠ []) (hcycle : 0 < shape.cycleMirrors)
    (hbase : 0 < shape.baseMirrors) :
    ∃ squeeze, shape.squeezeAt .ports = some squeeze ∧
      squeeze.loss = (shape.crossings.map fun (family, records) =>
        records + 3 + (decide (family = .store)).toNat).foldr max 0 := by
  have hp : 0 < coordinates shape.portGroups ∧
      phaseLoss shape.portGroups = (shape.crossings.map fun (family, records) =>
        records + 3 + (decide (family = .store)).toNat).foldr max 0 := by
    rcases hl : shape.load with _ | (_ | load) <;>
      rcases hs : shape.store with _ | (_ | store) <;>
      simp [crossings, hl, hs] at hcross
    all_goals
      simp [portGroups, crossings, hl, hs, coordinates, group, GroupKind.len,
        hcycle.ne', hbase.ne', phaseLoss, relationBit, GroupKind.loss] <;> omega
  refine ⟨_, shape.squeezeAt_of_draw (.phase 1) [shape.portGroups]
    [] ?_
    (by simpa using hp.1.ne'), ?_⟩
  · intro f g ps sh
    simp [mem_main shape (site := .ports) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]
  · simpa only [Squeeze.loss, Squeeze.groups, List.flatten_singleton] using hp.2

private theorem rounds_mem (w : Window) (hr : 0 < w.rounds) :
    Event.rounds w ∈ sumcheck w := by
  have h : w.rounds ≤ (hostedDegrees w.rounds w.degree w.members).length := by
    simp only [hostedDegrees, List.length_ofFn]
    induction w.members with
    | nil => exact le_rfl
    | cons ds ms ih => exact le_trans ih (le_max_right _ _)
  have hn := (hr.trans_le h).ne'
  simp only [sumcheck, List.isEmpty_iff, ← List.length_eq_zero_iff, hn, ite_false,
    List.mem_singleton]

private theorem hosted_tail (n k : ℕ) (fits : k ≤ n) :
    hostedDegrees n 3 [List.replicate k 4] =
      List.replicate (n - k) 3 ++ List.replicate k 4 := by
  apply List.ext_getElem
  · simp [hostedDegrees, max_eq_right fits, Nat.sub_add_cancel fits]
  · intro i hi hj
    by_cases hp : i < n - k
    · rw [List.getElem_append_left (by simpa using hp)]
      simp [hostedDegrees, Hosted.paddedDegree, max_eq_right fits, show ¬ n ≤ i + k by omega]
    · rw [List.getElem_append_right (by simpa using Nat.le_of_not_gt hp)]
      simp [hostedDegrees, Hosted.paddedDegree, max_eq_right fits, show n ≤ i + k by omega,
        List.get_eq_getElem] <;> decide

/-- **The read rounds**: $a + t$ cubic rounds, except that GF pair reads raise the register
relation, and with it the last $5 + t$ rounds, to degree 4.
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::RegistersReadCheckingSymbolic::degree` -/
theorem read_degrees (hram : 5 ≤ shape.logKRam) :
    ∃ window, shape.windowAt .read = some window ∧
      window.degrees = if shape.pairReads then
        List.replicate (shape.logKRam - 5) 3 ++ List.replicate (5 + shape.logT) 4
      else List.replicate (shape.logKRam + shape.logT) 3 := by
  let w : Window := ⟨.read, .binary, shape.logKRam + shape.logT, 3, shape.readMembers, [], []⟩
  have hm := rounds_mem w (by dsimp [w]; omega)
  refine ⟨w, shape.windowAt_of_mem (w := w) ?_, ?_⟩
  · dsimp only [w] at hm ⊢
    simp only [schedule, readEvents, List.mem_append, hm, or_true, true_or]
  · simp only [w, Window.degrees, List.getD_nil, Nat.max_zero]
    rw [List.zipIdx_map_fst]
    unfold readMembers
    split
    · rw [hosted_tail _ _ (by omega), show shape.logKRam + shape.logT - (5 + shape.logT) =
        shape.logKRam - 5 by omega]
    · simp [hostedDegrees, Hosted.paddedDegree, List.ofFn_const]

private theorem linear_price {site : Site} {count : ℕ} (hpos : 0 < count)
    (hsite : ∀ f g ps sh, Event.squeeze ⟨site, f, g, ps, sh⟩ ∈ shape.schedule ↔
      Event.squeeze ⟨site, f, g, ps, sh⟩ ∈ plainLinear site count) :
    ∃ squeeze, shape.squeezeAt site = some squeeze ∧
      squeeze.coordinates = count ∧ squeeze.loss = 1 := by
  have hc : coordinates [group (.linear count) 0].flatten = count := by
    simp only [List.flatten_singleton, coordinates, group_length]
    rfl
  exact ⟨_, shape.squeezeAt_of_draw .plain _ [] hsite (by rw [hc]; exact hpos.ne'),
    hc, by simpa only [Squeeze.loss, Squeeze.groups, List.flatten_singleton] using
      linear_loss hpos.ne'⟩

/-- The five native members of the cycle batch draw no challenge, and the batch draws five
native batching coefficients and one per hosted member.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
theorem cycles_batching : shape.squeezeAt (.challenges .cycles) = none ∧
    ∃ squeeze, shape.squeezeAt (.batching .cycles) = some squeeze ∧
      squeeze.coordinates = 5 + shape.cycleMembers.length ∧ squeeze.loss = 1 := by
  constructor
  · unfold squeezeAt
    apply List.find?_eq_none.mpr
    rintro ⟨site, f, g, ps, sh⟩ hmem heq
    have : site = .challenges .cycles := of_decide_eq_true heq
    subst site
    have h := (mem_squeezes shape _).mp hmem
    simp [mem_main shape (site := (.challenges .cycles)) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap] at h
  · apply shape.linear_price (by omega)
    intro f g ps sh
    simp [mem_main shape (site := (.batching .cycles)) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]

/-- The bytecode batch draws `bytecodeChallenges` native challenges at loss 1. -/
theorem bytecode_challenges : ∃ squeeze, shape.squeezeAt (.challenges .bytecode) = some squeeze ∧
    squeeze.coordinates = shape.bytecodeChallenges ∧ squeeze.loss = 1 := by
  apply shape.linear_price (by unfold bytecodeChallenges; omega)
  intro f g ps sh
  simp [mem_main shape (site := (.challenges .bytecode)) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]

/-- The cycle reduction draws `reduceChallenges` native challenges at loss 1. -/
theorem reduction_challenges :
    ∃ squeeze, shape.squeezeAt (.challenges .reduction) = some squeeze ∧
      squeeze.coordinates = shape.reduceChallenges ∧ squeeze.loss = 1 := by
  apply shape.linear_price (by unfold reduceChallenges; omega)
  intro f g ps sh
  simp [mem_main shape (site := (.challenges .reduction)) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap]

/-- Each family group draws one coefficient per ordered claim, at loss 1.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted` -/
theorem familyGammas_price {family : FamilyGroup} {tensor deferred : ℕ}
    (hmem : (family, tensor, deferred) ∈ shape.familyGroups) (hpos : 0 < tensor + deferred) :
    ∃ squeeze, shape.squeezeAt (.familyGammas family) = some squeeze ∧
      squeeze.coordinates = tensor + deferred ∧ squeeze.loss = 1 := by
  have nodup : (shape.familyGroups.map Prod.fst).Nodup := by
    unfold familyGroups
    split
    · simp
    · cases shape.gf <;> cases shape.cl <;> split_ifs <;> simp
  apply shape.linear_price hpos
  intro f g ps sh
  have haux : Event.squeeze ⟨.familyGammas family, f, g, ps, sh⟩ ∈
      shape.familyGroups.flatMap (fun (i, j, k) =>
        draw (.familyGammas i) .plain [group (.linear (j + k)) 0]) ↔
      Event.squeeze ⟨.familyGammas family, f, g, ps, sh⟩ ∈
        plainLinear (.familyGammas family) (tensor + deferred) := by
    rw [List.mem_flatMap]
    constructor
    · rintro ⟨⟨i, j, k⟩, hi, he⟩
      have hfi : family = i := Site.familyGammas.inj
        ((mem_draw _ _ _ _ _ _ _ _ _).mp he).1
      have eq := List.inj_on_of_nodup_map nodup hmem hi hfi
      cases eq
      exact he
    · exact fun h => ⟨_, hmem, h⟩
  simpa [mem_main shape (site := (.familyGammas family)) rfl, slotInputEvents, cycleEvents,
    readEvents, imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents,
    plainLinear, ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch,
    List.mem_flatMap] using haux

/-- After growth, the column opening draws one $\delta$ per trace column and runs
$8 + s$ rounds over the committed sheets.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream` -/
theorem growth_columns (hgrows : shape.grows) :
    (∃ squeeze, shape.squeezeAt (.challenges .columns) = some squeeze ∧
      squeeze.coordinates = 256 * 2 ^ shape.logSheets) ∧
    ∃ window, shape.windowAt .columns = some window ∧
      window.rounds = 8 + shape.logCommittedSheets := by
  constructor
  · obtain ⟨s, hs, hc, _⟩ := shape.linear_price (site := .challenges .columns)
      (count := shape.traceColumns) (by unfold traceColumns; positivity) (by
        intro f g ps sh
        simp [mem_main shape (site := (.challenges .columns)) rfl, slotInputEvents, cycleEvents,
          readEvents, imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents,
          plainLinear, ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch,
          List.mem_flatMap, hgrows])
    exact ⟨s, hs, hc⟩
  · let w : Window := ⟨.columns, .binary, 8 + shape.logCommittedSheets, 2, [], [], []⟩
    have hm := rounds_mem w (by dsimp [w]; omega)
    refine ⟨w, shape.windowAt_of_mem (w := w) ?_, rfl⟩
    dsimp only [w] at hm ⊢
    simp only [schedule, openingEvents, hgrows, ite_true, List.mem_append, hm, or_true, true_or]

/-- Without growth, the direct opening draws the eight late coordinates $\rho$, which the
ledger does not charge.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem direct_rho (hgrows : shape.grows = false) :
    ∃ squeeze, shape.squeezeAt .rho = some squeeze ∧ squeeze.coordinates = 8 ∧
      squeeze.nodes = [] := by
  refine ⟨_, shape.squeezeAt_of_draw .opening [group (.point 8) 0] [] ?_ (by decide),
    rfl, rfl⟩
  intro f g ps sh
  simp [mem_main shape (site := .rho) rfl, slotInputEvents, cycleEvents, readEvents,
      imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents, plainLinear,
      ReplayShape.exit, Epoch1.exit, mem_draw, not_in_sumcheck, in_branch, List.mem_flatMap, hgrows]

private def eventLoss (events : List Event) : ℕ :=
  ((events.flatMap Event.nodes).map (binaryLoss ·.price)).sum

private theorem eventLoss_append (xs ys : List Event) :
    eventLoss (xs ++ ys) = eventLoss xs + eventLoss ys := by
  simp [eventLoss]

private theorem native_rounds_loss (stage : Stage) (rounds degree : ℕ) :
    eventLoss (sumcheck ⟨stage, .binary, rounds, degree, [], [], []⟩) = rounds * degree := by
  have hd : hostedDegrees rounds degree [] = List.replicate rounds degree := by
    simp [hostedDegrees, Hosted.paddedDegree, List.ofFn_const]
  by_cases hz : rounds = 0
  · subst rounds
    simp [eventLoss, sumcheck, hd]
  simp only [eventLoss, sumcheck, hd, List.isEmpty_iff, ← List.length_eq_zero_iff,
    List.length_replicate, hz, ite_false, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    Event.nodes, Window.nodes, Window.degrees, List.getD_nil, Nat.max_zero, List.map_map,
    Function.comp_def, Field.price, binaryLoss]
  rw [List.zipIdx_map_fst, List.zipIdx_map_fst, List.sum_replicate, nsmul_eq_mul]
  rfl

private theorem draw_loss (site : Site) (guard : Guard) (groups : List ChallengeGroup)
    (hguard : guard.priced) (hpos : 0 < coordinates groups) :
    eventLoss (draw site guard [groups]) = phaseLoss groups := by
  simp [eventLoss, draw, fieldDraw, hpos.ne', Event.nodes, Squeeze.nodes, hguard, Field.price,
    binaryLoss]

private theorem linear_draw_loss (site : Site) (n : ℕ) :
    eventLoss (draw site .plain [group (.linear n) 0]) = if n = 0 then 0 else 1 := by
  by_cases hn : n = 0
  · subst n
    rfl
  have hpos : 0 < coordinates (group (.linear n) 0) := by
    rw [coordinates, group_length]
    exact Nat.pos_of_ne_zero hn
  rw [draw_loss _ _ _ rfl hpos, linear_loss hn]
  simp [hn]

/-- **The base path** without extensions, image or growth costs $70 + (16 + D)t + 4a + 2b$:
the five native cycle members draw no challenge. -/
theorem base_binaryLossSum (logT logKRam logKBytecode : ℕ) (widths : Protocol.Layout.ChunkWidths)
    (hram : 0 < logKRam) :
    (baseShape logT logKRam logKBytecode widths).binaryLossSum =
      70 + (16 + Verifier.Stages.Reduce.Cycles.degreeFor widths) * logT + 4 * logKRam +
        2 * logKBytecode := by
  let b := baseShape logT logKRam logKBytecode widths
  have hf2 : 0 < coordinates (group (.point (6 + logT)) 0) := by
    rw [coordinates, group_length]
    change 0 < 6 + logT
    omega
  have hf2loss : phaseLoss (group (.point (6 + logT)) 0) = 6 + logT := by
    simp [group, GroupKind.len, phaseLoss, relationBit, GroupKind.loss]
  have hout : 0 < coordinates (group (.point logKRam) 0 ++ group (.linear 3) 1) := by
    rw [coordinates, List.map_append, List.sum_append, group_length, group_length]
    change 0 < logKRam + 3
    omega
  have houtput : phaseLoss (group (.point logKRam) 0 ++ group (.linear 3) 1) = logKRam :=
    (output_loss logKRam 0).trans (max_eq_left hram)
  have hempty (site : Site) : eventLoss (draw site (.phase 1) [[]]) = 0 := rfl
  have hcheck (c : Check) : eventLoss [.check c] = 0 := rfl
  have hexit (stage : Stage) : eventLoss (b.exit stage) = 0 := rfl
  have hreduce : b.reduceChallenges ≠ 0 := by unfold reduceChallenges; omega
  change eventLoss b.schedule = _
  simp only [schedule, outerEvents, slotEvents, slotInputEvents, cycleEvents, readEvents,
    imageEvents, valueEvents, bytecodeEvents, reductionEvents, plainLinear,
    show b.frontEvents = [] from rfl, show b.front = none from rfl,
    show b.outerMembers = [] from rfl, show b.products = [] from rfl,
    show b.crossings = [] from rfl, show b.reserved = none from rfl,
    show b.gathered = false from rfl, show b.pending = false from rfl,
    show b.linkGroups = [] from rfl, show b.cycleMembers = [] from rfl,
    show b.pairReads = false from rfl, show b.readMembers = [] from rfl,
    show b.committed = false from rfl, show b.bytecodeChallenges = 17 from rfl,
    show b.portGroups = [] from rfl, show b.bytecodeMembers = [] from rfl,
    show b.familyGroups = [] from rfl, show b.familyReduction = false from rfl,
    show b.logT = logT from rfl, show b.logKRam = logKRam from rfl,
    show b.logKBytecode = logKBytecode from rfl,
    show b.reduceDegree = Verifier.Stages.Reduce.Cycles.degreeFor widths from rfl,
    f2Groups, Option.map_none, Option.getD_none, Option.toList_none, Option.isSome_none,
    List.flatMap_nil, List.zipIdx_nil, List.length_nil, List.isEmpty_nil, List.nil_append,
    List.append_nil, Bool.false_eq_true, Bool.toNat_false, ↓reduceIte, Nat.add_zero, Nat.mul_zero]
  simp only [eventLoss_append, native_rounds_loss, linear_draw_loss,
    draw_loss .f2 (.phase 1) _ rfl hf2, hf2loss, draw_loss .output (.phase 1) _ rfl hout,
    houtput, hempty, hexit, hcheck, show eventLoss b.openingEvents = 0 from rfl,
    hreduce, Nat.one_ne_zero, OfNat.ofNat_ne_zero, ↓reduceIte]
  ring

end ReplayShape

end BinaryJoltQed.Piop.Ledger.Epoch1
