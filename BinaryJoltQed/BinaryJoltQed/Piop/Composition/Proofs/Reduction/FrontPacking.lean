import BinaryJoltQed.Piop.Composition.Defs.Reduction.FrontPacking
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix
import BinaryJoltQed.Spec.Proofs.Selection.Epoch1

/-!
# The arithmetic projection on the epoch-1 placement

The selected candidate fixes the pointer width and the optional padding. Removing
the epoch-1 crossing segments from its rectangle list leaves exactly the word and
pointer spans required by the record decoder. Neither the earlier crossing layout
nor positivity of the live M count enters the proof.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.FrontPacking

open Interactive Interaction Verifier.Transcript Integer Integer.Bridge Integer.Records
open private baselineMember upgradedMember from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Layout
open private pointer_bounds span_sizes word_format from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix
open private firstChoice candidateLayout from BinaryJoltQed.Spec.Proofs.Selection.Epoch1
open private padding_of_ranks from BinaryJoltQed.Piop.Composition.Proofs.Front

section Selection

open Spec
open Spec.Epoch1 (Prefix selectPlacement)

/-- An unpadded candidate uses one of the allowed pointer counts. -/
private def Unpadded (t : ℕ) (capacities : Fin Verifier.mClassCount → ℕ)
    (layout : IntegerPlacement) : Prop :=
  ∃ interleave chunks, chunks ∈ pointerFrontier t ∧
    layout = adviceLayout capacities interleave chunks

/-- The epoch-1 prefix changes the area used to score the candidate. The baseline
and every upgrade still come from the same pointer frontier. -/
private theorem trial {t : ℕ} {pre : Prefix} {capacities : Fin Verifier.mClassCount → ℕ}
    {addresses : List AddressChoice} {interleave : Bool} {c : Candidate}
    (h : Spec.Epoch1.selectInteger t pre capacities addresses interleave = some c) :
    ∃ layout, c.placement.integer = some layout ∧ Unpadded t capacities layout := by
  simp only [Spec.Epoch1.selectInteger, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨_, _, xs, base, h⟩ := h
  cases xs with
  | nil => contradiction
  | cons start upgrades =>
    dsimp only at h
    obtain ⟨_, _, place⟩ := List.mem_filterMap.mp (firstChoice h)
    simp only [Option.bind_eq_some_iff] at place
    obtain ⟨_, _, place⟩ := place
    exact ⟨_, candidateLayout place, interleave, _,
      upgradedMember _ _ _ _ (baselineMember base), rfl⟩

/-- Recover the descriptor from the epoch-1 search, including the separate-word
retry and the last padding trial.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_native_entries` -/
private theorem parameters {t b r : ℕ} {pre : Prefix} {capacities : Fin Verifier.mClassCount → ℕ}
    {placement : Spec.Placement} (h : selectPlacement t pre capacities b r = some placement)
    (reserved : (∑ op, capacities op) ≠ 0) :
    ∃ interleave chunks padded, chunks ∈ pointerFrontier t ∧
      placement.integer = some (reservedLayout capacities interleave chunks padded) := by
  simp only [selectPlacement, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h
  obtain ⟨retained, head, h⟩ := h
  split at h
  · rename_i empty
    exact False.elim (reserved empty)
  · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨interleaved, hi, h⟩ := Option.bind_eq_some_iff.mp h
    have valid := trial hi
    split at h
    case' isTrue =>
      obtain ⟨separate, hs, h⟩ := Option.bind_eq_some_iff.mp h
      have selected : ∃ l, (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved).placement.integer = some l ∧ Unpadded t capacities l := by
        split
        · exact trial hs
        · exact valid
      clear valid
      rename' selected => valid
      generalize (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved) = chosen at valid h
    all_goals
      obtain ⟨layout, hl, interleave, chunks, allowed, rfl⟩ := valid
      rw [Option.bind_some, hl] at h
      dsimp only at h
      split at h
      · rename_i rounded ht
        split at h
        · rw [← Option.some.inj h, candidateLayout ht]
          exact ⟨interleave, chunks, true, allowed, rfl⟩
        · rw [← Option.some.inj h, hl]; exact ⟨interleave, chunks, false, allowed, rfl⟩
      · rw [← Option.some.inj h, hl]; exact ⟨interleave, chunks, false, allowed, rfl⟩

/-- The rank count determines whether rounding changed the layout. The word
format and pointer count are the same in both trials. -/
private theorem reservationFields {caps : Fin Verifier.mClassCount → ℕ}
    {interleave padded : Bool} {chunks : ℕ} {integer : IntegerPlacement}
    (chosen : integer = reservedLayout caps interleave chunks padded) :
    let base := adviceLayout caps interleave chunks
    integer.pointerChunks = chunks ∧ integer.inWord = base.inWord ∧
    integer.adviceWidth = base.adviceWidth ∧ integer.upper = base.upper ∧
    integer.ranks = (if decide ((∑ op, caps op) ≠ integer.ranks) then
      2 ^ Nat.clog 2 (∑ op, caps op) else ∑ op, caps op) := by
  dsimp only [reservedLayout] at chosen ⊢
  generalize h : adviceLayout caps interleave chunks = base at chosen ⊢
  have count : base.pointerChunks = chunks := congrArg IntegerPlacement.pointerChunks h.symm
  have total : base.ranks = ∑ op, caps op := congrArg IntegerPlacement.ranks h.symm
  rw [← total]
  have recovered : integer = (if decide (base.ranks ≠ integer.ranks) then
      { base with ranks := 2 ^ Nat.clog 2 base.ranks } else base) := by
    rw [chosen]
    exact padding_of_ranks base padded
  generalize decide (base.ranks ≠ integer.ranks) = rounded at recovered ⊢
  rw [recovered]
  cases rounded <;> exact ⟨count, rfl, rfl, rfl, rfl⟩

end Selection

variable (input : FrontPacking)

/-- The declared reservation drives the decoder, even if every live count is zero. -/
theorem capacity : input.packing.placement.capacity =
    fun op => input.frame.header.integerCapacity op.index :=
  input.layout.reservation.trans input.capacities

/-- The decoder drops exactly the crossing prefix of this header. -/
theorem suffix : input.packing.placement.rectangles =
    input.frame.placement.rects.drop input.frame.header.prefix.segments.length := rfl

/-- In particular the retained rectangles have all the M segment sizes, in order. -/
theorem sizes : input.packing.placement.rectangles.map Spec.Rect.logCells =
    Spec.integerSegments input.frame.logT input.integer := by
  rw [input.suffix, List.map_drop, input.frame.admitted.2.2.2.1,
    Spec.Placement.prefixedSegments, List.drop_left, input.selected]
  simp

/-- The rank count, word stride, upper segment and pointer bounds follow from
selection, independently of the record registration. -/
private theorem descriptor :
    let p := input.packing.placement
    p.ranks = input.integer.ranks ∧
    (input.integer.adviceWidth + if input.integer.inWord then 1 else 0) = p.wordLogStride ∧
    input.integer.upper = (if p.mixed && !p.interleaved then some (p.wideCount, 5) else none) ∧
    (p.interleaved → p.mixed ∧ Nat.clog 2 p.wideCount = Nat.clog 2 p.ranks) ∧
    p.pointerChunks ∈ Spec.pointerFrontier p.logT := by
  let p := input.packing.placement
  let caps := input.frame.header.integerCapacity
  have total := census_sum p (capacities := caps) input.capacity
  have positive : 0 < (MOpcode.all.map p.capacity).sum := by
    change 0 < (MOpcode.all.map input.layout.geometry.integerCapacity).sum
    rw [input.layout.reservation]
    exact input.layout.admitted.reserved
  have reserved : (∑ op, caps op) ≠ 0 := by
    rw [← total]
    exact positive.ne'
  obtain ⟨interleave, chunks, padded, allowed, chosen⟩ :=
    parameters (pre := input.frame.header.prefix) (capacities := caps)
      (t := input.frame.logT) (b := input.frame.logKBytecode) (r := input.frame.logKRam)
      (placement := input.frame.placement) input.frame.admitted.1 reserved
  obtain ⟨pointer, packed, width, upper, rankEq⟩ :=
    reservationFields (Option.some.inj (input.selected.symm.trans chosen))
  have count : p.pointerChunks = chunks := pointer
  have ranks : p.ranks = input.integer.ranks := by
    have nonzero : ((MOpcode.all.map p.capacity).sum != 0) = true := bne_iff_ne.mpr positive.ne'
    rw [Records.RecordPlacement.ranks, nonzero, Bool.and_true, total]
    exact rankEq.symm
  obtain ⟨stride, separate, mixed⟩ := word_format p (capacities := caps) input.capacity
    reserved interleave (by rw [count]; exact packed)
  rw [count] at stride separate
  refine ⟨ranks, ?_, upper.trans separate, mixed, ?_⟩
  · rw [width, packed]
    exact stride
  · rw [count, show p.logT = input.frame.logT from input.time]
    exact allowed

/-- The selected rank count includes padding. -/
theorem ranks : input.packing.placement.ranks = input.integer.ranks :=
  input.descriptor.1

/-- The shared word uses one extra coordinate exactly for interleaved halves. -/
theorem shared : input.packing.placement.sharedSpans = recordSpans input.integer.ranks
    (2 ^ (input.integer.adviceWidth + if input.integer.inWord then 1 else 0)) := by
  rw [RecordPlacement.sharedSpans, input.ranks, input.descriptor.2.1]

/-- A separate upper segment uses the reserved wide ranks only. -/
theorem upper : input.packing.placement.upperSpans = input.integer.upper.toList.flatMap
    fun pair => recordSpans pair.1 (2 ^ pair.2) := by
  rw [input.descriptor.2.2.1, RecordPlacement.upperSpans]
  split
  · simp
  · rfl

/-- The selected pointer digits start after both word segments. -/
theorem pointers : input.packing.placement.pointerSpans = recordSpans input.integer.ranks
    (Spec.pointerCells input.frame.logT input.integer.pointerChunks) := by
  unfold RecordPlacement.pointerSpans RecordPlacement.pointerWidths
  rw [input.ranks, show input.packing.placement.logT = input.frame.logT from input.time]
  rfl

/-- Both physical readers use the same addresses and capacities, without an
assumption comparing the suffixes of two different placements. -/
theorem physical_eq :
    input.physical = physicalAt input.frame input.integer (packedPlan input.packing) := by
  have capacities : input.packing.placement.capacity =
      fun op => input.frame.placement.integerCapacity op.index := by
    rw [Spec.Epoch1.selectedCapacity input.frame.admitted.1]
    exact input.capacity
  have interleaved : input.packing.placement.interleaved = input.integer.inWord := rfl
  simp only [physical, physicalAt, input.suffix, input.shared, input.upper, input.pointers,
    interleaved, capacities]

/-- The rectangle exponents of the M suffix match the decoder's span list. -/
private theorem spanSizes :
    let p := input.packing.placement
    p.rectangles.map Spec.Rect.logCells =
      (p.sharedSpans ++ p.upperSpans ++ p.pointerSpans).map fun s => s.logRecords + s.logWidth := by
  have word : Spec.dyadicSpans (2 ^ input.packing.placement.wordLogStride) =
      [input.packing.placement.wordLogStride] := by
    unfold RecordPlacement.wordLogStride
    split <;> decide
  have upperEq : input.integer.upperSegments =
      input.packing.placement.upperSpans.map (fun span => span.logRecords + span.logWidth) := by
    rw [Spec.IntegerPlacement.upperSegments, input.descriptor.2.2.1, RecordPlacement.upperSpans]
    split
    · rw [span_sizes, show Spec.dyadicSpans (2 ^ 5) = [5] by decide]
      simp
    · rfl
  dsimp only
  rw [input.sizes, Spec.integerSegments, Spec.IntegerPlacement.adviceSegments,
    input.descriptor.2.1, List.map_append, List.map_append, upperEq, input.pointers,
    RecordPlacement.sharedSpans, input.ranks, span_sizes, span_sizes, word]
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.add_comm]

/-- Admission of the arithmetic projection requires only the remaining registration
and dimension checks. The epoch-1 placement supplies allocation, containment,
separation from the native columns and pairwise disjointness.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
theorem admitted (valid : input.ReaderValid) : input.packing.placement.Admitted := by
  let p := input.packing.placement
  have time : p.logT = input.frame.logT := input.time
  have sheets : p.logSheets = input.frame.placement.logSheets := input.sheets
  have widths : p.widths = input.frame.widths := input.widths
  have fit := Spec.Epoch1.selectedIntegerLayout input.frame.admitted.1
  rw [input.selected] at fit
  have positive : p.ranks ≠ 0 := by
    change input.packing.placement.ranks ≠ 0
    rw [Records.RecordPlacement.ranks, show input.packing.placement.capacity =
      input.layout.layout.capacities from input.layout.reservation]
    split
    · exact (Nat.two_pow_pos _).ne'
    · exact input.layout.admitted.reserved.ne'
  refine ⟨valid.scope, valid.entries, valid.trace.1, valid.trace.2, ?_, valid.native,
    ⟨?_, ?_, input.descriptor.2.2.2.1, ?_, input.spanSizes⟩, ?_, ?_, ?_⟩
  · change p.logT + p.logSheets ≤ Spec.maxLogRows
    rw [time, sheets]
    exact input.frame.admitted.2.2.1
  · intro op
    change input.records.liveCount (.m op.index) ≤ input.layout.geometry.integerCapacity op
    rw [input.live, input.layout.reservation]
    exact input.layout.admitted.live_le op
  · change (MOpcode.all.map p.capacity).sum ≤ 2 ^ p.logT
    rw [census_sum p (capacities := input.frame.header.integerCapacity) input.capacity, time]
    exact fit.1
  · rw [ite_eq_right positive]
    exact pointer_bounds input.descriptor.2.2.2.2
  · intro rect member
    rw [input.suffix] at member
    change rect.Inside (p.logT + p.logSheets) ∧
      (Protocol.Layout.usedColumns p.widths ≤ rect.column ∨ 2 ^ p.logT ≤ rect.row)
    rw [time, sheets, widths]
    exact input.frame.admitted.2.2.2.2.1 rect (List.mem_of_mem_drop member)
  · rw [input.suffix]
    have disjoint := input.frame.admitted.2.2.2.2.2
    rw [← List.take_append_drop input.frame.header.prefix.segments.length
      input.frame.placement.rects] at disjoint
    exact (List.pairwise_append.mp disjoint).2.1
  · exact input.capacity.trans (funext fun op => (input.reserved op).symm)

/-- The arithmetic oracle projects the actual epoch-1 sheets using the admitted
decoder. The schedule fixes the split and the primitive sources. -/
def front (valid : input.ReaderValid) (arithmetic : input.Arithmetic) : CommittedFront :=
  MachineProofs.committedFront input.packing (input.admitted valid) arithmetic.levels
    (input.sparse arithmetic.levels).leafSources arithmetic.catalogue Unit Set.univ

/-- The projection uses the recovered sparse schedule on both branches. -/
theorem pinned (valid : input.ReaderValid) (arithmetic : input.Arithmetic) :
    (input.front valid arithmetic).Pinned (input.sparse arithmetic.levels) :=
  ⟨rfl, rfl⟩

open Hosted

variable {input} {valid : input.ReaderValid} {arithmetic : input.Arithmetic}
    {bundle : OracleBundle}

/-- The bridge and registration data still needed on the selected bundle. The
cycle host must work for every report in source order and every coverage draw.
The host supplies no second placement or arithmetic span list.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
structure Host (input : FrontPacking) (valid : input.ReaderValid) (arithmetic : input.Arithmetic)
    (queries : FrontOracles bundle (input.front valid arithmetic).stage) where
  /-- The native program and pointer table on this bundle. -/
  bridge : BridgeView bundle
  /-- The bridge reads the original commitment. -/
  placed : Placement (committedTable bridge)
  /-- The native and arithmetic commitments share the admitted header. -/
  same : placed.frame = input.frame
  /-- The load reservation determines the increment opening. -/
  load : bridge.straddleLoad = (portGeometry placed.frame).occupied .load
  /-- The store reservation determines the store count. -/
  store : bridge.straddleStore = (portGeometry placed.frame).occupied .store
  /-- The bridge prepares sources in the order of the reserved classes. -/
  sources : bridge.composition = Integer.Records.preparedComposition input.layout.layout.capacities
  /-- The native and arithmetic views agree on their public data and pointer digits. -/
  commitment : input.packing.placement.SameCommitment queries.original.f bridge
  /-- The original commitment agrees on every cell, including growth sheets. -/
  cells : ∀ data sheet cycle column,
    (input.front valid arithmetic).stage.witness (queries.original.f data) sheet cycle column =
      placed.witness data
        (Fin.cast (congrArg (2 ^ ·) (input.sheets.trans
          (congrArg (fun f : Spec.Epoch1.PlacedHeader => f.placement.logSheets) same.symm))) sheet)
        (Fin.cast (congrArg (2 ^ ·) (placed.trace.trans commitment.traceLength).symm) cycle) column
  /-- The bridge balances the pointer digits over the selected chunk count. -/
  digits : List.ofFn bridge.pointer.width =
    Protocol.Layout.balancedWidths input.frame.logT input.integer.pointerChunks
  /-- The certificate reads the decoder's pointer spans. -/
  rectangles : bridge.pointer.spans = bridgeSpans input.physical
  /-- The pointer check is fixed before the arithmetic draws. -/
  certificate : PointerCertificateView bridge
  /-- The final opening queries the original columns. -/
  original : Openings.ColumnAccess (committedTable bridge)
  /-- The original query interpolates the actual table. -/
  agrees : original.Agrees
  /-- Registration must handle the endpoints of the joint report. -/
  register : ∀ (claims : MEndpoints) (plan : CyclePlan bridge) (order : EndpointOrder plan claims),
    List.ofFn plan.source = claims.sources → plan.hasIncrement = bridge.straddleLoad →
    ∀ coverage, RegisteredHost (bridge := order.registeredView) placed coverage

/-- Supply the placement equalities to the existing front on either bundle. -/
def Host.setup {queries : FrontOracles bundle (input.front valid arithmetic).stage}
    (host : input.Host valid arithmetic queries) :
    FrontSetup (input.front valid arithmetic) queries where
  bridge := host.bridge
  placed := host.placed
  load := host.load
  store := host.store
  reservation := input.integer
  selected := by rw [host.same]; exact input.selected
  sources := host.sources
  commitment := host.commitment
  sheets := by rw [host.same]; exact input.sheets
  cells := host.cells
  census := by rw [host.same]; exact input.census
  capacities := by
    rw [host.same, Spec.Epoch1.selectedCapacity input.frame.admitted.1]
    exact fun op => congrFun input.capacities op
  ranks := input.ranks
  suffix := by rw [host.same]; exact input.suffix
  interleaved := rfl
  shared := input.shared
  upper := input.upper
  chunks := rfl
  digits := by rw [host.same]; exact host.digits
  rectangles := by
    rw [host.same, host.rectangles]
    exact congrArg bridgeSpans input.physical_eq
  certificate := host.certificate
  original := host.original
  agrees := host.agrees
  register := host.register

/-- Run the selected arithmetic checks and continue on their actual split and
sparse draws. A positive reservation uses this path even with no live M record.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def run (input : FrontPacking) (valid : input.ReaderValid) (arithmetic : input.Arithmetic)
    (single : ∀ one, input.Host valid arithmetic
      (FrontOracles.single (input.front valid arithmetic).stage one))
    (multiple : arithmetic.levels.nonterminalCount ≠ 0 → input.Host valid arithmetic
      (FrontOracles.multiple (input.front valid arithmetic).stage)) :
    Batches (input.front valid arithmetic).stage.bundle :=
  let stage := (input.front valid arithmetic).stage
  if one : arithmetic.levels.nonterminalCount = 0 then
    let next := fun result : Unit × stage.Split =>
      Batches.applyBatch (sparseDraw Unit stage.bundle (stage.sparseShape result.2).drawCount)
        result.1 (fun _ => some (Ledger.bridgeId .sparsePrologue)) ((single one).setup.afterDraw result.2)
    match arithmetic.plan.prime with
    | .fixed => Batches.applyBatch (stage.singleFront one (fixedSource arithmetic.plan.rank)) ()
        (PhaseMap.single stage (PhaseMap.fixed stage.plan.system arithmetic.plan.rank)) next
    | .sampled choice => Batches.applyBatch
        (stage.idealSingleFront one (idealInterval arithmetic.plan.rank choice)) ()
        (PhaseMap.single stage (PhaseMap.sampled stage.plan.system
          (idealInterval arithmetic.plan.rank choice))) next
  else
    let next := fun result : Unit × stage.Split =>
      Batches.applyBatch (sparseDraw Unit stage.extended (stage.sparseShape result.2).drawCount)
        result.1 (fun _ => some (Ledger.bridgeId .sparsePrologue)) ((multiple one).setup.afterDraw result.2)
    match arithmetic.plan.prime with
    | .fixed => Batches.applyBatch (stage.bitzFront (fixedSource arithmetic.plan.rank)) ()
        (PhaseMap.multiple stage (PhaseMap.fixed stage.plan.system arithmetic.plan.rank)) next
    | .sampled choice => Batches.applyBatch
        (stage.idealBitzFront (idealInterval arithmetic.plan.rank choice)) ()
        (PhaseMap.multiple stage (PhaseMap.sampled stage.plan.system
          (idealInterval arithmetic.plan.rank choice))) next

end BinaryJoltQed.Piop.Composition.Epoch1.FrontPacking
