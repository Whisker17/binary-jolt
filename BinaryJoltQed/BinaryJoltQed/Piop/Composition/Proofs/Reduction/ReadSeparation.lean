import BinaryJoltQed.Constraints.Run.Proofs.Statements
import BinaryJoltQed.Cycle.Straddle.Decode
import BinaryJoltQed.Cycle.Straddle.Records
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Agreement
import BinaryJoltQed.Spec.Full.Proofs.Header

/-!
# Origin of the virtual read support

The key identity on each live table fixes the kind and byte offset at the
record's own cycle. A native store at such a cycle has the empty store form.
The argument is pointwise before any read draw and never divides by a weight.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript
open Router.Cycles (ConfiguredOracles)
open Router.Slots (Checked)
open Reduce.Cycles (TableView)
open Reduce.Ports (occupiedFamilies StraddlePair)
open Straddle (Family KeyAgreement KeyCycle TableKeyLinkAt linkCycleOf
  tableKey_agrees keyAgreement_of_keyAgrees)
open Memory.Read (ReadConfig ReadBits ReadInput PortHooks PortReadsDisjoint readFieldTable
  configuredInputLanguage configuredRoundError portTrueValues portEndpoints CarriesThroughRounds)
open Memory.Read.Epoch1 (ReadPlan readProtocol readShare readTable_toPortPlan RecordWeights)
open Constraints.Run (ListsProgram laneRow laneRow_of_storesRow store_digit)
open Constraints.Run.Epoch1 (laneBase laneWitness LaneRowsHold CrossingRow)
open Protocol (laneParts)
open Protocol.Tables (OneHot ofBool)
open Bytecode (Configuration BytecodeRow BaseWords SourceParts stores straddles)
open Rv64i (Word Instr Program store_access_width)
open Spec.Epoch1 (PlacedHeader familyKind)
open private Rv64i.Configured.lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private reader_mem from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
open private Native.digits_bound from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native
open private Memory.Read.Epoch1.charP_of_two from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle} {p : Placement v}

/-- Even an idle reservation has an entry in a domain enabled by the registration. -/
private theorem reservation_enabled (frame : PlacedHeader) (f : Family)
    (mem : f ∈ occupiedFamilies (portGeometry frame)) :
    frame.registration.configuration.zicclsm = true := by
  have reserved : frame.ranks f ≠ 0 := bne_iff_ne.mp (List.mem_filter.mp mem).2
  have enabled := Full.Epoch1.enabled_of_admitted (Bool.and_eq_true_iff.mp frame.records).2
  unfold Full.Epoch1.RecordEntries.enabled at enabled
  by_contra off
  apply reserved
  have empty : (frame.header.records.filter (fun e => e.type.family == familyKind f)) = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro e he
    obtain ⟨present, same⟩ := List.mem_filter.mp he
    have on : e.type.family.enabled frame.registration.configuration = true :=
      List.all_eq_true.mp enabled e present
    rw [eq_of_beq same] at on
    apply off
    cases f <;> exact on
  simp [Spec.Epoch1.PlacedHeader.ranks, Spec.Epoch1.Header.familyReserved,
    Full.Epoch1.familyCapacity, empty]

/-- Only the range of the decoded digits is needed to recover the offset.
The two-word window check belongs to the RAM history argument. -/
private theorem base_bound (frame : PlacedHeader) (d : frame.Sheets) (f : Family) (i : ℕ) :
    ((frame.decodeTable d f).row i).baseWord < 2 ^ frame.logKRam := by
  let read := fun digit => frame.readRecord d (.crossing (.base f i digit))
  have h := Native.digits_bound read (Spec.straddleWidths frame.logKRam) 0
  simp only [Nat.zero_add, pow_zero, Spec.straddleSum] at h
  change Spec.readPointer (Spec.straddleWidths frame.logKRam) read < 2 ^ frame.logKRam
  rw [Spec.readPointer, Spec.pointerIndicators, List.map_map]
  exact h

/-- A linked class and a lowered store force the old native word to be unchanged.
No load result, store delta, parity or old-word opening is used.
`crates/binary-jolt-arith/src/decode.rs::store_form_for` -/
private theorem split_idle {cfg : Configuration} {low pc : Word} {i : Instr}
    {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {pair : StraddlePair} {word : ℕ}
    (lines : cfg.ZicclsmLines) (lower : Rv64i.Configured.lower cfg low pc i = some row)
    (pos : parts.pos.toNat < 64)
    (lane : Lane.CycleRelation (Rv64i.Configured.laneWords cfg low row base parts))
    (origin : KeyAgreement cfg row parts pair word)
    (cross : straddles pair.kind.width pair.offset = true) (gate : stores row = true) :
    parts.inc = 0 := by
  have width := BytecodeRow.width_of_access_kind origin.kind
  cases access : i.isAccess with
  | false =>
    rw [Rv64i.Configured.access_width_eq_none_of_lower_of_no_access lower access] at width
    contradiction
  | true =>
    have ordinary : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(Rv64i.Configured.lower_of_base_instruction _ _ _ _ ordinary).1] at lower
    cases lower
    cases i with
    | load => simp at gate
    | store op src reg imm =>
      rw [store_access_width] at width
      rw [← Option.some.inj width, origin.offset, straddles, decide_eq_true_eq] at cross
      have decoded := (Rv64i.Configured.laneWords_relation _ _ _ _ _ pos).mp lane
      have update := ((Rv64i.Configured.store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp
        decoded).2.2.1
      rw [ite_eq_right (Nat.not_le.mpr cross.2)] at update
      simpa using congrArg (fun x => base.ramReadValue ^^^ x) update
    | _ => contradiction

/-- Fetch the store digit and the instruction from the same bytecode index.
The field gate and the Boolean lane witness use the same trace columns. -/
private theorem native_gate (n : Memory.Bytecode.NativeConfiguration a)
    (B : BitTable a) (rows : List CrossingRow) {prog : Program}
    (listed : ListsProgram n.configuration prog a.lowestAddress.toBitVec n.pub)
    (lines : n.configuration.ZicclsmLines) (j : Fin (2 ^ a.logT))
    (hot : ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths, OneHot (B j) c.1 c.2)
    (lane : Lane.Holds (laneWitness rows B a.widths n.pub n.configuration
      a.lowestAddress.toBitVec j))
    {pair : StraddlePair} {word : ℕ}
    (origin : KeyAgreement n.configuration (laneRow n.configuration B a.widths n.pub j)
      (laneParts B a.widths j) pair word)
    (cross : straddles pair.kind.width pair.offset = true) (bit : Fin 64) :
    Protocol.Tables.store a.widths (readFieldTable B) n.pub j *
      Protocol.Tables.incTable (readFieldTable B) bit j = 0 := by
  have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
  obtain ⟨bound, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := F128) a.widths B j hot
  let k : Fin (2 ^ a.logKBytecode) := ⟨_, bound⟩
  have store : Protocol.Tables.store a.widths (readFieldTable B) n.pub j =
      ofBool (n.pub.store k) := fetch (fun l => ofBool (n.pub.store l))
  rw [store]
  cases gate : n.pub.store k with
  | false => simp [ofBool]
  | true =>
    have valid : n.pub.valid k = true := by
      cases ok : n.pub.valid k with
      | true => rfl
      | false =>
        have disabled : n.pub.store k = false := (n.encoded.invalid k ok).2.2.2.2.2.1
        exact (Bool.false_ne_true (disabled.symm.trans gate)).elim
    obtain ⟨i, row, _, lower, stored⟩ := listed k valid
    obtain ⟨_, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) a.widths B j hot
    have same := laneRow_of_storesRow n.configuration B a.widths n.pub a.lowestAddress.toBitVec
      k i row j lower stored read
    have rel := (Lane.holds_witness_iff _).mp lane
    rw [same] at rel origin
    rw [stored.store, store_digit] at gate
    have idle := split_idle lines lower (Protocol.laneParts_pos_lt B a.widths j) rel origin cross gate
    have inc : Protocol.Tables.incTable (readFieldTable B) bit j =
        ofBool ((laneParts B a.widths j).inc.getLsbD bit.val) := by
      rw [laneParts, Protocol.getLsbD_boolWord]
      exact Protocol.Tables.column_ofBool B j _
    rw [inc, idle]
    simp [ofBool]

/-- Grouping by cycle does not require distinct pointers. If the gated increment
is nonzero, every summand misses this cycle, even with arbitrary lane weights. -/
private theorem share_separated (rs : List Ports.Epoch1.CommittedRecord) (w : RecordWeights)
    (k j : ℕ) (inc : F128) (support : ∀ r ∈ rs, r.cycle = j → inc = 0) :
    readShare rs w k j * inc = 0 := by
  by_cases zero : inc = 0
  · rw [zero, mul_zero]
  have miss : readShare rs w k j = 0 := by
    unfold readShare
    refine Finset.sum_eq_zero fun i _ => ?_
    exact ite_eq_right (fun hit => zero (support rs[i] (List.get_mem rs i) hit))
  rw [miss, zero_mul]

set_option maxHeartbeats 600000 in
/-- The occupied hooks read only cycles certified by the key identities.
An accessor for a reserved but idle family has an empty record sum. No
hypothesis about its padded values or the later read transcript is needed.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::accessors` -/
theorem portReadsDisjoint_of_keys (plan : Native o p)
    (y : CycleResult plan.host plan.source.links p) (d : o.bundle.Data)
    {prog : Program}
    (listed : ListsProgram plan.program.configuration prog a.lowestAddress.toBitVec plan.program.pub)
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths,
      OneHot (plan.trace d j) c.1 c.2)
    (lanes : ∀ j, Lane.Holds (laneWitness (plan.rows d) (plan.trace d) a.widths
      plan.program.pub plan.program.configuration a.lowestAddress.toBitVec j))
    (keys : ℕ → KeyCycle)
    (route : ∀ j : Fin (2 ^ a.logT), keys j.val =
      (linkCycleOf plan.program.configuration
        (laneRow plan.program.configuration (plan.trace d) a.widths plan.program.pub j)
        (laneBase (plan.rows d) (plan.trace d) a.widths plan.program.pub j)
        (laneParts (plan.trace d) a.widths j)).key)
    (origin : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      let t := (plan.tables d f).table
      0 < t.census.live → ∀ α b u, TableKeyLinkAt a.logT t keys α b u) :
    PortReadsDisjoint (readConfig plan.program)
      (readHooks (geometry := portGeometry p.frame) plan.program
        ((Crossings.fromRouter y.after).sources plan.source.records)) (plan.trace d) d := by
  let g := portGeometry p.frame
  let s := (Crossings.fromRouter y.after).sources plan.source.records
  intro draws accessor k bit j
  rw [readTable_toPortPlan (readPlan g), mul_assoc]
  let f := readerFamily g accessor
  let t := (plan.tables d f).table
  have mem : f ∈ occupiedFamilies g := reader_mem g accessor
  have lines : plan.program.configuration.ZicclsmLines := by
    refine ⟨?_, Router.Slots.Routing.no_expansion _ plan.scope⟩
    rw [plan.configuration]
    exact reservation_enabled p.frame f mem
  change Memory.Read.Epoch1.memoryFold (readPlan g) draws.2 *
    (readShare (plan.source.records f d) (s.reads f d).memoryWeight k.val j.val *
    (Protocol.Tables.store a.widths (readFieldTable (plan.trace d)) plan.program.pub j *
      Protocol.Tables.incTable (readFieldTable (plan.trace d)) bit j)) = 0
  refine mul_eq_zero_of_right _ (share_separated (plan.source.records f d)
    (s.reads f d).memoryWeight k.val j.val _ ?_)
  intro r hr time
  change r ∈ t.live.map (fun e => Ports.Epoch1.ofCrossing e.1 e.2) at hr
  obtain ⟨row, member, rfl⟩ := List.mem_map.mp hr
  obtain ⟨i, hi, found⟩ := List.mem_filterMap.mp member
  obtain ⟨⟨flag, _⟩, tile, rfl⟩ := Option.map_eq_some_iff.mp found
  have live : i < t.census.live := List.mem_range.mp hi
  have link := (tableKey_agrees a.logT t (plan.valid d f) keys
    (origin f mem (lt_of_le_of_lt (Nat.zero_le i) live)) i live).2
    (f.pair flag) (by simp [Straddle.Table.pairAt, tile])
  change (t.row i).cycle = j.val at time
  rw [time, route j] at link
  have exp : a.logKRam ≤ 61 := by
    have := a.dims.ram.2
    show Protocol.Tables.logKRam a.widths ≤ 61
    omega
  have window : 2 ^ a.logKRam ≤ 2 ^ 61 := Nat.pow_le_pow_right (by decide) exp
  have base : (t.row i).baseWord < 2 ^ a.logKRam := by
    rw [← p.ram]
    exact base_bound p.frame (p.witness d) f i
  have pair : f.pair flag ∈ f.pairs := List.get_mem _ _
  have agree := keyAgreement_of_keyAgrees pair
    ((Protocol.laneParts_ramIndex_lt (plan.trace d) a.widths j).trans_le window)
    (base.trans_le window) link
  exact native_gate plan.program (plan.trace d) (plan.rows d) listed lines j
    (hot j) (lanes j) agree (f.pair_straddles flag) bit

/-- Express the nonempty read tree using the projections consumed by the value
and port batches. The split is on the plan, independent of its live counts. -/
private theorem occupied_read (c : ReadConfig) (O : OracleBundle) (bits : O.Data → ReadBits c)
    (rp : ReadPlan) (h : PortHooks c O rp.toPortPlan)
    (r : ReadInput c) (target : Option F128) (d : O.Data)
    {P : List F128 → Prop} (carry : CarriesThroughRounds P) (present : rp ≠ [])
    (separated : PortReadsDisjoint c h (bits d) d) :
    let q := rp.toPortPlan
    Checked (readProtocol c O bits rp h (r, target)) d
      (((EpochReadChecked.configuredClaims c r target q, d) ∈
        configuredInputLanguage c O bits q h) ∧ P [])
      (fun u e =>
        let n := Memory.Read.ConfiguredOutput.native q u
        let report := Composition.MemoryClaims.portReport (config := c) q u
        e = d ∧ n.values = portTrueValues c h (bits d) d r.p n.γp n.aRam n.r₄ ∧
          report.endpoints = portEndpoints c h d r.p report.draws n.aRam n.r₄ ∧
          P (List.ofFn (Fin.append n.aRam n.r₄)))
      (configuredRoundError q c.logKRam c.logT) := by
  cases rp with
  | nil => exact (present rfl).elim
  | cons f fs =>
    exact EpochReadChecked.checked_openings c O bits r target d f fs h carry separated

section OriginalSheets

variable {frame : PlacedHeader} {time : frame.logT = a.logT} {ram : frame.logKRam = a.logKRam}
  {widths : frame.widths = a.widths}
  (plan : Native (Original.oracles frame a time) (Original.placement frame a time ram widths))

/-- At the original commitment, discharge the read support condition and keep the
actual checked read with only value and endpoint obligations at its return.
The key and lane identities concern the very sheets supplied to that read.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem checked_original_read (y : CycleResult plan.host plan.source.links
      (Original.placement frame a time ram widths))
    (d : frame.Sheets) {prog : Program}
    (listed : ListsProgram plan.program.configuration prog a.lowestAddress.toBitVec plan.program.pub)
    (occupied : occupiedFamilies (portGeometry frame) ≠ [])
    {P : List F128 → Prop} (carry : CarriesThroughRounds P) :
    let B := (Original.oracles frame a time).trace d
    let tables := frame.decodeTable d
    let rows := (tables .load).live ++ (tables .store).live
    let cfg := plan.program.configuration
    let keys := fun i : ℕ =>
      let j : Fin (2 ^ a.logT) := Fin.ofNat _ i
      (linkCycleOf cfg (laneRow cfg B a.widths plan.program.pub j)
        (laneBase rows B a.widths plan.program.pub j) (laneParts B a.widths j)).key
    let g := portGeometry frame
    let rp := readPlan g
    let q := rp.toPortPlan
    let c := readConfig plan.program
    let s := (Crossings.fromRouter y.after).sources plan.source.records
    let h := readHooks (geometry := g) plan.program s
    let r := (y.reads plan.program).toInput
    let target := slotTarget g y.fields
    Protocol.ChunksOneHot a.widths (readFieldTable B) →
    LaneRowsHold cfg a.widths (readFieldTable B) rows plan.program.pub a.lowestAddress.toBitVec →
    (∀ f ∈ occupiedFamilies g, 0 < (tables f).census.live →
      ∀ α b u, TableKeyLinkAt a.logT (tables f) keys α b u) →
    PortReadsDisjoint c h (plan.source.trace d) d ∧
    Checked (readProtocol c (Original.bundle frame) plan.source.trace rp h (r, target)) d
      (((EpochReadChecked.configuredClaims c r target q, d) ∈
        configuredInputLanguage c (Original.bundle frame) plan.source.trace q h) ∧ P [])
      (fun u e =>
        let n := Memory.Read.ConfiguredOutput.native q u
        let report := Composition.MemoryClaims.portReport (config := c) q u
        e = d ∧ n.values = portTrueValues c h (plan.source.trace d) d r.p n.γp n.aRam n.r₄ ∧
          report.endpoints = portEndpoints c h d r.p report.draws n.aRam n.r₄ ∧
          P (List.ofFn (Fin.append n.aRam n.r₄)))
      (configuredRoundError q c.logKRam c.logT) := by
  intro B tables rows cfg keys g rp q c s h r target chunks laneRows origin
  have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
  have embed : ∀ j b, readFieldTable B j b = ofBool (B j b) := fun _ _ => rfl
  have hot := Constraints.Run.hot_of_embed B a.widths embed chunks
  obtain ⟨C, same, lanes⟩ := laneRows
  cases Constraints.Run.embedded_unique embed same
  have trace : plan.trace d = B := Original.trace_eq frame a time ram widths plan.source d
  have layout : plan.rows d = rows := Original.native_rows plan d
  have separated : PortReadsDisjoint c h (plan.source.trace d) d := by
    refine portReadsDisjoint_of_keys plan y d listed ?_ ?_ keys ?_ ?_
    · rw [trace]
      exact fun j x hx => hot j x (by simp [Protocol.Layout.constraintChunks, hx])
    · rw [trace, layout]
      exact lanes
    · intro j
      rw [trace, layout]
      have index : Fin.ofNat (2 ^ a.logT) j.val = j := Fin.ext (Nat.mod_eq_of_lt j.isLt)
      simp only [keys, index, cfg]
    · intro f mem
      have table : (plan.tables d f).table = tables f :=
        congrArg (fun sheets => frame.decodeTable sheets f)
          (Original.witness_eq frame a time ram widths d)
      rw [table]
      exact origin f mem
  have present : rp ≠ [] := by
    change readPlan g ≠ []
    intro empty
    unfold readPlan at empty
    exact occupied (List.map_eq_nil_iff.mp empty)
  exact ⟨separated, occupied_read c (Original.bundle frame) plan.source.trace rp h r target d
    carry present separated⟩

end OriginalSheets

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
