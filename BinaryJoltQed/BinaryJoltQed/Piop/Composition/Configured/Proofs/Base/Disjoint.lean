import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Parity
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer

/-!
# Disjoint native and crossing writes on committed sheets

Each decoded record fixes the access width and offset at its cycle. A load clears
the store gate. At a crossing store the lane equation forces the native increment
to zero, leaving both word updates to the record slots.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol Verifier.Transcript Rv64i MachineProof
open Bytecode (Configuration BytecodeRow BaseWords SourceParts stores straddles)
open private lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private loadsAdmitted from BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {w : Witness shape}

/-- The crossing store form preserves the native RAM word. Agreement supplies the
crossing test even when several slots point to this cycle.
`crates/binary-jolt-arith/src/decode.rs::store_form_for` -/
private theorem crossing_store_idle {cfg : Configuration} {low pc : Word} {i : Instr}
    {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {K : ℕ} {state : State K} {r : StraddleRecord}
    (lines : cfg.ZicclsmLines) (lower : Rv64i.Configured.lower cfg low pc i = some row)
    (pos : parts.pos.toNat < 64)
    (lane : Lane.CycleRelation (Rv64i.Configured.laneWords cfg low row base parts))
    (agree : r.Agrees cfg state row base parts) (store : stores row = true) :
    parts.inc = 0 := by
  have width := BytecodeRow.width_of_access_kind agree.kind
  cases access : i.isAccess with
  | false =>
    rw [Rv64i.Configured.access_width_eq_none_of_lower_of_no_access lower access] at width
    contradiction
  | true =>
    have baseInstr : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ baseInstr).1] at lower
    cases lower
    cases i with
    | load => simp at store
    | store op src a imm =>
      rw [store_access_width] at width
      have cross := r.straddling
      rw [← Option.some.inj width, agree.offset, straddles, decide_eq_true_eq] at cross
      have decoded := (Rv64i.Configured.laneWords_relation _ _ _ _ _ pos).mp lane
      have update := ((Rv64i.Configured.store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp
        decoded).2.2.1
      rw [ite_eq_right (Nat.not_le.mpr cross.2)] at update
      simpa using congrArg (fun x => base.ramReadValue ^^^ x) update
    | _ => contradiction

open Constraints.Run in
/-- Every decoded crossing has zero gated native increment on sheet zero.
The proof uses only the routed lanes, one-hot chunks and record agreement.
`crates/binary-jolt-arith/src/decode.rs::store_form_for` -/
theorem CrossingFacts.store_increment (facts : CrossingFacts inst w)
    (j : Fin (2 ^ shape.logT)) (r : StraddleRecord) (member : r ∈ inst.decodeStraddle w)
    (time : r.cycle = j.val) (bit : Fin 64) :
    Tables.store inst.admitted.widths (traceBits w) (publicRows inst) j *
      Tables.incTable (traceBits w) bit j = 0 := by
  have enabled : shape.configuration.zicclsm = true := by
    have mem : r ∈ (inst.decodeStraddle w).filter (fun x => x.family = r.family) :=
      List.mem_filter.mpr ⟨member, decide_eq_true rfl⟩
    have pos := (List.length_pos_of_mem mem).trans_le (straddleBound inst w r.family)
    let f := Spec.headerFamily r.family
    apply straddle_enabled inst f.port
    rw [Reduce.Ports.PortGeometry.ofAdmitted, (Spec.acceptedFields inst).1]
    change (inst.header.familySlots f.port.headerFamily != 0) = true
    rw [show f.port.headerFamily = f by cases f <;> rfl]
    exact bne_iff_ne.mpr (Nat.ne_of_gt pos)
  have lines : shape.configuration.ZicclsmLines := ⟨enabled, noExpansion (scope_of_instance inst)⟩
  let B := w ⟨0, Nat.two_pow_pos _⟩
  let u := inst.admitted.widths
  have hot : Machine.Run.Hot u B := hot_of_embed B u (fun _ _ => rfl) facts.2.1
  have selected := AccessProof.selectedByLanes facts.1 facts.2.1
  have records := AccessProof.checksOfCrossing facts enabled
  have routing := realizes inst F128 _ B (inst.decodeStraddle w) hot
    (fun t => by obtain ⟨k, _, bc, addr, _, stored⟩ := selected t; exact ⟨k, bc, addr, stored⟩)
    (loadsAdmitted inst w lines records)
  obtain ⟨_, embed, holds⟩ := (residualsIff routing records).mp facts.1
  cases boolBits_eq_of_embed (b₁ := B) embed
  obtain ⟨t, atCycle, agree⟩ := facts.2.2 r member
  have eq : t = j := Fin.ext (atCycle.symm.trans time)
  subst t
  obtain ⟨k, i, row, addr, lower, stored⟩ := selected j
  obtain ⟨_, read⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) u B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have fetch (f : Fin (2 ^ Tables.logKBytecode u) → ZMod 2) :
      Tables.fetch u (boolTable B) f j = f k := (read f).trans (congrArg f (Fin.ext addr))
  unfold traceBits
  rw [Tables.embed_eq_mapTable, Tables.store_map, Tables.store, fetch, stored.store, store_digit]
  cases gate : stores row with
  | false => simp [Tables.ofBool]
  | true =>
    have lane := (Lane.holds_witness_iff _).mp (holds j)
    rw [laneRow_of_storesRow _ _ _ _ _ _ _ _ _ lower stored fetch] at lane agree
    have idle := crossing_store_idle lines lower (laneParts_pos_lt B u j) lane agree gate
    have inc : Tables.incTable (boolTable B) bit j =
        Tables.ofBool ((laneParts B u j).inc.getLsbD bit.val) := by
      rw [laneParts, getLsbD_boolWord]
      exact Tables.column_ofBool B j _
    rw [Tables.incTable_map, inc, idle]
    simp [Tables.ofBool]

namespace StraddlePlacement

open Reduce.Ports Memory
open private lift_decode slot_in_list writes_eq from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement
open private placed_list from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer

variable {a : Verifier.Admitted} {B : OracleBundle} {g : PortGeometry}
  {v : Reduce.Cycles.TableView a B}
  (inst : Spec.Instance shape) (w : Witness shape) (n : Bytecode.NativeConfiguration a)
  (p : PortPlacement g v) (records : B.Data → List StraddleRecord) (d : B.Data)
  (rows : NativeRows inst n) (recordsEq : records d = inst.decodeStraddle w)
  (dimensions : g = PortGeometry.ofAdmitted inst.admitted)
  (size : v.logCommittedSheets = shape.placement.logSheets)
  (rectangles : p.configured.placement.rects = shape.placement.rects)
  (reads : ∀ j z, v.cells d j z = if cell (shape := shape) w j.val z.val then 1 else 0)
  (decode : Decodes p d)

include rows recordsEq dimensions size rectangles reads decode

/-- Every live slot occurs in the decoded list. The port sum counts every occurrence,
including repeated stores in distinct slots.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
theorem port_records_of_rows :
    PortRecords (p.tables d) (records d) ∧
    ∀ k bit j, Read.portWrites (readConfig n) (readHooks n p) d k bit j =
      Constraints.Run.recordIncrement a.widths (records d) k bit j := by
  obtain ⟨slots, hd⟩ := lift_decode (p.tables d) decode
  have order := placed_list inst w n p records d rows recordsEq dimensions size rectangles reads slots hd
  refine ⟨?_, writes_eq n p records d slots hd order⟩
  rw [order]
  intro f hf
  exact ⟨slots f, hd f (List.mem_filter.mp hf).2, fun _ _ hit => slot_in_list slots hf hit⟩

/-- Every port read has zero weight against the native RAM update, including
when the plan contains a writer. The trace can come from either oracle bundle.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::accessors` -/
theorem disjoint_of_crossing (trace : BitTable a) (same : HEq trace (w ⟨0, Nat.two_pow_pos _⟩))
    (facts : CrossingFacts inst w) :
    Read.PortReadsDisjoint (readConfig n) (readHooks n p) trace d := by
  have ports := (port_records_of_rows inst w n p records d rows recordsEq dimensions size
    rectangles reads decode).1
  rw [recordsEq] at ports
  apply honest_disjoint n p trace (inst.decodeStraddle w) d ports
  have reindex (t : ℕ) (u : Layout.ChunkWidths)
      (pub : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = shape.logT)
      (hu : u = inst.admitted.widths) (hp : HEq pub (publicRows inst))
      (hb : HEq b (w ⟨0, Nat.two_pow_pos _⟩)) :
      let bits := fun j c => (Tables.ofBool (b j c) : F128)
      ∀ j : Fin (2 ^ t), ∀ r ∈ inst.decodeStraddle w, r.cycle = j.val → ∀ bit,
        Tables.store u bits pub j * Tables.incTable bits bit j = 0 := by
    subst t u
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hb
    exact facts.store_increment
  exact reindex _ _ _ _ rows.1 rows.2.1 (rows.2.2.2.1.trans (cast_heq _ _).symm) same

end StraddlePlacement

section Examples

private def writer : StraddleRecord := ⟨0, .SH, 7, by decide, 0, 0, 0, 257⟩
private def writeRow := rowOf 0 0 (.store .sh 2 1 7)
private def writeBase : BaseWords := ⟨0, 0, 257, 257, 0, 4, 0, 0⟩
private def atSeven (inc : Word) : SourceParts := ⟨inc, 0, 7, false, false, false⟩
private def before : State 2 := ⟨0, fun r => if r = 2 then 257 else 0, fun _ => 0⟩

private theorem writer_agrees (inc : Word) :
    writer.Agrees .rv64imZicclsm before writeRow writeBase (atSeven inc) :=
  ⟨rfl, rfl, rfl, by decide, rfl, rfl, fun _ => rfl, fun h => (Bool.false_ne_true h.symm).elim⟩

-- keep: (c) A halfword store at byte seven changes both words through the ports alone.
example (inc : Word) (lane : Lane.CycleRelation
    (Rv64i.Configured.laneWords .rv64imZicclsm 0 writeRow writeBase (atSeven inc))) :
    inc = 0 ∧ writer.increment 0 = 1 <<< 56 ∧ writer.increment 1 = 1 := by
  exact ⟨crossing_store_idle (cfg := .rv64imZicclsm) (low := 0) (pc := 0)
    (i := .store .sh 2 1 7) (parts := atSeven inc) ⟨rfl, rfl⟩ rfl
    (by change 7 < 64; decide) lane (writer_agrees inc) rfl, by decide +kernel, by decide +kernel⟩

-- keep: (c) A crossing load can change the destination without writing RAM.
example :
    let load : StraddleRecord := ⟨0, .LHU, 7, by decide, 0, 0, 1, 0⟩
    let row := rowOf 0 0 (.load .lhu 2 1 7)
    let state : State 2 := ⟨0, fun _ => 0, fun k => if k = 0 then 0 else 1⟩
    let base : BaseWords := ⟨0, 0, 256, 0, 0, 4, 0, 0⟩
    StraddleObligations .rv64imZicclsm state row base (atSeven 256) [load] 0 ∧
      stores row = false ∧ load.increment 0 = 0 ∧ load.increment 1 = 0 := by
  intro load row state base
  refine ⟨⟨rfl, ?_⟩, rfl, rfl, rfl⟩
  intro r hr
  obtain rfl := List.mem_singleton.mp (show r ∈ [load] from hr)
  exact ⟨rfl, rfl, rfl, by decide, rfl, rfl, fun h => False.elim (Bool.false_ne_true h),
    fun _ => by decide +kernel⟩

-- keep: (c) Three agreeing stores satisfy parity and apply the two increments once.
example :
    let rs := [writer, writer, writer]
    StraddleObligations .rv64imZicclsm before writeRow writeBase (atSeven 0) rs 0 ∧
      Constraints.Run.recordDelta rs 0 (0 : Fin 2) = 1 <<< 56 ∧
      Constraints.Run.recordDelta rs 0 (1 : Fin 2) = 1 := by
  intro rs
  refine ⟨⟨by decide +kernel, ?_⟩, by decide +kernel, by decide +kernel⟩
  intro r hr
  have eq : r = writer := by simpa [rs] using (show r ∈ rs from hr)
  exact eq.symm ▸ writer_agrees 0

end Examples

end BinaryJoltQed.Piop.Composition.Configured
