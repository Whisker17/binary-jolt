import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Placement
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PackedReads
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SheetExtraction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SheetWitness

/-!
# The first honest epoch-1 commitment

The instance fixes the native reader before the sheets arrive. The first message
and any extension of its bundle use the same cells. Public tiles select records
in class order, while the pre-state RAM scan uses both live families. Routing
the response only needs the live pointers, even for an idle reservation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open Constraints.Run (HonestPremises MRecord NativeAgree RecordsRepresentable)
open Constraints.Run.Epoch1 (HonestEncoding selectedRowsOfFrame)
open Rv64i (Program Window State StraddleRecord)
open Straddle (Family familyRecords project cycleValueWord)
open CrossingRegistration

variable {s : Shape} {i : Instance s} {policy : CapacityPolicy} {sheets : s.Sheets}

namespace Commitment

open Protocol.Layout (ChunkWidths usedColumns)
open Protocol.Tables (PublicRows logKRam logKBytecode)
open private CrossingRegistration.family_partition CrossingRegistration.record_words from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PackedReads
open private CrossingRegistration.routed_message from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections

/-- The output bundle of the first oracle node in `SheetExtraction.withSheets`. -/
abbrev Bundle (s : Shape) :=
  OracleBundle.sum .empty (OracleBundle.of s.Sheets (SheetExtraction.sheetInterface s))

/-- Forget the empty input, retaining the entire new oracle. -/
abbrev original (s : Shape) :=
  OracleMap.snd .empty (OracleBundle.of s.Sheets (SheetExtraction.sheetInterface s))

variable {B : OracleBundle}

/-- Pull the original cell table back along the bundle projection. -/
def view (i : Instance s) (a : Admitted) (read : B.Data → s.Sheets) :
    Reduce.Cycles.TableView a B where
  logTraceSheets := 0
  logCommittedSheets := s.placement.logSheets
  trace_le := Nat.zero_le _
  cells data := (Original.table i.frame a).cells (read data)

/-- The header and layout stay fixed when auxiliary oracles are appended. -/
def placed (i : Instance s) (a : Admitted) (ht : i.frame.logT = a.logT)
    (hr : i.frame.logKRam = a.logKRam) (hw : i.frame.widths = a.widths)
    (read : B.Data → s.Sheets) : Placement (view (B := B) i a read) :=
  ⟨i.frame, ht, hr, hw, rfl⟩

/-- Physical reads at one datum, including the high sheet coordinates of the opening.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
def Physical (i : Instance s) (a : Admitted) (n : Memory.Bytecode.NativeConfiguration a)
    (ht : i.frame.logT = a.logT) (hr : i.frame.logKRam = a.logKRam)
    (hw : i.frame.widths = a.widths) (read : B.Data → s.Sheets) (data : B.Data) : Prop :=
  let p := placed (B := B) i a ht hr hw read
  let o := Original.oracles i.frame a ht
  let v := view (B := B) i a read
  let bits := read data
  p.witness data = bits ∧
  (∀ j k, v.cells data j k = 0 ∨ v.cells data j k = 1) ∧
  (∀ (cycle : Fin a.logT → F128) (π : Fin s.placement.logSheets → F128) (col : Fin 8 → F128),
    Protocol.EvalContext.mleAt col (Openings.SheetFold.rowValues v data
      (Fin.append cycle (π ∘ Fin.rev))) =
      (SheetExtraction.sheetInterface s).answer bits (col, cycle ∘ Fin.cast ht, π ∘ Fin.rev)) ∧
  Placed.trace p data = o.trace bits ∧
  (∀ j, o.trace bits j = bits ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht.symm) j)) ∧
  Placed.rows p data =
    (i.frame.decodeTable bits .load).live ++ (i.frame.decodeTable bits .store).live ∧
  (∀ f, Placed.table p data f = i.frame.decodeTable bits f ∧
    Straddle.ValueReads (i.frame.decodeTable bits f) 0 (Placed.cycle p n data)
      (Placed.oldPair p n data f) (Placed.witness p n data f)) ∧
  (∀ g, (i.frame.decodeRow bits .load g).delta = none) ∧
  ∀ (g : ℕ) (bit : Fin 128),
    let b := i.frame.readRecord bits (.crossing (.delta g bit.val))
    ((i.frame.decodeRow bits .store g).delta.getD 0).getLsbD bit.val = b ∧
    (Placed.witness p n data .store).committed 0 g bit.val = if b then 1 else 0

/-- A single admitted reader for all possible first messages at this instance. -/
structure Reader (i : Instance s) where
  admitted : Admitted
  program : Memory.Bytecode.NativeConfiguration admitted
  time : i.frame.logT = admitted.logT
  ram : i.frame.logKRam = admitted.logKRam
  widths : i.frame.widths = admitted.widths
  config : program.configuration = s.configuration
  arrays : program.rows = i.statement.program.rows
  pub : HEq program.pub i.base.pub
  finalPc : admitted.finalPc = i.finalPc
  low : admitted.lowestAddress = i.base.lowestAddress
  protection : admitted.protectedWords = i.base.protectedWords
  panic : admitted.statement.panic = i.statement.panic
  io : admitted.io = i.base.io
  height : admitted.logT + s.placement.logSheets = i.dimensions.logCommittedRows
  agrees : (Original.access i.frame admitted).Agrees
  physical : ∀ bits : s.Sheets, Physical (B := Original.bundle i.frame)
    i admitted program time ram widths id bits

/-- Only the public instance enters this choice. No witness data is selected. -/
def reader (i : Instance s) : Reader i := Classical.choice (by
  obtain ⟨a, n, ht, hr, hw, _, _, cfg, arrays, pub, pc, low, keep, panic, io, _, _,
    height, agrees, all⟩ := Original.sheet_witness i
  exact ⟨⟨a, n, ht, hr, hw, cfg, arrays, pub, pc, low, keep, panic, io, height, agrees, all⟩⟩)

variable (r : Reader i) (read : B.Data → s.Sheets) (data : B.Data)

/-- The reader on the current bundle, projecting away only auxiliary data. -/
abbrev Reader.placement (r : Reader i) (read : B.Data → s.Sheets) :=
  placed (B := B) i r.admitted r.time r.ram r.widths read

/-- Pull back the uniform sheet witness along the projection at this datum. -/
theorem Reader.reads : Physical (B := B) i r.admitted r.program r.time r.ram r.widths read data :=
  r.physical (read data)

/-- Reindex the same native table at the reader's cycle dimension. The lists
are independent of the dimensions and pass through unchanged. -/
private theorem reindex {a : Admitted} (n : Memory.Bytecode.NativeConfiguration a)
    {t : ℕ} {w : ChunkWidths} {cfg : BinaryJoltQed.Bytecode.Configuration}
    {pub : PublicRows (logKRam w) (logKBytecode w)}
    (ht : t = a.logT) (hw : w = a.widths) (hc : n.configuration = cfg) (hp : HEq n.pub pub)
    {src : Program} {win : Window (2 ^ logKRam w)} {panic : Bool}
    {σ : State (2 ^ logKRam w)} {tab : Fin (2 ^ t) → Fin 256 → Bool}
    {rs : List StraddleRecord} {ms : List MRecord}
    (prem : HonestPremises (logT := t) cfg w pub src win panic σ)
    (enc : Constraints.Run.HonestEncoding cfg Integer.encodeIntegerFields w pub src win
      (Run.initialState pub) (2 ^ t) tab rs ms) :
    ∃ (win' : Window (2 ^ a.logKRam)) (σ' : State (2 ^ a.logKRam)),
      HonestPremises (logT := a.logT) n.configuration a.widths n.pub src win' panic σ' ∧
      Constraints.Run.HonestEncoding n.configuration Integer.encodeIntegerFields a.widths
        n.pub src win' (Run.initialState n.pub) (2 ^ a.logT)
        (fun j => tab (Fin.cast (congrArg (2 ^ ·) ht.symm) j)) rs ms := by
  subst t w cfg
  obtain rfl := eq_of_heq hp
  exact ⟨win, σ, prem, enc⟩

variable {tab : Fin (2 ^ s.logT) → Fin 256 → Bool} {rs : List StraddleRecord} {ms : List MRecord}

/-- Require Zicclsm only inside the proof for an existing crossing record. -/
private theorem lines_of_member {σ : State (2 ^ logKRam i.frame.widths)}
    (prem : HonestPremises (logT := s.logT) s.configuration i.frame.widths
      (rows i) i.source (window i) i.statement.panic σ)
    (enc : HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
      (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) tab rs ms)
    (x : StraddleRecord) (mem : x ∈ rs) : s.configuration.ZicclsmLines := by
  refine ⟨prem.windowFlag.symm.trans ?_, MachineProof.noExpansion i.scope⟩
  cases flag : (window i).zicclsm with
  | true => rfl
  | false =>
    let j : Fin (2 ^ s.logT) := ⟨x.cycle, enc.straddleInTrace x mem⟩
    obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt.le
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, ports⟩ := enc.cycles j state before
    have here : x ∈ StraddleRecord.recordsAt rs j.val :=
      List.mem_filter.mpr ⟨mem, beq_iff_eq.mpr rfl⟩
    rw [MachineProof.noCrossingFamily flag] at ports
    have empty : StraddleRecord.recordsAt rs j.val = [] := ports
    rw [empty] at here
    exact (List.not_mem_nil here).elim

section Crossing

variable {a : Admitted} {v : Reduce.Cycles.TableView a B}

/-- Each tile reads its class-local entry and the pre-state words of that very record.
Both the allocated tail and the virtual suffix are blank.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::build_straddle_entry`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
structure LiveReads (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a)
    (data : B.Data) (rs : List StraddleRecord) : Prop where
  permutation : ∀ f, (Placed.table p data f).live.Perm
    ((familyRecords f rs).map fun x => (x.pair, project f x))
  rows : ∀ f g, (Placed.table p data f).row g = p.frame.honestRow f rs g
  inactive : ∀ f g, (p.frame.census f).live ≤ g →
    (Placed.table p data f).row g = Straddle.Projected.blank f
  rank : ∀ f g h j, (p.frame.census f).unrank g = some (h, j) →
    ∃ x ∈ rs, (Straddle.classRecords f h (familyRecords f rs))[j]? = some x ∧
      x.pair = f.pair h ∧ (Placed.table p data f).row g = project f x ∧
      x.cycle < 2 ^ a.logT ∧ x.baseWord + 1 < 2 ^ a.logKRam ∧
      Placed.oldPair p n data f g = x.oldPair ∧
      (x.kind.isStore = false → cycleValueWord .load (Placed.cycle p n data x.cycle) =
        x.loadResult) ∧
      (x.kind.isStore = true → cycleValueWord .store (Placed.cycle p n data x.cycle) = x.source)

variable {p : Placement v} {n : Memory.Bytecode.NativeConfiguration a} {d : B.Data}

/-- The combined history preserves multiplicity over the entire crossing list.
The scan receives loads first and stores second. -/
theorem LiveReads.history (h : LiveReads p n d rs) :
    (Placed.rows p d).Perm (rs.map fun x =>
      (x.pair, project (if x.kind.isStore then .store else .load) x)) := by
  let place := fun x : StraddleRecord =>
    (x.pair, project (if x.kind.isStore then .store else .load) x)
  have perm (f : Family) : (Placed.table p d f).live.Perm ((familyRecords f rs).map place) := by
    refine (h.permutation f).trans (List.Perm.of_eq (List.map_congr_left ?_))
    intro x hx
    have mem : x.pair ∈ f.pairs := of_decide_eq_true (List.mem_filter.mp hx).2
    have kind : (if x.kind.isStore then Family.store else Family.load) = f := by
      cases f with
      | load =>
        have loads : ∀ q ∈ Family.load.pairs, q.kind.isStore = false := by decide
        exact ite_eq_right (Bool.eq_false_iff.mp (loads _ mem))
      | store =>
        have stores : ∀ q ∈ Family.store.pairs, q.kind.isStore = true := by decide
        exact ite_eq_left (stores _ mem)
    simp only [place, kind]
  refine ((perm .load).append (perm .store)).trans ?_
  rw [← List.map_append]
  exact (CrossingRegistration.family_partition rs).map place

/-- The empty family has neither live reads nor class records, even if reserved. -/
theorem LiveReads.idle (h : LiveReads p n d rs) (f : Family)
    (zero : (p.frame.census f).live = 0) :
    (Placed.table p d f).live = [] ∧ familyRecords f rs = [] ∧
    ∀ g, (Placed.table p d f).row g = Straddle.Projected.blank f := by
  have count : (Placed.table p d f).census.live = 0 := zero
  have empty : (Placed.table p d f).live = [] := by simp [Straddle.Table.live, count]
  refine ⟨empty, List.eq_nil_of_length_eq_zero ?_,
    fun g => h.inactive f g (by rw [zero]; exact Nat.zero_le g)⟩
  simpa [empty] using (h.permutation f).length_eq.symm

/-- With no crossing records the history scan has no crossing updates. -/
theorem LiveReads.no_records (h : LiveReads p n d []) : Placed.rows p d = [] := by
  apply List.eq_nil_of_length_eq_zero
  simpa using h.history.length_eq

/-- With neither family reserved, both tables and the input list are empty. -/
theorem LiveReads.unreserved (h : LiveReads p n d rs) (absent : ∀ f, p.frame.ranks f = 0) :
    rs = [] ∧ Placed.rows p d = [] := by
  have empty (f : Family) : (Placed.table p d f).live = [] :=
    (h.idle f (Nat.eq_zero_of_le_zero ((p.frame.census_live_le_ranks f).trans_eq (absent f)))).1
  have scan : Placed.rows p d = [] := by
    rw [Placed.rows, empty .load, empty .store, List.nil_append]
  refine ⟨List.eq_nil_of_length_eq_zero ?_, scan⟩
  simpa [scan] using h.history.length_eq.symm

/-- Exact reads of the full witness include inactive pointers. -/
theorem LiveReads.fixed (h : LiveReads p n d rs) (route : Family → ℕ → ℕ) (f : Family) :
    Straddle.ValueReads (Placed.table p d f) 0 (Placed.cycle p n d) (Placed.oldPair p n d f)
      (placedSources p (Placed.fixed p n route) d f) ↔
    ∀ g, route f g = (p.frame.honestRow f rs g).cycle := by
  rw [Placed.fixed_reads_iff]
  simp only [h.rows]

/-- The four inputs to `CrossingRegistration.honest_responses`. Increments are
zero everywhere above the live prefix, including virtual ranks. -/
theorem LiveReads.equations (h : LiveReads p n d rs) :
    (∀ f, ∀ g < (p.frame.census f).live,
      ((Placed.table p d f).row g).cycle < 2 ^ a.logT) ∧
    (∀ g k j, (p.frame.census .load).unrank g = some (k, j) →
      cycleValueWord .load (Placed.cycle p n d ((Placed.table p d .load).row g).cycle) =
        Straddle.resultWord (Family.load.pair k) (Placed.oldPair p n d .load g)) ∧
    (∀ g k j, (p.frame.census .store).unrank g = some (k, j) → ∀ lane < 2, ∀ z < 64,
      (Placed.table p d .store).deltaColumn F128 g (64 * lane + z) =
        Straddle.boolF ((Straddle.deltaWord (Family.store.pair k) (Placed.oldPair p n d .store g)
          (cycleValueWord .store (Placed.cycle p n d ((Placed.table p d .store).row g).cycle))
          lane).getLsbD z)) ∧
    (∀ g, (p.frame.census .store).live ≤ g → ∀ i,
      (Placed.table p d .store).deltaColumn F128 g i = 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro f g hg
    obtain ⟨⟨k, j⟩, tile⟩ := Option.isSome_iff_exists.mp
      (((p.frame.census f).unrank_isSome_iff g).mpr hg)
    obtain ⟨x, _, _, _, row, time, _⟩ := h.rank f g k j tile
    rw [row]
    exact time
  · intro g k j tile
    obtain ⟨x, _, _, pair, row, _, _, old, result, _⟩ := h.rank .load g k j tile
    have loads : ∀ q ∈ Family.load.pairs, q.kind.isStore = false := by decide
    have load : x.kind.isStore = false := loads x.pair (by rw [pair]; exact List.get_mem _ _)
    rw [row, old, ← pair]
    exact (result load).trans (Straddle.resultWord_eq_loadResult x).symm
  · intro g k j tile lane hl z hz
    obtain ⟨x, _, _, pair, row, _, _, old, _, source⟩ := h.rank .store g k j tile
    have stores : ∀ q ∈ Family.store.pairs, q.kind.isStore = true := by decide
    have store : x.kind.isStore = true := stores x.pair (by rw [pair]; exact List.get_mem _ _)
    let l : Fin 2 := ⟨lane, hl⟩
    rw [Straddle.Table.deltaColumn, row, old, ← pair]
    change Straddle.boolF (F := F128) ((Straddle.deltaPair x).getLsbD (64 * l.val + z)) =
      Straddle.boolF ((Straddle.deltaWord x.pair x.oldPair
        (cycleValueWord .store (Placed.cycle p n d x.cycle)) l.val).getLsbD z)
    rw [source store, Straddle.deltaPair_getLsbD x l hz]
    exact congrArg (fun w : Rv64i.Word => Straddle.boolF (F := F128) (w.getLsbD z))
      (Straddle.deltaWord_eq_increment x store l).symm
  · intro g high bit
    rw [Straddle.Table.deltaColumn, h.inactive .store g high]
    change Straddle.boolF ((0#128).getLsbD bit) = (0 : F128)
    rewrite [BitVec.getLsbD_zero]
    rfl

open private CrossingRegistration.load_values CrossingRegistration.store_values from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections

/-- All residual bits vanish for the actual witness at the commitment. -/
theorem LiveReads.values (h : LiveReads p n d rs) (f : Family) :
    Straddle.ValueHolds (Placed.table p d f) 0 (Placed.witness p n d f) := by
  obtain ⟨_, loads, stores, padding⟩ := h.equations
  cases f with
  | load => exact CrossingRegistration.load_values (Placed.reads p n d .load) loads
  | store =>
    exact CrossingRegistration.store_values
      ⟨p.frame.census_live_le_ranks .store, p.frame.ranks_le_pow .store⟩
      (Placed.reads p n d .store) stores (fun g high _ bit _ => padding g high bit)

/-- The decoded response is checked at every point. A fixed route gives exactly
the same message if it agrees with the arranged cycles on live ranks alone.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem LiveReads.response (h : LiveReads p n d rs) (f : Family) (point : Point p.frame f) :
    let msg := honest p (Placed.sources p n d) f point d
    decode f msg = some (Straddle.trueFields a.logT (shape p.frame f) (Placed.witness p n d f)
      (records point) (theta point)) ∧
    ∀ route : Family → ℕ → ℕ,
      (∀ g < (p.frame.census f).live, route f g = (p.frame.honestRow f rs g).cycle) →
      honest p (Placed.fixed p n route) f point d = msg := by
  intro msg
  constructor
  · apply honest_checked p (Placed.sources p n d) d point (h.equations.1 f)
    change Straddle.valuePoly (shape p.frame f) (Placed.witness p n d f)
      (records point) (theta point) = 0
    unfold Straddle.valuePoly
    refine Finset.sum_eq_zero fun g hg => Finset.sum_eq_zero fun bit hb => ?_
    have zero : (Placed.witness p n d f).residual (shape p.frame f) g bit = 0 :=
      h.values f g (Finset.mem_range.mp hg) bit (Finset.mem_range.mp hb)
    rw [zero, mul_zero]
  · intro route live
    exact CrossingRegistration.routed_message p n d route
      (fun g hg => by rw [h.rows]; exact live g hg) point

end Crossing

/-- Use the projection on the original sheets for both the RAM history and
the class-local lookup. The native trace only needs to agree on used columns. -/
private theorem Reader.liveReads (execution : HonestExecution i)
    (enc : HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
      (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) tab rs ms)
    (fits : i.frame.witnessGeometry.Fits rs ms)
    (rep : RecordsRepresentable (2 ^ s.logT) (2 ^ i.frame.logKRam) rs ms)
    (proj : i.frame.witnessGeometry.Projects (read data) tab rs ms) :
    LiveReads (r.placement (B := B) read) r.program data rs := by
  let p := r.placement (B := B) read
  obtain ⟨_, _, _, trace, _, _, tables, _⟩ := r.reads (B := B) read data
  have traceEq : Placed.trace p data = (Original.oracles i.frame r.admitted r.time).trace
      (read data) := trace
  have counts (f : Family) : Straddle.CountsMatch f (i.frame.census f) (familyRecords f rs) :=
    fits.2 f
  have same : NativeAgree r.admitted.widths (Placed.trace p data)
      (fun j => tab (Fin.cast (congrArg (2 ^ ·) r.time.symm) j)) := by
    intro j c used
    have low : c.val < usedColumns i.frame.widths := by rwa [r.widths]
    rw [traceEq]
    exact proj.native (Fin.cast (congrArg (2 ^ ·) r.time.symm) j) c low
  have row (f : Family) (g : ℕ) :
      (Placed.table p data f).row g = i.frame.decodeRow (read data) f g :=
    congrArg (fun t : Straddle.Table f => t.row g) (tables f).1
  have inactive (f : Family) (g : ℕ) (high : (i.frame.census f).live ≤ g) :
      (Placed.table p data f).row g = Straddle.Projected.blank f :=
    (row f g).trans (proj.inactive f g high)
  have honestRow (f : Family) (g : ℕ) :
      (Placed.table p data f).row g = i.frame.honestRow f rs g := by
    rcases Nat.lt_or_ge g (i.frame.census f).live with live | high
    · exact (row f g).trans (proj.live f g live)
    · exact (inactive f g high).trans (Straddle.honestRow_of_live_le (counts f) high).symm
  have perm (f : Family) : (Placed.table p data f).live.Perm
      ((familyRecords f rs).map fun x => (x.pair, project f x)) :=
    Straddle.live_perm_of_rows (table := Placed.table p data f) (counts f)
      (fun g _ => honestRow f g)
  refine ⟨perm, honestRow, inactive, ?_⟩
  intro f g h j tile
  change (i.frame.census f).unrank g = some (h, j) at tile
  obtain ⟨x, member, found, projected⟩ := Straddle.honestRow_live (counts f) tile
  have mem : x ∈ rs := (List.mem_filter.mp (List.mem_filter.mp member).1).1
  have atRank : (Placed.table p data f).row g = project f x := (honestRow f g).trans projected
  rw [Straddle.arrange, tile, Option.bind_some] at found
  refine ⟨x, mem, found, Straddle.classRecords_pair member, atRank, ?_, ?_, ?_⟩
  · rw [← r.time]
    exact (rep.1 x mem).1
  · rw [← r.ram]
    exact (rep.1 x mem).2
  · obtain ⟨σ, prem⟩ := execution.finalState
    have lines : r.program.configuration.ZicclsmLines := by
      rw [r.config]
      exact lines_of_member (i := i) prem enc x mem
    have pub : HEq (rows i) i.base.pub :=
      (selectedRowsOfFrame i.frame i.base i.source i.sourceProgram rfl i.baseChecks.2.2.1
        i.selectedLayout i.baseChecks.2.1).1
    obtain ⟨_, _, run, native⟩ := reindex r.program r.time r.widths r.config
      (r.pub.trans pub.symm) prem enc.toHonestEncoding
    exact CrossingRegistration.record_words p r.program data lines run native same perm x mem atRank

/-- All reads through a projection to the original oracle. -/
def OnBundle (i : Instance s) (read : B.Data → s.Sheets) (data : B.Data)
    (rs : List StraddleRecord) : Prop :=
  let r := reader i
  Physical (B := B) i r.admitted r.program r.time r.ram r.widths read data ∧
    LiveReads (r.placement (B := B) read) r.program data rs

/-- The first message and all later projections share one encoding. In particular
the payload of an auxiliary oracle cannot select a different list of records. -/
structure Committed (i : Instance s) (d : (Bundle s).Data) : Prop where
  execution : HonestExecution i
  encoding : ∃ tab rs ms,
    HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
      (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) tab rs ms ∧
    d.2 = i.frame.placeRecords tab rs ms ∧
    i.frame.witnessGeometry.Fits rs ms ∧
    RecordsRepresentable (2 ^ s.logT) (2 ^ i.frame.logKRam) rs ms ∧
    i.frame.witnessGeometry.Projects d.2 tab rs ms ∧
    OnBundle (B := Bundle s) i (original s).f d rs ∧
    ∀ (ext : OracleBundle) (get : OracleMap ext (Bundle s)) (x : ext.Data), get.f x = d →
      OnBundle (B := ext) i ((original s).f ∘ get.f) x rs

/-- Sending the witness changes neither the instance nor a single sheet.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem first_message (i : Instance s) (d : OracleBundle.empty.Data) (bits : s.Sheets) :
    (Choreo.attachWitness (In := .empty) (SheetExtraction.sheetInterface s) i).eval d
      ⟨bits, ⟨⟩⟩ = ([], i, d, bits) ∧ (original s).f (d, bits) = bits :=
  ⟨Original.first_sheet_message i d bits, rfl⟩

/-- Appending any auxiliary oracle retains the first message verbatim. -/
theorem extend (d : (Bundle s).Data) (aux : OracleBundle) (payload : aux.Data) :
    (OracleMap.fst (Bundle s) aux).f (d, payload) = d := rfl

/-- Read the single encoding supplied by placement through every extension. -/
theorem committed {d : (Bundle s).Data} (placedExecution : PlacedExecution i d.2) :
    Committed i d := by
  obtain ⟨execution, tab, xs, ms, enc, packed, fits, rep, proj⟩ := placedExecution
  have lift (ext : OracleBundle) (get : ext.Data → s.Sheets) (x : ext.Data)
      (same : get x = d.2) : OnBundle (B := ext) i get x xs := by
    refine ⟨(reader i).reads (B := ext) get x,
      (reader i).liveReads (B := ext) get x execution enc fits rep ?_⟩
    rw [same]
    exact proj
  refine ⟨execution, tab, xs, ms, enc, packed, fits, rep, proj,
    lift (Bundle s) (original s).f d rfl, ?_⟩
  intro ext get x eq
  exact lift ext ((original s).f ∘ get.f) x (congrArg (original s).f eq)

end Commitment

open Commitment (Committed)

/-- Every supplied policy witness gives the postcondition on the actual emitted pair. -/
theorem Policy.Input.commitment (input : Policy.Input policy i sheets)
    (d : OracleBundle.empty.Data) : Committed i (d, sheets) :=
  Commitment.committed (d := (d, sheets)) input.placement

/-- The ladder input sends its original sheets with the same reader. -/
theorem HonestProverInput.commitment (input : HonestProverInput i sheets)
    (d : OracleBundle.empty.Data) : Committed i (d, sheets) :=
  Commitment.committed (d := (d, sheets)) input.placement

/-- Perfect completeness of just the first node, retaining the policy match
and the execution and read facts for the remainder of the script. -/
theorem Policy.commitment_complete (policy : CapacityPolicy) (s : Shape) :
    Choreo.PerfectlyComplete (Choreo.attachWitness (StmtIn := Instance s) (In := .empty)
      (SheetExtraction.sheetInterface s))
      {x | Policy.Input policy x.1.1 x.2}
      {y | Policy.Input policy y.1.1 y.1.2.2 ∧ Committed y.1.1 y.1.2} :=
  Choreo.attachWitness_perfectlyComplete
    (rel := fun x bits => Policy.Input policy x.1 bits)
    (L := {y | Policy.Input policy y.1 y.2.2 ∧ Committed y.1 y.2})
    (fun _ _ _ input => ⟨input, Commitment.committed (Policy.Input.placement input)⟩)

/-- Perfect completeness at the default policy, with its trace exponent check retained. -/
theorem commitment_complete (s : Shape) :
    Choreo.PerfectlyComplete (Choreo.attachWitness (StmtIn := Instance s) (In := .empty)
      (SheetExtraction.sheetInterface s))
      {x | Nonempty (HonestProverInput x.1.1 x.2)}
      {y | Nonempty (HonestProverInput y.1.1 y.1.2.2) ∧ Committed y.1.1 y.1.2} :=
  Choreo.attachWitness_perfectlyComplete
    (rel := fun x bits => Nonempty (HonestProverInput x.1 bits))
    (L := {y | Nonempty (HonestProverInput y.1 y.2.2) ∧ Committed y.1 y.2})
    (fun _ _ _ input =>
      ⟨input, Commitment.committed (Policy.Input.placement (Policy.default_iff.mp input))⟩)

end BinaryJoltQed.Piop.Composition.Epoch1
