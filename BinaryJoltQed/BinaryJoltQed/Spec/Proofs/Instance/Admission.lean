import BinaryJoltQed.Spec.Defs.Instance.Admission
import BinaryJoltQed.Spec.Proofs.Instance.DecodedEpoch1
import BinaryJoltQed.Spec.Proofs.Geometry
import BinaryJoltQed.Spec.Program.Proofs.Check
import BinaryJoltQed.Run.Bridge.Program

/-!
# Public admission and the typed execution header

Every admitted public instance has a checked finite source listing, a unique placed
frame and public proof dimensions. These constructions do not require a decoder.
Conversely, the typed adapter still checks the descriptor, placement, statement,
source and sheet count. Its run relation uses the original header and the same states.

## Main results

* `sourceListing_spec` and `Instance.programChecked` recover the checked source.
* `placement_of_selection` derives packing facts for the catalogue size range.
* `Instance.frame` and `Instance.dimensions` give the two layout views.
* `decoded_admission` identifies the canonical frame and expands the indexed relation.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Verifier Rv64i
open ProgramCheck (Listing checkEpochOne checkEpochOneDigest_iff check_iff epochOnePublic)
open VCVio.Algorithms.Keccak (sha3Digest256)
open private lookup_iff from BinaryJoltQed.Spec.Program.Proofs.Check
open private native from BinaryJoltQed.Spec.Proofs.Geometry

variable {s : Shape} {cfg : Bytecode.Configuration}

private theorem listedPCs (src : Program) (pcs : List Word) :
    (pcs.filterMap fun pc => (src pc).map fun instr => (pc, instr)).map Prod.fst =
      pcs.filter fun pc => (src pc).isSome := by
  induction pcs with
  | nil => rfl
  | cons pc pcs ih =>
    rw [List.filterMap_cons, List.filter_cons]
    cases h : src pc with
    | none => exact ih
    | some _ => exact congrArg (List.cons pc) ih

/-- Every instruction of a valid source lies on the finite grid. Reading the grid back
preserves gaps and recovers the source at every PC, including off-table addresses. -/
theorem sourceListing_spec {base : BaseAdmitted cfg} {src : Program}
    (listed : SourceProgram cfg base src) :
    ((sourceListing base src).map Prod.fst).Nodup ∧
      ProgramCheck.source (sourceListing base src) = src := by
  have range : base.pub.PcRangeFits :=
    ⟨base.statement.program.pcRange.aligned, base.statement.program.pcRange.fits⟩
  have inj : Function.Injective base.pub.pc := by
    intro j k eq
    have same := congrArg (Run.rowIndex base.pub) eq
    rw [Run.rowIndex_pc range, Run.rowIndex_pc range] at same
    exact Option.some.inj same
  have unique : ((sourceListing base src).map Prod.fst).Nodup := by
    rw [sourceListing, listedPCs]
    exact ((List.nodup_finRange _).map inj).filter _
  refine ⟨unique, ?_⟩
  funext pc
  have eq (instr : Instr) :
      ProgramCheck.source (sourceListing base src) pc = some instr ↔ src pc = some instr := by
    rw [lookup_iff unique, sourceListing, List.mem_filterMap]
    constructor
    · rintro ⟨addr, _, hit⟩
      obtain ⟨i, found, same⟩ := Option.map_eq_some_iff.mp hit
      cases same
      exact found
    · intro found
      obtain ⟨k, _, index, _, _⟩ := listed.lowers pc instr found
      exact ⟨pc, List.mem_map.mpr ⟨k, List.mem_finRange _, Run.pc_of_rowIndex range index⟩,
        Option.map_eq_some_iff.mpr ⟨instr, found, rfl⟩⟩
  cases h : src pc with
  | some instr => exact (eq instr).mpr h
  | none =>
    cases hit : ProgramCheck.source (sourceListing base src) pc with
    | none => rfl
    | some instr =>
      have found := (eq instr).mp hit
      rw [h] at found
      contradiction

/-- Reordering the listing through the table leaves the actual SHA3 input unchanged. -/
private theorem samePreimage (p : ConfiguredProgram cfg) {xs ys : Listing}
    (same : ProgramCheck.source xs = ProgramCheck.source ys) :
    epochOnePublic p xs = epochOnePublic p ys := by
  simp only [epochOnePublic, ProgramCheck.epochOneInner, same]

/-- A valid public descriptor classifies this execution as single without advice. -/
theorem PublicDomain.route {statement : ConfiguredStatement s.configuration}
    (d : PublicDomain s statement) :
    s.registration.route = some .single ∧
    s.registration.supportsSingleAdvice = false ∧ s.registration.requiresAdvice = false := by
  have valid : s.registration.route.isSome = true := (Bool.and_eq_true_iff.mp d.valid).2
  have single : s.registration.route = some .single := by
    cases h : s.registration.continuationScope <;>
      simp [Full.Epoch1.Registration.route, h, d.mode] at valid ⊢
  refine ⟨single, ?_, ?_⟩
  · rw [Full.Epoch1.Registration.supportsSingleAdvice, single, d.mode]
    rfl
  · rw [Full.Epoch1.Registration.requiresAdvice, single]
    rfl

/-- On catalogue sizes the selected candidate itself supplies every rectangle check.
The bounds concern the actual exponents, never the other sizes allowed by the row.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
theorem placement_of_selection {registration : Full.Epoch1.Registration} {t b : ℕ}
    {header : Header registration.configuration t} {p : Placement}
    (valid : header.records.valid = true)
    (caps : registration.capacitiesAdmitted t header.records = true)
    (trace : 1 ≤ t ∧ t ≤ 28) (ram : 5 ≤ header.logKRam.toNat ∧ header.logKRam.toNat ≤ 31)
    (bytecode : 1 ≤ b ∧ b ≤ 28) (selected : selectedPlacement header b = some p) :
    PlacementAdmitted registration header b p := by
  have bound := Full.Epoch1.familyCapacity_le_of_admitted valid caps
  have limits : Limits header :=
    ⟨trace, ram, fun f => (bound (Full.Epoch1.straddleKind (f == .store))).2⟩
  have total := (bound .integerM).2
  have classes : Full.Epoch1.familyTypes .integerM =
      (List.finRange 13).map Full.Epoch1.RecordType.m := Full.Epoch1.familyTypes_eq .integerM
  rw [Full.Epoch1.familyCapacity_eq_sum valid, classes, List.map_map] at total
  change ((List.finRange mClassCount).map header.integerCapacity).sum ≤ 2 ^ t at total
  rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange] at total
  obtain ⟨candidate, chosen, trial⟩ := selectedTrial limits total bytecode
  have same := Option.some.inj (chosen.symm.trans selected)
  subst p
  obtain ⟨layout, tally, _⟩ := native (p := candidate.placement) bytecode.2 ram.2 trial.member
  obtain ⟨sizes, inside, apart⟩ := trial.correct
  rw [← tally] at inside
  exact ⟨chosen, layout, Nat.add_le_add trace.2 trial.sheets, sizes, inside, apart⟩

private theorem base_layout {statement : ConfiguredStatement cfg} {t a : ℕ}
    {pc : UInt64} {base : BaseAdmitted cfg}
    (checked : admitBase statement t a pc = .ok base) :
    base.traceExponent = t ∧ layoutOf statement.program.logKBytecode a = some base.widths := by
  unfold admitBase checkFinish at checked
  cases layout : admitLayout t statement.program.logKBytecode a statement.program.lowestAddress.toNat <;>
    simp only [layout, bind, Except.bind, pure, Except.pure, throw, throwThe,
      MonadExceptOf.throw] at checked
  case error => repeat' first | contradiction | split at checked
  case ok result =>
    have widths : layoutOf statement.program.logKBytecode a = some result.val := by
      unfold admitLayout at layout
      cases initial : layoutOf statement.program.logKBytecode a <;>
        simp only [initial, bind, Except.bind, pure, Except.pure, throw, throwThe,
          MonadExceptOf.throw] at layout
      case none => repeat' first | contradiction | split at layout
      case some =>
        repeat' first | contradiction | split at layout
        cases layout
        rfl
    repeat' first | contradiction | split at checked
    cases checked
    exact ⟨rfl, widths⟩

private theorem programFacts {statement : ConfiguredStatement cfg} {base : BaseAdmitted cfg}
    {t a b : ℕ} {pc : UInt64} {text : Listing}
    (checked : admitBase statement t a pc = .ok base)
    (program : checkEpochOne b statement.program text (ramImage base) = true) :
    statement.program.logKBytecode = b ∧
    (text.map Prod.fst).Nodup ∧ SourceProgram cfg base (ProgramCheck.source text) ∧
    statement.program.digest.toArray = (sha3Digest256 (epochOnePublic statement.program text)).data := by
  simp only [checkEpochOne, Bool.and_eq_true, decide_eq_true_eq, checkEpochOneDigest_iff] at program
  obtain ⟨⟨code, listing⟩, digest⟩ := program
  rw [← (admitBase_checks checked).1.1] at listing
  obtain ⟨unique, listed⟩ := (check_iff base).mp listing
  exact ⟨code, unique, listed, digest⟩

/-- A finite program check constructs an instance directly from public inputs.
The listing can be in any order. The digest and the RAM check use the same source. -/
def Instance.ofChecks {statement : ConfiguredStatement s.configuration}
    {base : BaseAdmitted s.configuration} {pc : UInt64} {text : Listing}
    (scope : s.configuration.InScope = true) (domain : PublicDomain s statement)
    (records : s.records.valid = true)
    (placement : PlacementAdmitted s.registration (s.header pc) s.logKBytecode s.placement)
    (checked : admitBase statement s.logT s.logKRam.toNat pc = .ok base)
    (program : checkEpochOne s.logKBytecode statement.program text (ramImage base) = true) :
    Instance s where
  statement := statement
  finalPc := pc
  base := base
  source := ProgramCheck.source text
  scope := scope
  domain := domain
  records := records
  placement := placement
  checked := checked
  bytecode := (programFacts checked program).1
  sourceProgram := (programFacts checked program).2.2.1
  digest := by
    have facts := programFacts checked program
    have same := (sourceListing_spec facts.2.2.1).2
    rw [samePreimage statement.program same]
    exact facts.2.2.2

namespace Instance

variable (i : Instance s)

/-- The registered capacities give the enabled-family and trace-budget checks of
the wire header independently of any parser. -/
theorem headerChecked :
    (Full.Epoch1.Header.mk (logT := s.logT) s.logKRam s.records i.finalPc).wellFormed
      s.configuration = true ∧ s.registration.traceAdmitted s.logT = true := by
  have caps := i.domain.capacities
  have enabled := Full.Epoch1.enabled_of_admitted caps
  have budget := Full.Epoch1.capacityCharge_le_of_admitted caps
  simp only [Full.Epoch1.Registration.capacitiesAdmitted, Bool.and_eq_true] at caps
  exact ⟨Bool.and_eq_true_iff.mpr
    ⟨Bool.and_eq_true_iff.mpr ⟨i.records, enabled⟩, decide_eq_true budget⟩, caps.1.1.1⟩

/-- Record admission combines entry validity and ordering with the registered domains and
capacity budgets. -/
theorem recordsAdmitted (i : Instance s) :
    Spec.Epoch1.recordsAdmitted s.registration s.logT s.records = true :=
  Bool.and_eq_true_iff.mpr ⟨i.records, i.domain.capacities⟩

/-- A placement checked for the reported PC works at every PC of this shape. -/
theorem placed (i : Instance s) : s.Placed :=
  (s.placed_iff i.finalPc).mpr ⟨i.recordsAdmitted, i.placement⟩

/-- The canonical frame keeps the original block and PC. -/
def frame (i : Instance s) : PlacedHeader := s.frame i.placed i.finalPc

/-- A frame with this shape and PC is the canonical frame, regardless of which
proof of placement was used to construct it. -/
theorem frame_unique (f : PlacedHeader) (shape : f.shape = s) (pc : f.header.finalPc = i.finalPc) :
    f = i.frame := by
  subst s
  exact f.frame_shape.symm.trans (congrArg (f.shape.frame f.shape_placed) pc)

/-- The selected capacities, pointer branch and plan all refer to this header.
The slot budget is available on both the primary and shared planning routes. -/
theorem frameChecks :
    i.frame.shape = s ∧ i.frame.header = i.header ∧
    selectedPlacement i.header s.logKBytecode = some i.frame.placement ∧
    i.frame.placement.integerCapacity = i.header.integerCapacity ∧
    bitzPlanAdmitted i.header.integerCapacity s.bitzPlan = true ∧
    (i.frame.placement.integer = none ↔ s.bitzPlan = none) ∧
    (∀ plan, s.bitzPlan = some plan → ∑ j, i.header.integerCapacity j ≤ 2 ^ plan.logSlots) := by
  exact ⟨rfl, rfl, i.placement.1, i.placed.capacities, i.placed.plan_admitted,
    i.placed.integer_none_iff.trans i.placed.plan_none_iff.symm,
    fun _ chosen => selectedSlots (counts := s.integerCapacity) chosen⟩

/-- Admission retains every statement field, checks the final PC against the program
table and fits the public I/O and image into the same RAM window. -/
theorem baseChecks :
    i.base.statement = i.statement ∧ i.base.finalPc = i.finalPc ∧
    i.base.traceExponent = s.logT ∧ i.base.logKRam = s.logKRam.toNat ∧
    i.base.logKBytecode = s.logKBytecode ∧
    Spec.checkMemoryBounds i.statement s.logKRam.toNat = .ok () ∧
    FinalPcChecked i.statement.program.pcBase s.logKBytecode i.finalPc ∧
    i.base.io.maskEnd ≤ 2 ^ s.logKRam.toNat ∧
    i.statement.program.imageStart + 2 ^ i.statement.program.logImageWords ≤ 2 ^ s.logKRam.toNat := by
  obtain ⟨⟨same, final, ram, _, memory⟩, io, image⟩ := admitBase_checks i.checked
  have finish := i.base.finalChecked
  rw [same, i.bytecode, final] at finish
  rw [same] at memory image
  refine ⟨same, final, (base_layout i.checked).1, ram, ?_, memory, finish, io, image⟩
  rw [BaseAdmitted.logKBytecode, same, i.bytecode]

/-- The selected and initial partitions agree on the two address dimensions. -/
theorem selectedLayout : LayoutFacts i.base.logKBytecode i.base.logKRam i.frame.widths := by
  obtain ⟨_, _, _, ram, code, _⟩ := i.baseChecks
  rw [ram, code]
  exact i.placement.2.1

/-- All public instances yield proof dimensions. The initial partition comes from
the statement check and the sheet exponent comes from the selected placement. -/
def dimensions (i : Instance s) : Dims where
  logT := s.logT
  logKRam := s.logKRam.toNat
  logKBytecode := s.logKBytecode
  logCommittedSheets := s.placement.logSheets
  hTrace := by
    have lower := i.base.layout.1.trace.1
    rw [(base_layout i.checked).1] at lower
    exact ⟨lower, (admitBase_checks i.checked).1.2.2.2.1⟩
  hRows := i.placement.2.2.1
  hRam := by
    rw [← (admitBase_checks i.checked).1.2.2.1]
    exact i.base.layout.1.ram
  hBytecode := by
    rw [← i.bytecode]
    exact i.statement.program.dimension
  widths := i.base.widths
  hLayout := by
    rw [← i.bytecode]
    exact (base_layout i.checked).2
  role := .single
  program := .publicProgram
  advice := .none
  hAdviceProgram := nofun
  hAdviceRole := nofun

/-- Every ideal instance supplies the finite check used at the replay boundary. -/
theorem programChecked :
    ProgramCheck.source (sourceListing i.base i.source) = i.source ∧
    checkEpochOne s.logKBytecode i.statement.program (sourceListing i.base i.source)
      (ramImage i.base) = true := by
  obtain ⟨unique, same⟩ := sourceListing_spec i.sourceProgram
  refine ⟨same, ?_⟩
  simp only [checkEpochOne, Bool.and_eq_true, decide_eq_true_eq, checkEpochOneDigest_iff]
  refine ⟨⟨i.bytecode, ?_⟩, i.digest⟩
  rw [← i.baseChecks.1, check_iff, same]
  exact ⟨unique, i.sourceProgram⟩

/-- The state sequence starts at the public entry and reaches the reported PC
on the final successful Sail call. The census and slot count use that same sequence. -/
theorem halting_iff (n : ℕ) :
    HaltingSailRun i n ↔
      n ≤ 2 ^ s.logT ∧ ∃ st : Fin (n + 1) → SailState,
        st 0 = initial i.base ∧
        Machine.Run.AdmissibleSailRun i.source (ramImage i.base) (ramWindow s.configuration i.base)
          i.base.pub i.statement.panic (Protocol.ProtectedWord i.base.protectedWords) n st ∧
        FitsCapacity i.header s.bitzPlan i.source st ∧
        (∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j)) ∧
        sailPc (st (Fin.last n)) = some i.finalPc.toBitVec := by
  rw [← i.baseChecks.1]
  rfl

end Instance

private theorem sameDimensions {x y : Dims}
    (trace : x.logT = y.logT) (ram : x.logKRam = y.logKRam)
    (code : x.logKBytecode = y.logKBytecode) (sheets : x.logCommittedSheets = y.logCommittedSheets)
    (widths : x.widths = y.widths) (role : x.role = y.role)
    (program : x.program = y.program) (advice : x.advice = y.advice) : x = y := by
  cases x
  cases y
  dsimp only at trace ram code sheets widths role program advice
  subst_vars
  rfl

/-- The initial widths are determined by the two address sizes. In particular,
varying the checked PC or statement within the shape preserves the public dimensions. -/
theorem Instance.dimensions_eq (i j : Instance s) : i.dimensions = j.dimensions := by
  have layout : layoutOf s.logKBytecode s.logKRam.toNat = some i.base.widths :=
    i.dimensions.hLayout
  exact sameDimensions rfl rfl rfl rfl (Option.some.inj (layout.symm.trans j.dimensions.hLayout))
    rfl rfl rfl

section Decoded

variable {d : Dims} {scheme : CommitmentScheme} {r : Full.Epoch1.Registration}
  {proof : DecodedExecution r.configuration d scheme}
  {statement : ConfiguredStatement r.configuration} {base : BaseAdmitted r.configuration}
  {text : Listing} {p : Placement}

private theorem ramByte (d : Dims) : d.logKRam.toUInt8.toNat = d.logKRam := by
  have upper : d.logKRam ≤ 32 := d.hRam.2
  rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]

/-- The catalogue adapter needs just the search result and sheet agreement beyond
the public component checks. It imposes no bound on the descriptor's other sizes. -/
theorem DecodedChecks.of_selection
    (publicProgram : d.program = .publicProgram) (single : d.role = .single)
    (domain : PublicDomain (Shape.ofProof r proof p) statement)
    (checked : admitBase statement d.logT d.logKRam proof.finalPc = .ok base)
    (program : checkEpochOne d.logKBytecode statement.program text (ramImage base) = true)
    (trace : d.logT ≤ 28) (ram : d.logKRam ≤ 31)
    (selected : selectedPlacement (Header.ofProof proof) d.logKBytecode = some p)
    (sheets : p.logSheets = d.logCommittedSheets) :
    DecodedChecks r proof statement base text p := by
  have wire := proof.checked
  simp only [Full.Epoch1.Header.wellFormed, Bool.and_eq_true] at wire
  have range : 5 ≤ (Header.ofProof proof).logKRam.toNat ∧
      (Header.ofProof proof).logKRam.toNat ≤ 31 := by
    change 5 ≤ d.logKRam.toUInt8.toNat ∧ d.logKRam.toUInt8.toNat ≤ 31
    rw [ramByte]
    exact ⟨d.hRam.1, ram⟩
  exact ⟨publicProgram, single, domain, checked, program,
    placement_of_selection (registration := r) (header := Header.ofProof proof)
      wire.1.1 domain.capacities ⟨d.hTrace.1, trace⟩ range d.hBytecode selected, sheets⟩

variable (c : DecodedChecks r proof statement base text p)

/-- The typed adapter preserves every data field, including the statement's digest.
Only public checks and the proof's retained header enter the construction. -/
def Instance.ofProof (c : DecodedChecks r proof statement base text p)
    (scope : r.configuration.InScope = true) : Instance (Shape.ofProof r proof p) :=
  Instance.ofChecks (s := Shape.ofProof r proof p) (pc := proof.finalPc) (base := base)
    (text := text) scope c.domain
    (by
      have wire := proof.checked
      simp only [Full.Epoch1.Header.wellFormed, Bool.and_eq_true] at wire
      exact wire.1.1)
    c.placement
    (by
      change admitBase statement d.logT d.logKRam.toUInt8.toNat proof.finalPc = .ok base
      rw [ramByte]
      exact c.checked)
    c.program

/-- A separately constructed frame agreeing with the typed inputs is the canonical one.
The cast changes only the two dependent indices of the header. -/
theorem DecodedChecks.frame_eq (scope : r.configuration.InScope = true) (f : PlacedHeader)
    (reg : f.registration = r) (config : f.registration.configuration = r.configuration)
    (time : f.logT = d.logT)
    (header : cast (congrArg₂ Header config time) f.header = Header.ofProof proof)
    (code : f.logKBytecode = d.logKBytecode) :
    f = (Instance.ofProof c scope).frame := by
  obtain ⟨shape, pc⟩ := PlacedHeader.shape_eq_ofProof r proof f reg config time header code
  have placed := f.shape_placed
  rw [shape] at placed
  have chosen : selectedPlacement (Header.ofProof proof) d.logKBytecode = some f.placement :=
    (placed.2 proof.finalPc).1
  have placement := Option.some.inj (chosen.symm.trans c.placement.1)
  rw [placement] at shape
  exact (Instance.ofProof c scope).frame_unique f shape pc

/-- The public form rules out advice. Equality of the initial widths follows from
the base layout check, independently of the selected widths. -/
theorem DecodedChecks.dimensions_eq (scope : r.configuration.InScope = true) :
    (Instance.ofProof c scope).dimensions = d := by
  have bare : d.advice.isAdvised ≠ true := by
    intro advised
    have committed := d.hAdviceProgram advised
    rw [c.publicProgram] at committed
    contradiction
  have advice : d.advice = .none := by
    cases h : d.advice <;> simp [h, AdviceForm.isAdvised] at bare ⊢
  have layout := (base_layout c.checked).2
  rw [(programFacts c.checked c.program).1] at layout
  exact sameDimensions rfl (ramByte d) rfl c.sheets (Option.some.inj (layout.symm.trans d.hLayout))
    c.single.symm c.publicProgram.symm advice.symm

/-- The typed public checks fix the program, entry, image, I/O and panic bit through
the entire statement. The PC and memory checks use the original decoded exponents. -/
theorem DecodedChecks.baseChecks (c : DecodedChecks r proof statement base text p) :
    r.route = some .single ∧ base.statement = statement ∧ base.traceExponent = d.logT ∧
    base.logKRam = d.logKRam ∧ base.logKBytecode = d.logKBytecode ∧
    base.finalPc = proof.finalPc ∧
    FinalPcChecked statement.program.pcBase d.logKBytecode proof.finalPc ∧
    Spec.checkMemoryBounds statement d.logKRam = .ok () ∧
    SourceProgram r.configuration base (ProgramCheck.source text) ∧
    Full.maskContains r.sizes.ramBits d.logKRam = true ∧
    Full.maskContains r.sizes.committedRowBits d.logCommittedRows = true := by
  obtain ⟨same, final, ram, _, memory⟩ := (admitBase_checks c.checked).1
  obtain ⟨code, _, listed, _⟩ := programFacts c.checked c.program
  have finish := base.finalChecked
  rw [same, code, final] at finish
  rw [same] at memory
  refine ⟨c.domain.route.1, same, (base_layout c.checked).1, ram, ?_, final, finish, memory,
    listed, ?_, ?_⟩
  · rw [BaseAdmitted.logKBytecode, same, code]
  · have allowed : Full.maskContains r.sizes.ramBits d.logKRam.toUInt8.toNat = true :=
      c.domain.ram
    rw [ramByte] at allowed
    exact allowed
  · rw [Dims.logCommittedRows, ← c.sheets]
    exact c.domain.committed

/-- The typed and ideal indices agree for all configured masks. The same successful
prefix, including its first and last states, witnesses execution and every capacity. -/
theorem decoded_admission (scope : r.configuration.InScope = true) :
    let i := Instance.ofProof c scope
    let f := i.frame
    i.dimensions = d ∧ i.statement = statement ∧ i.base = base ∧
    i.source = ProgramCheck.source text ∧ i.finalPc = proof.finalPc ∧
    f.shape = Shape.ofProof r proof p ∧ f.registration = r ∧
    f.header = Header.ofProof proof ∧ f.header.records = proof.records ∧
    f.header.finalPc = proof.finalPc ∧ f.logT = d.logT ∧ f.logKRam = d.logKRam ∧
    f.logKBytecode = d.logKBytecode ∧ f.placement = p ∧
    f.placement.logSheets = d.logCommittedSheets ∧
    f.widths = p.widths d.logKBytecode d.logKRam ∧ base.widths = d.widths ∧
    LayoutFacts base.logKBytecode base.logKRam f.widths ∧
    selectedPlacement (Header.ofProof proof) d.logKBytecode = some p ∧
    p.integerCapacity = (Header.ofProof proof).integerCapacity ∧
    bitzPlanAdmitted f.header.integerCapacity f.shape.bitzPlan = true ∧
    proof.integerPointer = p.integer.isSome ∧ proof.integerPointer = f.shape.bitzPlan.isSome ∧
    proof.classCounts.integer = integerWords r.configuration f.header.records ∧
    proof.classCounts.bigint = bigintWords r.configuration f.header.records ∧
    proof.familyExponents = recordExponents r.configuration f.header.records ∧
    statement.program.digest.toArray = (sha3Digest256 (epochOnePublic statement.program text)).data ∧
    ∀ n, HaltingSailRun i n ↔
      n ≤ 2 ^ d.logT ∧ ∃ st : Fin (n + 1) → SailState,
        st 0 = initial base ∧
        Machine.Run.AdmissibleSailRun (ProgramCheck.source text) (ramImage base)
          (ramWindow r.configuration base) base.pub statement.panic
          (Protocol.ProtectedWord base.protectedWords) n st ∧
        FitsCapacity (Header.ofProof proof) (selectedPlan (Header.ofProof proof).integerCapacity)
          (ProgramCheck.source text) st ∧
        (∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial base) = .ok () (st j)) ∧
        sailPc (st (Fin.last n)) = some proof.finalPc.toBitVec := by
  let i := Instance.ofProof c scope
  have dims := c.dimensions_eq scope
  obtain ⟨pointer, plan⟩ := Shape.ofProof_pointer r proof p i.placed
  exact ⟨dims, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ramByte d, rfl, rfl, c.sheets,
    congrArg (p.widths d.logKBytecode) (ramByte d), congrArg Dims.widths dims, i.selectedLayout,
    c.placement.1, i.placed.capacities, i.placed.plan_admitted, pointer, plan, proof.integer,
    proof.bigint, proof.flags, (programFacts c.checked c.program).2.2.2, i.halting_iff⟩

/-- At mask 3 the same adapter specializes to RV64IM with Zicclsm. No reservation
or live-count hypothesis is needed to choose this scope. -/
theorem decoded_admission_mask3 (mask : r.configuration.mask = 3) :
    let i := Instance.ofProof c (Piop.Composition.Configured.inScope_of_mask mask)
    i.dimensions = d ∧ i.frame.header = Header.ofProof proof ∧
    ∀ n, HaltingSailRun i n ↔ PublicRun (Header.ofProof proof) base (ProgramCheck.source text) n := by
  have scope := Piop.Composition.Configured.inScope_of_mask mask
  exact ⟨(decoded_admission c scope).1, rfl, fun _ => Iff.rfl⟩

end Decoded

end BinaryJoltQed.Spec.Epoch1
