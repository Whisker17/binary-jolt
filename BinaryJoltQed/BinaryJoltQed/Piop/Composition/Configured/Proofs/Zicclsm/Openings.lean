import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Read
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns

/-!
# Opening the router claims

The register openings, the configured bytecode claims and the last column reduction
determine every native router field except the memory read. The decoded store increments
identify the RAM history used by the read protocol with the one in the native router.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol EvalContext Reduce.Ports Reduce.Cycles Memory Verifier.Transcript
open Integer.Bridge
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
open private low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private increment_columns from BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
open private writes_eq lift_decode from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement
open private placed_list from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer

variable {s : Spec.Shape} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {g : PortGeometry} {placement : PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}
  {claims : MemoryClaims native placement} {d : B.Data} {bits : BitTable a}
  {router : RouterClaims a g}

def History (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (b : BitTable a) (rs : List Rv64i.StraddleRecord) (d : B.Data) :=
  Decodes p d → Read.portRamRead (readConfig n) (readHooks n p) b d =
    Constraints.Run.ramRead a.widths (fieldTable b) rs n.pub

namespace StraddlePlacement

theorem history_of_rows (inst : Spec.Instance s) (w : Witness s)
    (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v) (b : BitTable a)
    (records : B.Data → List Rv64i.StraddleRecord) (d : B.Data)
    (rows : NativeRows inst n) (recordsEq : records d = inst.decodeStraddle w)
    (dimensions : g = PortGeometry.ofAdmitted inst.admitted)
    (size : v.logCommittedSheets = s.placement.logSheets)
    (rectangles : p.configured.placement.rects = s.placement.rects)
    (reads : ∀ j z, v.cells d j z = if cell (shape := s) w j.val z.val then 1 else 0) :
    History n p b (records d) d := by
  intro decode
  obtain ⟨slots, hd⟩ := lift_decode (p.tables d) decode
  have order := placed_list inst w n p records d rows recordsEq dimensions size rectangles reads slots hd
  have writes := writes_eq n p records d slots hd order
  funext i j
  simp only [Read.portRamRead, Read.portRamVal, Constraints.Run.ramRead, Constraints.Run.ramVal,
    writes]
  rfl

end StraddlePlacement

def readSource (n : Bytecode.NativeConfiguration a) (r : RouterClaims a g) :
    Read.ReadSources (readConfig n) :=
  ⟨r.slot, r.cycle, r.values.rs1, r.values.rs2, r.values.rdPre, r.values.ramRead⟩

private theorem at_cycle {k : ℕ} (x : Fin k → F128) (r : Fin a.logT → F128)
    (f : Fin (2 ^ k) → Fin (2 ^ a.logT) → F128) :
    Read.twoPartValue x r f = Router.Cycles.tableAt a f x r :=
  (sum_table x r f).symm

structure OtherOpenings (n : Bytecode.NativeConfiguration a) (b : BitTable a)
    (r : RouterClaims a g) : Prop where
  native : ∀ records, Read.registerClaims (readSource n r).toInput =
      Read.registerValues (readConfig n) b (readSource n r).toInput →
    r.values = { nativeValues n records r.slot r.cycle b with ramRead := r.values.ramRead }
  advice : n.configuration.adv = true → r.advice =
    mleAt r.cycle (Tables.fetch a.widths (fieldTable b) (Bytecode.adviceRowTable n))
  increment : g.occupied .load = true → r.increment =
    Router.Cycles.tableAt a (Tables.incTable (fieldTable b)) (slice r.slot 0 6) r.cycle
  shared : ∀ cells, r.cells = some cells →
    cells.code = mleAt r.cycle (Tables.fetch a.widths (fieldTable b) (Bytecode.straddleRowTable n)) ∧
    cells.address = mleAt r.cycle (fun j => addressValue a.widths (slice r.slot 0 6) (b j))

private theorem added_eq (present : Bool) (x : F128) (h : present = true) :
    (addedClaim present x).value = x := by subst present; rfl

set_option maxHeartbeats 600000 in
theorem Reduced.other {out : Bytecode.ConfiguredOutput a native occ}
    {bridge integer ports opening}
    (red : Reduced claims out bridge integer ports opening d)
    (rows : (fun j => sheetZero (v.traceRow d j)) = fieldTable bits)
    (missing : occ.advice = false → claims.router.advice = 0)
    (occupied : claims.router.cells.isSome = occ.straddle)
    (bc : Bytecode.ConfiguredClaimsHold a native occ (claims.bytecode occ) bits) :
    OtherOpenings native bits claims.router := by
  let r := claims.router
  have canonical := red.canonical
  rw [rows] at canonical
  have unpack {n : ℕ} (p : Fin n → F128) : pointOf (Vector.ofFn p) = p := by
    funext i
    simp [pointOf]
  unfold CanonicalClaimsHold at canonical
  simp only [MemoryClaims.nativeInput, unpack] at canonical
  have columns (c) (mem : c ∈ addedColumns r bridge) : c.value =
      ∑ j, Protocol.eq r.cycle (Protocol.bits j) * ∑ y, c.columnWeight y * fieldTable bits j y := by
    rw [← rows]
    exact red.columns c mem
  constructor
  · intro records reg
    have h₁ := congrFun reg 0
    have h₂ := congrFun reg 1
    have h₃ := congrFun reg 2
    simp only [Read.registerClaims, Read.registerValues, readSource, Read.ReadSources.toInput,
      low_bits, Matrix.cons_val_zero, Matrix.cons_val_one] at h₁ h₂ h₃
    apply (Verifier.Stages.Router.Cycles.Values.mk.injEq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).mpr
    refine ⟨h₁.trans (at_cycle (a := a) _ _ _), h₂.trans (at_cycle (a := a) _ _ _),
      h₃.trans (at_cycle (a := a) _ _ _), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rfl,
      ?_, ?_, ?_, canonical.2.2.2.2.2.2.1⟩
    · exact congrArg (fun c => c.imm) bc.1
    · exact congrArg (fun c => c.fallThroughPC) bc.1
    · exact congrArg (fun c => c.pcPlusImm) bc.1
    · exact congrArg (fun c => c.pc) bc.1
    · exact congrArg (fun c => c.nextPC) bc.1
    · exact canonical.2.2.2.1.trans (at_cycle (a := a) _ _ _)
    · exact congrArg (fun c => c.variant) bc.1
    · exact congrArg (fun c => c.shiftKind) bc.1
    · exact canonical.2.2.2.2.1.trans (at_cycle (a := a) _ _ _)
    · exact canonical.2.2.2.2.2.1.trans (at_cycle (a := a) _ _ _)
    · exact congrArg (fun c => c.accessKind) bc.1
    · exact congrArg (fun c => c.keyKind) bc.1
    · exact congrArg (fun c => c.branch) bc.1
  · intro on
    have eq : (addedClaim (Bytecode.advicePresent native occ) r.advice).value = r.advice := by
      unfold Bytecode.advicePresent
      rw [on, Bool.and_true]
      cases h : occ.advice
      · exact (missing h).symm
      · rfl
    exact eq.symm.trans (bc.2.1 on)
  · intro on
    let x := slice r.slot 0 6
    refine (columns ⟨(BridgeRead.weight x · .increment), r.increment⟩
      (by simp [addedColumns, on, x])).trans ?_
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact (increment_columns (fieldTable bits) j x).symm
  · intro cells someCells
    have on : occ.straddle = true := by rw [← occupied, someCells]; rfl
    constructor
    · have code := (added_eq _ ((claims.router.cells.map Straddle.RouterCells.code).getD 0)
        on).symm.trans (bc.2.2 on)
      rw [someCells] at code
      exact code
    · let x := slice r.slot 0 6
      refine (columns ⟨(fun y => addressValue a.widths x (fun i => i == y)), cells.address⟩
        (by simp [addedColumns, r, someCells, x])).trans ?_
      refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
      exact (address_linear a.widths x (bits j)).symm


theorem memory_facts {records : List Rv64i.StraddleRecord} {trace : B.Data → BitTable a}
    (history : History native placement (trace d) records d)
    (rest : OtherOpenings native (trace d) router)
    (params : ∃ m : MemoryClaims native placement, m.router = router ∧
      m.reads.p = (fun i => router.slot (Fin.castLE (by decide) i)) ∧
      (m.ports,d) ∈ parameterInputLanguage g (pointerReads g) (O := B) placement.tables)
    {M : List F128 → Prop}
    (checked : Read.ProjectedInput (readConfig native) B trace (readHooks native placement) d
      (readSource native router).toInput 0 M)
    (corrected : Corrected (readConfig native) trace (readHooks native placement) d
      (readSource native router).toInput) :
    MemoryFacts native placement (trace d) records d router := by
  have base := rest.native records checked.1
  refine ⟨params, fun req => (checked.2.2 req).2, ?_, ?_, rest.advice, rest.increment,
    fun _ => rest.shared⟩
  · intro decode req
    have eq := (checked.2.2 req).1
    simp only [readSource, Read.ReadSources.toInput, low_bits, history decode] at eq
    have he := eq.trans (at_cycle (a := a) _ _ _)
    refine base.trans ?_
    rw [he]
    rfl
  · intro decode
    simp only [Corrected, readSource, Read.ReadSources.toInput, low_bits, history decode] at corrected
    refine base.trans ?_
    refine congrArg (fun y => { nativeValues native records router.slot router.cycle (trace d)
      with ramRead := y }) (corrected.trans ?_)
    exact congrArg₂ (· - ·) (at_cycle (a := a) _ _ _)
      (congrArg (_ * ·) (at_cycle (a := a) _ _ _))

end BinaryJoltQed.Piop.Composition.Configured
