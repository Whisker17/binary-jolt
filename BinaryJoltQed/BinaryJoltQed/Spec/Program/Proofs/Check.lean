import BinaryJoltQed.Spec.Program.Check
import BinaryJoltQed.Spec.Proofs.PublicRows
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Statements

/-!
# From checked program bytes to the interactive guarantees

`program` builds a configured program from raw columns and a successful table check.
`check_iff` relates the finite check to the three fields of `SourceProgram`.
`passesEpochOne` checks the original statement against the epoch-1 digest.
The interactive corollaries use `ofEpochOneCheck`, which recomputes the digest for
the current model and preserves all other statement fields.
-/

namespace BinaryJoltQed.Spec.ProgramCheck

open Bytecode Rv64i Run Verifier
open VCVio.Algorithms.Keccak

variable {cfg : Configuration} {r : Raw} {text : Listing}

private theorem lookup_iff (unique : (text.map Prod.fst).Nodup) (pc : Word) (i : Instr) :
    source text pc = some i ↔ (pc, i) ∈ text := by
  unfold source
  constructor
  · intro h
    obtain ⟨l, t, rfl, _⟩ := List.lookup_eq_some_iff.mp h
    simp
  · induction text with
    | nil => simp
    | cons e tail ih =>
      obtain ⟨addr, j⟩ := e
      simp only [List.map_cons, List.nodup_cons] at unique
      intro h
      rcases List.mem_cons.mp h with eq | mem
      · cases eq
        exact List.lookup_cons_self
      · have ne : pc ≠ addr := by
          rintro rfl
          exact unique.1 (List.mem_map.mpr ⟨_, mem, rfl⟩)
        rw [List.lookup_cons, beq_eq_false_iff_ne.mpr ne]
        exact ih unique.2 mem

/-- The four successful reads supply exactly the witnesses of `CodeAt`. -/
theorem fetch_iff (ram : Bytes) (pc : Word) (i : Instr) :
    fetch ram pc i = true ↔ CodeAt ram pc i := by
  simp only [fetch, Option.any_eq_true, decide_eq_true_eq, CodeAt]
  constructor
  · rintro ⟨a, ha, b, hb, c, hc, d, hd, h⟩
    exact ⟨a, b, c, d, ha, hb, hc, hd, h⟩
  · rintro ⟨a, b, c, d, ha, hb, hc, hd, h⟩
    exact ⟨a, ha, b, hb, c, hc, d, hd, h⟩

/-- The table test checks every listed PC and every valid row. -/
theorem checkTable_iff : checkTable cfg r text = true ↔
    Fields cfg r ∧ (text.map Prod.fst).Nodup ∧
    (∀ pc i, source text pc = some i →
      evenOffset i = true ∧ Lowered cfg r.pub r.lowestAddress.toBitVec pc i) ∧
    (∀ k, r.pub.valid k = true → (source text (r.pub.pc k)).isSome = true) := by
  simp only [checkTable, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
  constructor
  · rintro ⟨⟨⟨fields, unique⟩, lower⟩, listed⟩
    exact ⟨fields, unique, fun pc i h => lower (pc, i) ((lookup_iff unique pc i).mp h), listed⟩
  · rintro ⟨fields, unique, lower, listed⟩
    exact ⟨⟨⟨fields, unique⟩, fun e h => lower e.1 e.2 ((lookup_iff unique _ _).mpr h)⟩, listed⟩

/-- A valid row has a source witness at its own PC. The PC range prevents wrapping
and the lookup equation fixes the index of the lowered instruction. -/
theorem configuredSource (h : checkTable cfg r text = true) :
    ConfiguredSourceRows cfg r.lowestAddress.toBitVec r.pub := by
  obtain ⟨fields, _, lower, listed⟩ := checkTable_iff.mp h
  intro k hv
  obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (listed k hv)
  obtain ⟨even, j, hj, row, lowered, stored⟩ := lower _ i hi
  have range := fields.2.2.2.2.1
  obtain rfl := Option.some.inj (hj.symm.trans (rowIndex_pc range k))
  exact ⟨i, row, even, lowered, stored⟩

/-- Construct all the proof fields needed to submit a program for header admission.
The digest remains untrusted until `checkEpochOneDigest` succeeds (`passesEpochOne` checks the
table and the digest together). `checkDigest` is the earlier model comparison, which uses the
epoch-5 domains for masks 1–3.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::lower` -/
def program (digest : Vector UInt8 32) (h : checkTable cfg r text = true) :
    ConfiguredProgram cfg :=
  let f := (checkTable_iff.mp h).1
  { logKBytecode := r.logKBytecode, pcBase := r.pcBase, entryPc := r.entryPc
    lowestAddress := r.lowestAddress, dimension := f.1, entryAligned := f.2.1
    rows := r.rows, image := r.image, digest
    sized := f.2.2.1, imageOk := f.2.2.2.1, pcRange := f.2.2.2.2.1
    encoded := f.2.2.2.2.2.1, source := configuredSource h, first := f.2.2.2.2.2.2 }

/-- Before admission the check characterizes the configured fields and the three
source conditions relative to a supplied byte map. Decoding implies even offsets. -/
theorem checkRaw_iff (ram : Bytes) : check cfg r text ram = true ↔
    Fields cfg r ∧ ConfiguredSourceRows cfg r.lowestAddress.toBitVec r.pub ∧
    (text.map Prod.fst).Nodup ∧
    (∀ pc i, source text pc = some i → Lowered cfg r.pub r.lowestAddress.toBitVec pc i) ∧
    (∀ k, r.pub.valid k = true → (source text (r.pub.pc k)).isSome = true) ∧
    (∀ pc i, source text pc = some i → CodeAt ram pc i) := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, fetch_iff]
  constructor
  · rintro ⟨h, bytes⟩
    obtain ⟨fields, unique, lower, listed⟩ := checkTable_iff.mp h
    exact ⟨fields, configuredSource h, unique, fun pc i hi => (lower pc i hi).2, listed,
      fun pc i hi => bytes (pc, i) ((lookup_iff unique pc i).mp hi)⟩
  · rintro ⟨fields, _, unique, lower, listed, bytes⟩
    refine ⟨checkTable_iff.mpr ⟨fields, unique, ?_, listed⟩,
      fun e he => bytes e.1 e.2 ((lookup_iff unique _ _).mpr he)⟩
    intro pc i hi
    obtain ⟨_, _, _, _, _, _, _, _, _, dec, _⟩ := bytes pc i hi
    exact ⟨evenOffset_of_sourceDecodes dec, lower pc i hi⟩

/-- On admitted data, the check is equivalent to `SourceProgram` and uniqueness of
the PCs in the list. A function alone cannot distinguish duplicate list entries. -/
theorem check_iff (base : BaseAdmitted cfg) :
    check cfg (raw base.statement.program) text (ramImage base) = true ↔
      (text.map Prod.fst).Nodup ∧ SourceProgram cfg base (source text) := by
  let p := base.statement.program
  have range : base.pub.PcRangeFits := ⟨p.pcRange.aligned, p.pcRange.fits⟩
  rw [checkRaw_iff]
  constructor
  · rintro ⟨_, _, unique, lower, listed, bytes⟩
    refine ⟨unique, ?_, ?_, bytes⟩
    · intro pc i hi
      obtain ⟨k, hk, row, hl, hs⟩ := lower pc i hi
      exact ⟨k, row, hk, hl, hs.valid, hs.variant, hs.shiftKind, hs.accessKind, hs.keyKind,
        hs.branch, hs.store, hs.rs1_lt, hs.rs2_lt, hs.rd_lt, hs.rs1, hs.rs2, hs.rd, hs.imm, hs.pcImm⟩
    · intro pc k hk hv
      rw [← pc_of_rowIndex range hk]
      exact listed k hv
  · rintro ⟨unique, h⟩
    refine ⟨⟨p.dimension, p.entryAligned, p.sized, p.imageOk, p.pcRange, p.encoded, p.first⟩,
      p.source, unique, ?_, fun k hv => h.listed _ k (rowIndex_pc range k) hv, h.decodes⟩
    intro pc i hi
    obtain ⟨k, row, hk, hl, hs⟩ := h.lowers pc i hi
    exact ⟨k, hk, row, hl, hs.valid, hs.variant, hs.shiftKind, hs.accessKind, hs.keyKind,
      hs.branch, hs.store, hs.rs1_lt, hs.rs2_lt, hs.rd_lt, hs.rs1, hs.rs2, hs.rd, hs.imm, hs.pcImm⟩

/-- The model requires equality of all 32 statement bytes with the outer SHA3-256
digest. The outer input includes the entry PC and the hash of the text and image. -/
theorem checkDigest_iff (p : ConfiguredProgram cfg) :
    checkDigest p text = true ↔ p.DigestMatches (source text) := by
  simp only [checkDigest, ConfiguredProgram.DigestMatches, decide_eq_true_eq]

/-- The epoch-1 comparison uses the configured v1 domain even while the old theorem
statements refer to the earlier configured domain. -/
theorem checkEpochOneDigest_iff (p : ConfiguredProgram cfg) :
    checkEpochOneDigest p text = true ↔
      p.digest.toArray = (sha3Digest256 (epochOnePublic p text)).data := by
  simp only [checkEpochOneDigest, decide_eq_true_eq]

/-- In the base configuration both comparisons use the same preimage. -/
theorem base_digest (p : ConfiguredProgram .rv64i) :
    checkEpochOneDigest p text = checkDigest p text := rfl

private theorem inner_hash_eq {c d : Configuration} (x y : ByteArray)
    (p : ConfiguredProgram c) (q : ConfiguredProgram d)
    (eq : ProgramDigest.publicPreimage c x p.pcBase p.logKBytecode p.extent
        p.lowestAddress p.imageStart p.logImageWords p.entryPc =
      ProgramDigest.publicPreimage d y q.pcBase q.logKBytecode q.extent
        q.lowestAddress q.imageStart q.logImageWords q.entryPc) :
    sha3Digest256 x = sha3Digest256 y := by
  simp only [ProgramDigest.publicPreimage, List.foldl_cons, List.foldl_nil,
    ByteArray.append_assoc, ByteArray.append_right_inj] at eq
  exact ByteArray.append_inj_left eq (by simp)

/-- The same digest in two model statements binds both serialized inputs under
the local SHA3-256 hypothesis. Comparing a digest with recomputed bytes needs no
cryptographic hypothesis. -/
theorem digest_binding {d : Configuration} {p : ConfiguredProgram cfg}
    {q : ConfiguredProgram d} {other : Listing}
    (hp : checkDigest p text = true) (hq : checkDigest q other = true)
    (same : p.digest = q.digest)
    (noCollision : NoSha3Collision (p.publicPreimage (source text)) (q.publicPreimage (source other))
      (p.programPreimage (source text)) (q.programPreimage (source other))) :
    p.publicPreimage (source text) = q.publicPreimage (source other) ∧
      p.programPreimage (source text) = q.programPreimage (source other) := by
  have left := (checkDigest_iff p).mp hp
  have right := (checkDigest_iff q).mp hq
  unfold ConfiguredProgram.DigestMatches at left right
  have outer := noCollision.1 (ByteArray.ext (by rw [← left, ← right, same]))
  exact ⟨outer, noCollision.2 (inner_hash_eq _ _ p q outer)⟩

/-- Equal checked epoch-1 digests bind both hash inputs unless one of these two
pairs collides. The conclusion concerns the serialized preimages. -/
theorem epochOne_binding {d : Configuration} {p : ConfiguredProgram cfg}
    {q : ConfiguredProgram d} {other : Listing}
    (hp : checkEpochOneDigest p text = true) (hq : checkEpochOneDigest q other = true)
    (same : p.digest = q.digest)
    (noCollision : NoSha3Collision (epochOnePublic p text) (epochOnePublic q other)
      (epochOneInner p text) (epochOneInner q other)) :
    epochOnePublic p text = epochOnePublic q other ∧
      epochOneInner p text = epochOneInner q other := by
  have outer := noCollision.1 (ByteArray.ext (by
    rw [← (checkEpochOneDigest_iff p).mp hp, ← (checkEpochOneDigest_iff q).mp hq, same]))
  exact ⟨outer, noCollision.2 (inner_hash_eq _ _ p q outer)⟩

/-- Header admission supplies the RAM window and the public statement.
The caller can build the statement's program with `program`. -/
structure Admission (shape : Shape) where
  /-- The header's halt address. -/
  finalPc : UInt64
  /-- The result of the existing header check. -/
  result : Spec.Admitted shape.registration shape.logT
  /-- The result belongs to this statement, header, placement and arithmetic plan. -/
  accepted : admitHeader shape.registration result.base.statement (shape.header finalPc)
    shape.placement shape.bitzPlan = .ok result

variable {shape : Shape}

/-- Package an ordinary successful header check. Admission preserves the statement,
including the program that the caller constructed from the table check. -/
def Admission.ofAccepted {statement : ConfiguredStatement shape.configuration}
    {result : Spec.Admitted shape.registration shape.logT} {finalPc : UInt64}
    (accepted : admitHeader shape.registration statement (shape.header finalPc)
      shape.placement shape.bitzPlan = .ok result) : Admission shape :=
  ⟨finalPc, result, by
    rw [(admitBase_checks (admitHeader_checks accepted).2.1).1.1]
    exact accepted⟩

/-- Check all preprocessing premises of the current `Instance` after header admission. -/
def passes (a : Admission shape) (text : Listing) : Bool :=
  let base := a.result.base
  let p := base.statement.program
  decide (p.logKBytecode = shape.logKBytecode) &&
    check shape.configuration (raw p) text (ramImage base) && checkDigest p text

/-- The final comparison enforces the digest of the same source and the same table
whose bytes the checker read from admitted RAM. -/
theorem passes_iff (a : Admission shape) :
    passes a text = true ↔
      a.result.base.logKBytecode = shape.logKBytecode ∧
      (text.map Prod.fst).Nodup ∧
      SourceProgram shape.configuration a.result.base (source text) ∧
      a.result.base.statement.program.DigestMatches (source text) := by
  simp only [passes, Bool.and_eq_true, decide_eq_true_eq, check_iff, checkDigest_iff,
    BaseAdmitted.logKBytecode, and_assoc]

/-- Build an instance using only the header result, the listing and the Boolean check. -/
def ofCheck (a : Admission shape) (text : Listing) (h : passes a text = true) : Instance shape :=
  let facts := (passes_iff a).mp h
  ⟨a.result.base.statement, source text, a.finalPc, a.result, a.accepted,
    facts.1, facts.2.2.1, facts.2.2.2⟩

/-- Check the actual wire digest against the admitted table and RAM. -/
def passesEpochOne (a : Admission shape) (text : Listing) : Bool :=
  checkEpochOne shape.logKBytecode a.result.base.statement.program text (ramImage a.result.base)

/-- Acceptance requires the epoch-1 SHA3-256 digest of the listed program,
independently of the digest domain in `Instance`. -/
theorem passesEpochOne_iff (a : Admission shape) :
    passesEpochOne a text = true ↔
      a.result.base.logKBytecode = shape.logKBytecode ∧
      (text.map Prod.fst).Nodup ∧
      SourceProgram shape.configuration a.result.base (source text) ∧
      a.result.base.statement.program.digest.toArray =
        (sha3Digest256 (epochOnePublic a.result.base.statement.program text)).data := by
  simp only [passesEpochOne, checkEpochOne, Bool.and_eq_true, decide_eq_true_eq, check_iff,
    checkEpochOneDigest_iff, BaseAdmitted.logKBytecode, and_assoc]

/-- Replace just the digest, keeping the program, image and device data fixed. -/
def setDigest (s : ConfiguredStatement cfg) (digest : Vector UInt8 32) :=
  { s with program := { s.program with digest } }

private def setBaseDigest (base : BaseAdmitted cfg) (digest : Vector UInt8 32) :=
  { base with statement := setDigest base.statement digest }

set_option maxHeartbeats 1200000 in
private theorem recheckBase {s : ConfiguredStatement cfg} {t ram : ℕ} {pc : UInt64}
    {base : BaseAdmitted cfg} (ok : admitBase s t ram pc = .ok base) (digest : Vector UInt8 32) :
    admitBase (setDigest s digest) t ram pc = .ok (setBaseDigest base digest) := by
  have memory : checkMemoryBounds (setDigest s digest) ram = checkMemoryBounds s ram := rfl
  have start : (setDigest s digest).program.imageStart = s.program.imageStart := rfl
  have words : (setDigest s digest).program.logImageWords = s.program.logImageWords := rfl
  have extent : (setDigest s digest).program.extent = s.program.extent := rfl
  unfold admitBase checkFinish at ok ⊢
  simp only [memory, start, words, extent]
  simp only [setDigest, bind, Except.bind, pure, Except.pure, throw, throwThe,
    MonadExceptOf.throw] at ok ⊢
  repeat' first | contradiction | split at ok
  injection ok with he
  subst base
  simp_all only [↓reduceIte]
  have hpw := ‹protectedWordsOf _ _ _ _ = Except.ok _›
  split <;> rename_i heq <;> simp only [ConfiguredProgram.extent] at hpw heq <;>
    rw [hpw] at heq <;> cases heq
  rfl

private theorem recheckHeader {reg : Registration} {t : ℕ} {s : ConfiguredStatement reg.configuration}
    {h : Header reg.configuration t} {p : Placement} {plan : Option BitzPlan}
    {a : Spec.Admitted reg t} (ok : admitHeader reg s h p plan = .ok a)
    (digest : Vector UInt8 32) :
    admitHeader reg (setDigest s digest) h p plan =
      .ok { a with base := setBaseDigest a.base digest } := by
  obtain ⟨pl, checked, dims, caps, records, header⟩ := admitHeader_checks ok
  have planEq : a.bitzPlan = plan := by
    have valid := a.validRegistration
    unfold admitHeader at ok
    simp only [valid.1, valid.2.1, valid, ↓reduceIte, ↓reduceDIte] at ok
    cases hb : admitBase s t h.logKRam.toNat h.finalPc <;>
      simp only [hb, Except.mapError, bind, Except.bind, pure, Except.pure, throw, throwThe,
        MonadExceptOf.throw] at ok <;> repeat' first | contradiction | split at ok
    cases ok
    rfl
  subst h p plan
  have valid := a.validRegistration
  have updated := recheckBase checked digest
  have traceMask : reg.sizes.traceBits t = true := by
    simp only [dimensionsAdmitted, Bool.and_eq_true] at dims
    exact dims.1.1.1.1.1
  have ram : Verifier.Decode.RamExponentAdmitted a.header.logKRam.toNat := by
    rw [← (admitBase_checks checked).1.2.2.1]
    exact a.base.layout.1.ram
  let b := setBaseDigest a.base digest
  have dims' : dimensionsAdmitted reg b.statement a.header = true := dims
  have caps' : statementCapsAdmitted reg b.statement = true := caps
  have placed : PlacementAdmitted reg a.header b.logKBytecode a.placement := a.placementValid
  have geometry : GeometryAdmitted reg a.header b.logKBytecode a.placement := a.geometry
  dsimp only [b] at dims' caps' placed geometry
  simp [admitHeader, traceMask, ram, valid.1, valid.2.1, valid, updated, records,
    show (setBaseDigest a.base digest).traceExponent = t from a.traceExponent, dims', caps', a.bitzPlanValid, placed,
    geometry, Except.mapError, bind, Except.bind, pure, Except.pure]

private def withDigest (a : Admission shape) (digest : Vector UInt8 32) : Admission shape :=
  ⟨a.finalPc, { a.result with base := setBaseDigest a.result.base digest },
    recheckHeader a.accepted digest⟩

/-- The ideal protocol still requires the model digest. Recompute it from the same
source. Header admission depends on the program data and ignores this digest field. -/
def modelAdmission (a : Admission shape) (text : Listing) : Admission shape :=
  let bytes := a.result.base.statement.program.publicPreimage (source text)
  withDigest a ⟨(sha3Digest256 bytes).data, sha3Digest256_size bytes⟩

/-- Only the internal digest changes. No equality between the two hash domains
is assumed or needed. -/
theorem passes_model (a : Admission shape) (h : passesEpochOne a text = true) :
    passes (modelAdmission a text) text = true := by
  obtain ⟨size, unique, src, _⟩ := (passesEpochOne_iff a).mp h
  have transport (digest : Vector UInt8 32)
      (eq : digest.toArray =
        (sha3Digest256 (a.result.base.statement.program.publicPreimage (source text))).data) :
      passes (withDigest a digest) text = true := by
    refine (passes_iff _).mpr ⟨size, unique, ?_, eq⟩
    exact ⟨src.lowers, src.listed, src.decodes⟩
  unfold modelAdmission
  exact transport _ rfl

/-- Specialize the existing interactive model to the program checked on the wire. -/
def ofEpochOneCheck (a : Admission shape) (text : Listing) (h : passesEpochOne a text = true) :
    Instance shape :=
  ofCheck (modelAdmission a text) text (passes_model a h)

/-- Restoring the checked wire digest recovers the entire original statement. -/
theorem ofEpochOneCheck_statement (a : Admission shape) (h : passesEpochOne a text = true) :
    setDigest (ofEpochOneCheck a text h).statement a.result.base.statement.program.digest =
      a.result.base.statement := by
  simp only [ofEpochOneCheck, ofCheck, modelAdmission, withDigest, setBaseDigest, setDigest]

open private fence fenceBytes from BinaryJoltQed.Spec.Program.Check

set_option maxHeartbeats 4000000 in
private def maskThreeFence (digest : Vector UInt8 32) : ConfiguredProgram .rv64imZicclsm :=
  program (r := fence) (text := [(0x80000000, .fence)]) digest (by decide +kernel)

-- keep: (b) The mask-3 FENCE vector accepts the v1 configured digest and rejects v2.
#guard
  let wire := maskThreeFence ⟨#[219, 150, 149, 7, 235, 50, 25, 33, 185, 232, 156, 205, 78,
    218, 128, 202, 211, 123, 237, 248, 176, 210, 6, 156, 55, 121, 111, 148, 123, 156, 69, 120], rfl⟩
  let old := maskThreeFence ⟨#[189, 184, 88, 204, 188, 87, 170, 148, 184, 55, 139, 209, 115,
    29, 253, 65, 210, 197, 135, 244, 182, 142, 120, 21, 254, 8, 61, 238, 53, 210, 131, 59], rfl⟩
  let text : Listing := [(0x80000000, .fence)]
  checkEpochOne 1 wire text fenceBytes && !checkEpochOne 1 old text fenceBytes

end BinaryJoltQed.Spec.ProgramCheck

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec Ledger
open Spec.ProgramCheck

variable {shape : Shape} (a : ProgramCheck.Admission shape) (text : Listing)

/-- For mask 3, every honest witness for the checked program succeeds
with zero completeness error under any stateful challenge oracle. -/
theorem binaryJolt_complete_of_check (mask : shape.configuration.mask = 3)
    (h : passesEpochOne a text = true)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltSpec shape mask))) :
    (binaryJoltReduction shape mask).completeness oracle
      {input | input.1.1 = ofEpochOneCheck a text h ∧ Nonempty (HonestProverInput input.1.1 input.2)}
      Set.univ 0 := by
  intro stmt wit honest
  exact binaryJolt_complete shape mask oracle stmt wit honest.2

/-- For mask 3, the verifier specialized to the checked instance extracts
a halting Sail run under the published prime count bound. -/
theorem binaryJolt_rbrKnowledgeSound_of_check (mask : shape.configuration.mask = 3)
    (h : passesEpochOne a text = true) (primeCount : Integer.PublishedPrimeCountBound) :
    let inst := ofEpochOneCheck a text h
    letI := binaryJoltUniform shape mask
    (binaryJoltVerifierAt shape mask inst).rbrKnowledgeSoundness
      (fun _ => HaltingSailRun inst) (fun _ _ _ (_ : Unit) => True)
      (binaryJoltNodeError shape mask) := by
  intro inst
  have sound := binaryJolt_rbrKnowledgeSound primeCount shape mask
  unfold BinaryJoltRbrKnowledgeSoundAt at sound
  exact Choreo.rbrKnowledgeSoundnessUsing_comap (binaryJolt shape mask)
    (fun _ : Unit => inst) sound

/-- For mask 3, every path at the checked instance has the original
ledger bound. The challenge prices depend only on the admitted shape. -/
theorem binaryJolt_pathError_le_of_check (mask : shape.configuration.mask = 3)
    (_h : passesEpochOne a text = true) (path : Path (binaryJoltSpec shape mask)) :
    ∑ node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path,
      binaryJoltNodeError shape mask node ≤ binaryJoltError shape :=
  binaryJolt_pathError_le shape mask path

namespace Configured

/-- For every configuration in scope, every honest witness for the checked program succeeds
with zero completeness error under any stateful challenge oracle. -/
theorem binaryJolt_complete_of_check (scope : shape.configuration.InScope = true)
    (h : passesEpochOne a text = true)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltSpec shape scope))) :
    (binaryJoltReduction shape scope).completeness oracle
      {input | input.1.1 = ofEpochOneCheck a text h ∧ Nonempty (HonestProverInput input.1.1 input.2)}
      Set.univ 0 := by
  intro stmt wit honest
  exact binaryJolt_complete shape scope oracle stmt wit honest.2

/-- For every configuration in scope, the verifier specialized to the checked instance extracts
a halting Sail run under the published prime count bound. -/
theorem binaryJolt_rbrKnowledgeSound_of_check (scope : shape.configuration.InScope = true)
    (h : passesEpochOne a text = true) (primeCount : Integer.PublishedPrimeCountBound) :
    let inst := ofEpochOneCheck a text h
    letI := binaryJoltUniform shape scope
    (binaryJoltVerifierAt shape scope inst).rbrKnowledgeSoundness
      (fun _ => HaltingSailRun inst) (fun _ _ _ (_ : Unit) => True)
      (binaryJoltNodeError shape scope) := by
  intro inst
  have sound := binaryJolt_rbrKnowledgeSound primeCount shape scope
  unfold BinaryJoltRbrKnowledgeSoundAt at sound
  exact Choreo.rbrKnowledgeSoundnessUsing_comap (binaryJolt shape scope)
    (fun _ : Unit => inst) sound

/-- For every configuration in scope, every path at the checked instance has the original
ledger bound. The challenge prices depend only on the admitted shape. -/
theorem binaryJolt_pathError_le_of_check (scope : shape.configuration.InScope = true)
    (_h : passesEpochOne a text = true) (path : Path (binaryJoltSpec shape scope)) :
    ∑ node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path,
      binaryJoltNodeError shape scope node ≤ binaryJoltError shape :=
  binaryJolt_pathError_le shape scope path

end Configured

end BinaryJoltQed.Piop.Composition
