import BinaryJoltQed.Spec.Defs.Program.Metadata
import BinaryJoltQed.Spec.Full.Defs.Placement

/-!
# The index of a full statement

A `FullShape` fixes everything the verifier knows before it reads the proof body. It holds the
admitted registration, the trace, RAM and program-table exponents and the declared record
capacities. It also holds the placement and joint plan they determine, the program index and the
advice region. The program index is public or a validated committed key, and the key must fit the
shape. The joint plan's admission states the level chain, the prime source and the catalogue sums
that the BitZ planner fixes.

## Main definitions

* `KeyFamily`, `ValidMetadata`: the validated metadata of a committed key.
* `ProgramIndex`, `ProgramIndex.Admitted`: the program and the registration's checks on it.
* `AdviceShape`, `AdvicePolicy`, `FullShape.AdviceAdmitted`: the untrusted advice region.
* `JointPlan.Admitted`, `Mirrors.jointPlan`: the BitZ plan and its rebinding to the M pointer.
* `Registration.geometryAdmitted`: the native and resource budget.
* `Choices`: the obligations on the geometry mirrors of later slices.
* `FullShape`, `KeyFits`, `FullShape.IndexAdmitted`: the index and its admission.
* `FullShape.IsNode`, `RequiredCounts`, `Choices.nodePlacement`: the Node row.
* `Epoch1.admitRecords`: the epoch-1 key check, per class and per family total.
-/

namespace BinaryJoltQed.Full

open Bytecode

/-! ### Committed key metadata -/

/-- The largest record exponent that a key family admits.
`crates/binary-jolt-verifier/src/key.rs::MAX_FAMILY_EXPONENT` -/
def maxFamilyExponent : ℕ := 32

/-- One family of a committed key, with its largest record exponent.
`crates/binary-jolt-verifier/src/key.rs::FamilyEntry` -/
structure KeyFamily where
  /-- The family code. -/
  kind : ℕ
  /-- The largest record exponent `n_max`. -/
  nMax : ℕ
  deriving DecidableEq, Repr

/-- The key family admits a record entry: the codes match and the capacity has at most `n_max`
index bits. `crates/binary-jolt-verifier/src/key.rs::FamilyEntry::admits_record` -/
def KeyFamily.admitsRecord (family : KeyFamily) (entry : RecordEntry) : Bool :=
  family.kind == entry.type.family.code && bitWidth (entry.capacity - 1) ≤ family.nMax

/-- The validated metadata of a committed key without a continuation pad row. It extends the
shared program metadata with the checks of `ProgramMetadata::validate`.
`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata`,
`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::validate` -/
structure ValidMetadata (cfg : Configuration) extends Spec.ProgramMetadata where
  /-- The number of program rows that hold instructions. -/
  extent : UInt64
  /-- The RAM word index of the first image word. -/
  imageStart : UInt64
  /-- The image exponent `m`. -/
  logImageWords : ℕ
  /-- The family entries. -/
  families : List KeyFamily
  /-- The families are the catalogue rows of the configuration, in order.
  `crates/binary-jolt-verifier/src/key.rs::FamilyEntry::check` -/
  familiesExact : families.map KeyFamily.kind = familyCodes cfg
  /-- Every family bound is at most `maxFamilyExponent`. -/
  familiesBounded : ∀ family ∈ families, family.nMax ≤ maxFamilyExponent
  /-- The first program row has an aligned PC.
  `crates/binary-jolt-arith/src/bytecode/table.rs::Bytecode::check_aperture` -/
  pcAligned : pcBase.toNat % 4 = 0
  /-- The instructions fit the program table. An empty program is allowed. -/
  extentFits : extent.toNat ≤ 2 ^ logKBytecode
  /-- The PCs of the program table do not wrap. -/
  noWrap : pcBase.toNat + 4 * 2 ^ logKBytecode ≤ 2 ^ 64
  /-- The bytecode face of the static table fits: `1 + logKBytecode ≤ maxStaticLogRows`. The static
  row exponent is `1 + max(logKBytecode, logImageWords - 2)`, and `imageRange` bounds the image
  face. `crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::configured` -/
  staticFits : logKBytecode + 1 ≤ maxStaticLogRows
  /-- The image exponent is in range.
  `crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::check_image_words` -/
  imageRange : minLogImageWords ≤ logImageWords ∧ logImageWords ≤ maxLogImageWords

/-- The row exponent of the static table: one face bit over the longer face.
`crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::log_rows` -/
def ValidMetadata.staticRowBits {cfg : Configuration} (key : ValidMetadata cfg) : ℕ :=
  1 + max key.logKBytecode (key.logImageWords - minLogImageWords)

/-! ### The program index -/

/-- Whether the program is public or a committed key.
`crates/binary-jolt-verifier/src/program.rs::Program` -/
inductive ProgramIndex (cfg : Configuration)
  /-- The verifier holds the decoded program rows. -/
  | publicProgram
  /-- The verifier holds a committed key with this metadata. -/
  | committed (key : ValidMetadata cfg)

/-- The program mode of an index.
`crates/binary-jolt-verifier/src/program.rs::Program::mode` -/
def ProgramIndex.mode {cfg : Configuration} : ProgramIndex cfg → ProgramMode
  | .publicProgram => .publicProgram
  | .committed _ => .committed

/-- The registration accepts the program. The parameter set is supported and the mode is the
row's mode. A committed key has its program-table, image and static-row exponents in the masks.
The configuration agrees by the type of the index.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_metadata_restrictions` -/
def ProgramIndex.Admitted (r : Registration) : ProgramIndex r.configuration → Prop
  | .publicProgram =>
    r.supportedSet = true ∧
      r.programMode = .publicProgram
  | .committed key =>
    r.supportedSet = true ∧
      r.programMode = .committed ∧
      maskContains r.sizes.bytecodeBits key.logKBytecode = true ∧
      maskContains r.sizes.imageBits key.logImageWords = true ∧
      maskContains r.sizes.staticRowBits key.staticRowBits = true

/-! ### Untrusted advice -/

/-- The untrusted advice region of one execution, with the checks of `AdviceRegion::new`. The
statement's memory layout gives the start and the capacity.
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion`,
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion::new` -/
structure AdviceShape where
  /-- The remapped RAM word address of the region. -/
  startWord : UInt64
  /-- The capacity of the region in bytes. -/
  capacityBytes : UInt64
  /-- The length of the advice in bytes. -/
  byteLength : UInt64
  /-- The advice is not empty. -/
  nonempty : 0 < byteLength.toNat
  /-- The advice fits the region. -/
  within : byteLength.toNat ≤ capacityBytes.toNat
  /-- The capacity is a power of two of at least one word.
  `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion::aligned_capacity_words` -/
  capacityPow2 : 8 ≤ capacityBytes.toNat ∧ isPow2 capacityBytes.toNat = true
  /-- The region starts at a multiple of its word capacity. -/
  startAligned : startWord.toNat % (capacityBytes.toNat / 8) = 0
  /-- The opened table has at most `2^maxAdviceLogWords` words. -/
  logWordsBounded :
    max minAdviceLogWords (clog2 ((byteLength.toNat + 7) / 8)) ≤ maxAdviceLogWords

/-- The word exponent `w = max(5, ⌈log₂ ⌈L/8⌉⌉)` of the opened advice table. -/
def AdviceShape.logWords (advice : AdviceShape) : ℕ :=
  max minAdviceLogWords (clog2 ((advice.byteLength.toNat + 7) / 8))

/-- The caller's advice policy.
`crates/binary-jolt-verifier/src/advice/mod.rs::AdvicePolicy` -/
inductive AdvicePolicy
  /-- The proof must carry no advice. -/
  | forbid
  /-- The proof must carry advice. -/
  | require
  /-- The proof may carry advice. -/
  | permit
  deriving DecidableEq, Repr

/-- The policy accepts the presence or absence of advice.
`crates/binary-jolt-verifier/src/advice/mod.rs::AdvicePolicy::check` -/
def AdvicePolicy.accepts (policy : AdvicePolicy) (present : Bool) : Bool :=
  match policy, present with
  | .forbid, true => false
  | .require, false => false
  | _, _ => true

/-! ### Admission of the joint plan -/

/-- The plan has more than one exponent level. Such a plan has an auxiliary oracle. -/
def JointPlan.multilevel (plan : JointPlan) : Bool :=
  1 < plan.levels.length

/-- The record exponent of a shared-record layout.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan::shared_log_records` -/
def JointPlan.sharedLogRecords (plan : JointPlan) : Option ℕ :=
  plan.sharedWidth.map fun _ => plan.logRecords

/-- A shared-record layout covers exactly the reserved M records: their sum is positive and has
record exponent `⌈log₂ R⌉`. The header passes its capacities here, not its record counts.
`crates/binary-jolt-verifier/src/admission/descriptor/joint.rs::BigintHeader::check_shared_layout` -/
def JointPlan.sharedLayoutAdmitted (plan : JointPlan) (entries : RecordEntries) : Bool :=
  match plan.sharedLogRecords with
  | none => true
  | some logRecords =>
    let total := integerReserved entries
    0 < total && bitWidth (total - 1) == logRecords

/-- `P1_LOG_N_LIMIT`, the largest bit-cube exponent of the version.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::P1_LOG_N_LIMIT` -/
def bitzLogNMax : ℕ := 36

/-- `R_LOG_LIMIT`, the version's largest row exponent.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::DEFAULT` -/
def bitzRLogCap : ℕ := 12

/-- The largest row exponent that the schedule search tries for a bit cube of `2^logN` bits. The
Xbigint version keeps the version cap. The others use the tier 9, 10 or 11 for `logN ≤ 22`, `≤ 26`
and `≤ 28`. `crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::r_log_cap_for` -/
def rLogCapFor (xbigint : Bool) (logN : ℕ) : ℕ :=
  let tier := if logN ≤ 22 then 9 else if logN ≤ 26 then 10 else if logN ≤ 28 then 11 else 12
  if xbigint || bitzRLogCap < tier then bitzRLogCap else tier

/-- The most levels of a chain from `2^n` bits.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::max_levels` -/
def maxLevels (n : ℕ) : ℕ :=
  n - 8 + 1

/-- One level is admitted under the row cap. Its row exponent is in `[1, min(cap, n)]`. A
nonterminal level needs `r ≥ 8` and `n > r`, which gives it a continuation.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level::admitted`,
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level::continuation` -/
def JointLevel.admitted (cap : ℕ) (level : JointLevel) : Bool :=
  1 ≤ level.r && level.r ≤ cap && level.r ≤ level.n &&
    (level.terminal || (8 ≤ level.r && level.r < level.n))

/-- The levels form a chain from `2^n` bits. Each level is admitted, only the last is terminal, and
a nonterminal level of `2^n` bits in `2^r` rows continues with `n - r + 7` bits.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::checked_levels` -/
def levelChain (cap : ℕ) : ℕ → List JointLevel → Bool
  | _, [] => true
  | n, [level] => level.n == n && level.terminal && level.admitted cap
  | n, level :: rest =>
    level.n == n && !level.terminal && level.admitted cap && levelChain cap (n - level.r + 7) rest

/-- The largest row exponent of the plan's levels. -/
def JointPlan.rMax (plan : JointPlan) : ℕ :=
  (plan.levels.map (·.r)).foldl max 0

/-- The levels form a chain from the bit cube of `2^logN` bits, with `1 ≤ logN ≤ 36`. There is at
least one level and at most `maxLevels logN`. Every row exponent is at most the search cap. A plan
of several levels has an auxiliary rate in `[1, 8]`, and only such a plan has one.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::checked_levels`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::check_schedule_exponent`,
`crates/binary-jolt-verifier/src/bitz/plan/aux.rs::choose_rate` -/
def JointPlan.levelsAdmitted (plan : JointPlan) (xbigint : Bool) : Bool :=
  0 < plan.logN && plan.logN ≤ bitzLogNMax && !plan.levels.isEmpty &&
    plan.levels.length ≤ maxLevels plan.logN &&
    levelChain bitzRLogCap plan.logN plan.levels &&
    plan.rMax ≤ rLogCapFor xbigint plan.logN &&
    match plan.auxiliaryRate with
    | some rate => plan.multilevel && 1 ≤ rate && rate ≤ 8
    | none => !plan.multilevel

/-- The published fixed primes `k · 2^64 + 1` for row exponents 1 to 12, with their Proth
witnesses. `crates/binary-jolt-verifier/src/bitz/plan/tables.rs::PROTH_PRIMES` -/
def prothPrimes : List (ℕ × ℕ) :=
  [(9223372036854775806, 5),
    (4611686018427387766, 3),
    (2305843009213693950, 17),
    (1152921504606846975, 19),
    (576460752303423477, 5),
    (288230376151711728, 11),
    (144115188075855828, 7),
    (72057594037927920, 7),
    (36028797018963946, 3),
    (18014398509481932, 5),
    (9007199254740741, 5),
    (4503599627370405, 7)]

/-- The fixed prime `q0(r)` of row exponent `r` with its witness, `none` outside `[1, 12]`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::ProthPrime::q0` -/
def fixedPrime (r : ℕ) : Option (ℕ × ℕ) := do
  guard (1 ≤ r)
  let (k, witness) ← prothPrimes[r - 1]?
  some (k * 2 ^ 64 + 1, witness)

/-- `BITZ_PRIME_MAX_BITS`, the largest grind of a prime-dependent site.
`crates/binary-jolt-verifier/src/grinding/policy.rs::BITZ_PRIME_MAX_BITS` -/
def bitzPrimeMaxBits : ℕ := 22

/-- The least grind `g` with `c · 2^128 ≤ q · 2^g`: the exact-q grind of a site of loss `c`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::exact_q_grind` -/
def exactQGrind (c q : ℕ) : ℕ :=
  ((List.range 256).find? fun g => c * 2 ^ 128 ≤ q * 2 ^ g).getD 256

/-- The post-prime sites `(loss, count)` in transcript order: the joint draw, the outer rounds,
`λ` and the inner rounds. `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites::sites` -/
def fqSites (logRecords logN : ℕ) (guards : Bool) : List (ℕ × ℕ) :=
  [(logRecords + if guards then 1 else 0, 1), (2, logRecords), (1, 1), (2, logN)]

/-- The source passes the prime gate at its smallest prime. The projection grind and every present
site's grind are at most `bitzPrimeMaxBits`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::admissible` -/
def PrimeSource.admissible (source : PrimeSource) (sites : List (ℕ × ℕ)) : Bool :=
  let (q, projection) : ℕ × ℕ :=
    match source with
    | .fixed _ q0 _ => (q0, 0)
    | .sampled _ _ low _ grind => (low, grind)
  projection ≤ bitzPrimeMaxBits &&
    sites.all fun site => site.2 == 0 || exactQGrind site.1 q ≤ bitzPrimeMaxBits

/-- The source is the one that `PrimeSource::choose` builds for row exponent `rMax` and defect
`D`. When `q0(rMax)` has more than `D` bits, it is that published prime and witness. Otherwise the
prime is sampled from `[low, high)` with `high = 2^(128 - rMax)`, `low = (high / 8) · eighths` and
`eighths` from 2 to 6. `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`,
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVAL_EIGHTHS` -/
def PrimeSource.admitted (source : PrimeSource) (defectBits rMax : ℕ) : Bool :=
  match fixedPrime rMax, source with
  | some (q0, witness), .fixed r q w =>
    r == rMax && q == q0 && w == witness && defectBits < Nat.log2 q0
  | some (q0, _), .sampled r eighths low high _ =>
    r == rMax && Nat.log2 q0 ≤ defectBits && [2, 3, 4, 5, 6].contains eighths &&
      high == 2 ^ (128 - rMax) && low == high / 8 * eighths
  | none, _ => false

/-- The classes with a positive capacity in dense order, the 13 M classes first. -/
def presentClassList (entries : RecordEntries) : List (Fin 23) :=
  (List.finRange 23).filter fun c => 0 < entries.capacityOf (classType c)

/-- The rectangle is a power-of-two part of the bit cube at an offset that its size divides. -/
def JointRectangle.fits (logN : ℕ) (rectangle : JointRectangle) : Bool :=
  rectangle.size == 2 ^ Nat.log2 rectangle.size && rectangle.offset % rectangle.size == 0 &&
    rectangle.offset + rectangle.size ≤ 2 ^ logN

/-- Two rectangles share no bit. -/
def JointRectangle.disjoint (rectangle other : JointRectangle) : Bool :=
  rectangle.offset + rectangle.size ≤ other.offset || other.offset + other.size ≤ rectangle.offset

/-- No two rectangles of the list share a bit. -/
def JointRectangle.pairwiseDisjoint : List JointRectangle → Bool
  | [] => true
  | rectangle :: rest => rest.all rectangle.disjoint && JointRectangle.pairwiseDisjoint rest

/-- The per-class rectangles cover the present classes in the bit cube. Each rectangle fits the
cube and belongs to a present class, and no two share a bit. Each present class has rectangles
with room for its logical bits over its capacity. The planner-mirror work proves that the
rectangles are those of `SlotSpans::new`. `crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Layout::new` -/
def JointPlan.rectanglesAdmitted (plan : JointPlan) (entries : RecordEntries) : Bool :=
  let present := presentClassList entries
  let rectangles := plan.rectangles
  rectangles.all (fun rectangle =>
      rectangle.fits plan.logN && present.contains rectangle.«class») &&
    JointRectangle.pairwiseDisjoint rectangles &&
    present.all fun c =>
      entries.capacityOf (classType c) * (classDescriptor c).logicalBits ≤
        ((rectangles.filter (·.«class» == c)).map (·.size)).sum

/-- The shared-record layout of the M classes has no rectangles and a record exponent of at most
28. Its cube exponent is `logN = logRecords + ⌈log₂ w⌉`, for the widest logical width `w` of a
present class.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
def JointPlan.sharedAdmitted (plan : JointPlan) (entries : RecordEntries) (width : ℕ) : Bool :=
  let widest := ((presentClassList entries).map fun c => (classDescriptor c).logicalBits).foldl max 0
  plan.rectangles.isEmpty && plan.logRecords ≤ 28 && width == clog2 widest &&
    plan.logN == plan.logRecords + width && bigintReserved entries == 0

/-- The plan agrees with the capacities. A plan is present exactly when some M or Xbigint class
has a positive capacity, under every configuration. `Mirrors.plan` selects one.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_present`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
structure JointPlan.Admitted (cfg : Configuration) (entries : RecordEntries)
    (plan : Option JointPlan) : Prop where
  /-- A plan is present exactly when some M or Xbigint class has a positive capacity. -/
  presence : plan.isSome ↔ 0 < integerReserved entries + bigintReserved entries
  /-- The record exponent is that of the reserved records. -/
  logRecords : ∀ selected ∈ plan,
    selected.logRecords = clog2 (integerReserved entries + bigintReserved entries)
  /-- The defect is the largest catalogue defect of a present class. -/
  defectBits : ∀ selected ∈ plan, selected.defectBits =
    ((presentClassList entries).map fun c => (classDescriptor c).defectBits).foldl max 0
  /-- The rows over `F_q` are the sum of the catalogue rows of the present classes. -/
  fqRows : ∀ selected ∈ plan,
    selected.fqRows = ((presentClassList entries).map fun c => (classDescriptor c).fqRows).sum
  /-- The joint draw carries guards exactly when the rows over `F_q` outnumber the classes. -/
  guards : ∀ selected ∈ plan, selected.guards = decide (presentClasses entries < selected.fqRows)
  /-- The levels form an admitted chain from the bit cube. -/
  levels : ∀ selected ∈ plan, selected.levelsAdmitted cfg.xbigint = true
  /-- The prime source is the one that the planner builds for the largest row exponent, and it
  passes the prime gate. -/
  prime : ∀ selected ∈ plan, selected.prime.admitted selected.defectBits selected.rMax = true ∧
    selected.prime.admissible (fqSites selected.logRecords selected.logN selected.guards) = true
  /-- A per-class layout covers the present classes. A shared layout has its fixed shape. -/
  layout : ∀ selected ∈ plan,
    match selected.sharedWidth with
    | none => selected.rectanglesAdmitted entries = true
    | some width => selected.sharedAdmitted entries width = true
  /-- A shared-record layout covers the reserved M records. -/
  shared : ∀ selected ∈ plan, selected.sharedLayoutAdmitted entries = true
  /-- Only a configuration without Xbigint falls back to the shared layout. -/
  sharedWithoutBigint : ∀ selected ∈ plan, selected.sharedWidth.isSome → cfg.xbigint = false

/-- The committed advice and pointer bits over the reserved records. An M record adds its advice
bits and the indicator columns of the M pointer `widths`. An Xbigint record uses the call pointer.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan::with_admitted_pointer` -/
def committedBitsOf (mirrors : Mirrors) (logT : ℕ) (entries : RecordEntries) (widths : List ℕ) :
    ℕ :=
  ((List.finRange 13).map fun opcode =>
      entries.capacityOf (.m opcode) *
        ((mDescriptor opcode).adviceBits + pointerCommittedBits widths)).sum +
    ((List.finRange 10).map fun flavour =>
      entries.capacityOf (.bigint flavour) *
        ((bigintDescriptor flavour).adviceBits +
          pointerCommittedBits (mirrors.bigintPointerWidths logT))).sum

/-- The plan with the admitted M pointer of digit widths `widths`. The pointer chunks become the
digit count, and the committed bits are recomputed.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan::with_admitted_pointer` -/
def JointPlan.rebind (plan : JointPlan) (mirrors : Mirrors) (logT : ℕ) (entries : RecordEntries)
    (widths : List ℕ) : JointPlan :=
  { plan with
    pointerChunks := some widths.length
    committedBits := committedBitsOf mirrors logT entries widths }

/-- The plan that the verifier uses: the selected plan, rebound to the M pointer of the placement
when it has one. `crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::bigint_shape` -/
def Mirrors.jointPlan (mirrors : Mirrors) (cfg : Configuration) (logT : ℕ)
    (entries : RecordEntries) (placement : Placement) : Option (Option JointPlan) :=
  (mirrors.plan cfg logT entries).map fun plan =>
    plan.map fun selected =>
      match placement.integerPointer with
      | some widths => selected.rebind mirrors logT entries widths
      | none => selected

/-! ### Admission of the geometry -/

/-- The resources are within the caps of the registration.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_resources` -/
def Registration.resourcesAdmitted (r : Registration) (bound : CompilationBound) : Bool :=
  bound.tiles ≤ r.caps.tiles &&
    bound.coefficientEntries ≤ r.caps.expandedCoefficients &&
    bound.pointerReadEntries ≤ r.caps.pointerReadEntries

/-- The resources are within the global compilation caps.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
def CompilationBound.staged (bound : CompilationBound) : Bool :=
  bound.tiles ≤ maxCompilationTiles &&
    bound.coefficientEntries ≤ maxCoefficientEntries &&
    bound.pointerReadEntries ≤ maxPointerReadEntries

/-- The native sheets and digits fit the native policy. The committed rows are in the mask. The
resources of the placement exist and fit the global caps and the registration's caps.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_compiled_geometry` -/
def Registration.geometryAdmitted (r : Registration) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (placement : Placement) : Bool :=
  let native := r.nativePolicy
  let widths := placement.widths logKBytecode logKRam
  2 ^ placement.native.logSheets logKBytecode logKRam ≤ native.nativeSheetsMax &&
    [widths.bytecode, widths.ram].all (fun digits =>
      digits.length ≤ native.digitCountMax && digits.all (· ≤ native.digitWidthMax)) &&
    maskContains r.sizes.committedRowBits (placement.logRows logT) &&
    match placement.bound r.configuration logT logKRam logKBytecode entries with
    | some bound => bound.staged && r.resourcesAdmitted bound
    | none => false

/-! ### Obligations on the mirrors -/

/-- The geometry mirrors of the verifier with the obligations that the mirror work must prove. Each
field after the mirrors is a named obligation. The work on the mirror that its docstring names
proves it together with the claim that the mirror matches Rust.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor` -/
structure Choices extends Mirrors where
  /-- Placement mirror: the allocator returns one rectangle of each segment's size, in segment order.
  The rectangles fit the committed table, share no cell and avoid the native columns of one sheet. The
  committed sheets hold the native sheets.
  `crates/binary-jolt-arith/src/family/segments.rs::Placement::allocate` -/
  allocateValid : ∀ cfg native logKBytecode logKRam logT segments logSheets rects,
    toMirrors.allocate cfg native logKBytecode logKRam logT segments = some (logSheets, rects) →
      rects.map Rect.logCells = segments ∧
        native.logSheets logKBytecode logKRam ≤ logSheets ∧
        Rect.validSet (logT + logSheets) rects = true ∧
        (native.logSheets logKBytecode logKRam = 0 →
          rects.all (Rect.avoidsNative logT (native.usedColumns logKBytecode logKRam)) = true)
  /-- Placement mirror: without segments the allocator keeps the native sheets when they fit the rows.
  `crates/binary-jolt-arith/src/family/segments.rs::Site::new` -/
  allocateEmpty : ∀ cfg native logKBytecode logKRam logT,
    logT + native.logSheets logKBytecode logKRam ≤ maxLogRows →
      toMirrors.allocate cfg native logKBytecode logKRam logT [] =
        some (native.logSheets logKBytecode logKRam, [])
  /-- Placement mirror: the Xbigint call pointer is a balanced record pointer over each admitted trace.
  `crates/binary-jolt-verifier/src/bitz/bigint/pointer.rs::BigintPointer::geometry` -/
  bigintPointerValid : ∀ logT, 0 < logT → logT ≤ logTMax →
    ∃ count, balancedPointer logT count = some (toMirrors.bigintPointerWidths logT)
  /-- Placement mirror: the integer placement of valid entries over their retained placement is a valid
  placement of their capacities. It keeps the searched layout and the binary pointer of the base.
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
  placeIntegersAdmitted : ∀ cfg logT logKRam logKBytecode entries base placement,
    entries.valid = true →
      toMirrors.placeRetained cfg logT logKRam logKBytecode entries.reserved = some base →
      toMirrors.placeIntegers cfg logT logKRam logKBytecode entries.reserved base = some placement →
        Placement.Admitted toMirrors logT logKRam logKBytecode entries placement ∧
          placement.searched = base.searched ∧
          placement.pointerDigits = base.pointerDigits
  /-- Placement mirror: on a header without records and an admitted trace, the integer placement keeps
  the empty placement. `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::place` -/
  placeIntegersEmpty : ∀ cfg logT logKRam logKBytecode base, 0 < logT → logT ≤ logTMax →
    toMirrors.placeEmpty cfg logT logKRam logKBytecode = some base →
      toMirrors.placeIntegers cfg logT logKRam logKBytecode [] base = some base
  /-- Planner mirror: the plan of valid, enabled entries agrees with their capacities. The same work
  also proves what this predicate leaves open. That is the exact rectangles of `SlotSpans::new` and
  the schedule of least score. It also covers the sampling interval and projection grind of least
  expected work. `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_bigint_with_frontier`,
  `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`,
  `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan` -/
  planAdmitted : ∀ cfg logT entries plan,
    entries.valid = true → entries.enabled cfg = true →
      toMirrors.plan cfg logT entries.reserved = some plan → JointPlan.Admitted cfg entries plan
  /-- Planner mirror: the planner accepts a header without records and selects no plan.
  `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_present` -/
  planEmpty : ∀ cfg logT, 0 < logT → logT ≤ logTMax → toMirrors.plan cfg logT [] = some none

/-! ### The full shape -/

/-- The index of every full statement: the facts the verifier fixes before it reads the proof body.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::NativeExecutionHeader` -/
structure FullShape where
  /-- The admitted registration. -/
  registration : Registration
  /-- The trace exponent. -/
  logT : ℕ
  /-- The RAM word-address exponent. -/
  logKRam : UInt8
  /-- The program-table exponent. -/
  logKBytecode : ℕ
  /-- The declared record capacities and record counts. -/
  records : RecordEntries
  /-- The committed placement. -/
  placement : Placement
  /-- The joint plan of the M and Xbigint classes, `none` when no class has records. -/
  plan : Option JointPlan
  /-- The program index. -/
  program : ProgramIndex registration.configuration
  /-- The untrusted advice region, `none` without advice. -/
  advice : Option AdviceShape

/-- The configuration of a shape. -/
abbrev FullShape.configuration (shape : FullShape) : Configuration :=
  shape.registration.configuration

/-- The index of a RAM word. -/
abbrev FullShape.RamIndex (shape : FullShape) :=
  Fin (2 ^ shape.logKRam.toNat)

/-- The checks that relate a committed key to the shape. The program-table exponents agree, the
image fits RAM and the instructions fit the program table. The key's lowest address is aligned and
its RAM aperture fits 64 bits. A key family admits every record entry. These are index checks on
the key. The checks of a public program's memory layout are instance checks.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_context`,
`crates/binary-jolt-verifier/src/statement.rs::check_layout`,
`crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::admit_fields` -/
structure KeyFits {cfg : Configuration} (key : ValidMetadata cfg) (shape : FullShape) : Prop where
  /-- The key and the shape have the same program-table exponent. -/
  rows : key.logKBytecode = shape.logKBytecode
  /-- The image exponent is at most the RAM exponent. -/
  image : key.logImageWords ≤ shape.logKRam.toNat
  /-- The instructions fit the program table of the shape. -/
  extent : key.extent.toNat ≤ 2 ^ shape.logKBytecode
  /-- The lowest RAM address is a multiple of the word size. -/
  aligned : key.lowestAddress.toNat % 8 = 0
  /-- The `2^logKRam` words from the lowest address end at or below `2^64`. -/
  aperture : key.lowestAddress.toNat + 8 * 2 ^ shape.logKRam.toNat ≤ 2 ^ 64
  /-- Some key family admits each record entry. -/
  families :
    ∀ entry ∈ shape.records, ∃ family ∈ key.families, family.admitsRecord entry = true

/-- The advice region agrees with the registration. Advice needs a committed key on a row that
supports single advice, and the region fits the advice cap. An advised row requires advice.
`crates/binary-jolt-verifier/src/advice/mod.rs::scoped_row_for_entry`,
`crates/binary-jolt-verifier/src/advice/mod.rs::VerifierPreprocessing::check_advice_profile`,
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::RegistrationDescriptor::validate_statement_caps` -/
def FullShape.AdviceAdmitted (shape : FullShape) : Prop :=
  match shape.advice with
  | some advice =>
    shape.program.mode = .committed ∧
      shape.registration.supportsSingleAdvice = true ∧
      advice.capacityBytes.toNat ≤ shape.registration.statementCaps.adviceBytesMax
  | none => shape.registration.requiresAdvice = false

/-- The M record counts and trace exponents that host replay observed for a Node proof.
`crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::with_required_scoped_node_counts` -/
structure RequiredCounts where
  /-- The record count of each M class in `MOpcode` order. -/
  counts : Fin 13 → ℕ
  /-- The mask of allowed trace exponents. -/
  exponents : ℕ

/-- The shape passes every check the verifier makes before it reads the proof body, under the
canonical `choices` and an optional bound replay `required`.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::admit_fields`,
`crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::check_bigint_single` -/
structure FullShape.IndexAdmitted (choices : Choices) (required : Option RequiredCounts)
    (shape : FullShape) : Prop where
  /-- The registration is valid. -/
  registration : shape.registration.Valid
  /-- The trace, RAM and program-table exponents are in the masks. -/
  dimensions : shape.registration.dimensionsAdmitted shape.logT shape.logKRam.toNat
    shape.logKBytecode = true
  /-- The record entries are well formed and enabled by the configuration. -/
  records : shape.records.valid = true ∧ shape.records.enabled shape.configuration = true
  /-- The RAM exponent is at least `minLogRam`, and both exponents pass the exponent checks of
  `Layout::check_domain`. `crates/binary-jolt-verifier/src/statement.rs::check_layout` -/
  layout : minLogRam ≤ shape.logKRam.toNat ∧
    layoutExponentsAdmitted shape.logKBytecode shape.logKRam.toNat = true
  /-- The capacities fit their domains, the trace and the integer budgets. -/
  capacities : shape.registration.capacitiesAdmitted shape.logT shape.records = true
  /-- The placement is a valid placement of the capacities. -/
  placement : Placement.Admitted choices.toMirrors shape.logT shape.logKRam.toNat
    shape.logKBytecode shape.records shape.placement
  /-- The native layout, the committed rows and the resources fit the registration. -/
  geometry : shape.registration.geometryAdmitted shape.logT shape.logKRam.toNat
    shape.logKBytecode shape.records shape.placement = true
  /-- The placement is the one that Rust selects for the capacity header. -/
  placementChosen : choices.choosePlacement shape.configuration shape.logT shape.logKRam.toNat
    shape.logKBytecode shape.records.reserved = some shape.placement
  /-- The joint plan agrees with the capacities. -/
  plan : JointPlan.Admitted shape.configuration shape.records shape.plan
  /-- The committed bits of the plan count every reserved record with the M pointer of the
  placement and the Xbigint call pointer. -/
  committedBits : ∀ selected ∈ shape.plan, selected.committedBits =
    committedBitsOf choices.toMirrors shape.logT shape.records
      (shape.placement.integerPointer.getD [])
  /-- The pointer chunks of the plan count the digits of the M pointer of the placement. Without
  an M pointer, only Xbigint classes are present, and they count the Xbigint call pointer.
  `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::pointers`,
  `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan::with_admitted_pointer` -/
  pointerChunks : ∀ selected ∈ shape.plan, selected.pointerChunks =
    some (shape.placement.integerPointer.getD (choices.bigintPointerWidths shape.logT)).length
  /-- The joint plan is the one that Rust selects for the capacity header, rebound to the M
  pointer of the placement. -/
  planChosen : choices.jointPlan shape.configuration shape.logT shape.records.reserved
    shape.placement = some shape.plan
  /-- The registration accepts the program. -/
  program : ProgramIndex.Admitted shape.registration shape.program
  /-- A committed key fits the shape. -/
  key : ∀ key, shape.program = .committed key → KeyFits key shape
  /-- The advice region agrees with the registration. -/
  advice : shape.AdviceAdmitted
  /-- An `AdvisedSingle` proof carries advice and has no Xbigint record in use. Rust also rejects
  a continuation, which the model omits because it has no continuations. -/
  node : shape.registration.isAdvisedSingle = true →
    shape.advice.isSome ∧ ∀ flavour : Fin 10, shape.records.liveCount (.bigint flavour) = 0
  /-- On an `AdvisedSingle` row, a bound replay fixes the M record counts and the trace exponent. -/
  replay : shape.registration.isAdvisedSingle = true → ∀ expected ∈ required,
    (∀ opcode : Fin 13, shape.records.liveCount (.m opcode) = expected.counts opcode) ∧
      maskContains expected.exponents shape.logT = true

/-! ### The Node row -/

/-- The shape is on the Node row: mask 63, a committed program, the route `AdvisedSingle` and
SHA3-256. `crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node_fields` -/
def FullShape.IsNode (shape : FullShape) : Prop :=
  shape.registration = nodeFields

/-- The trace exponent of the canonical empty Node header. -/
def nodeLogT : ℕ := 10

/-- The RAM exponent of the canonical empty Node header. -/
def nodeLogKRam : ℕ := 20

/-- The program-table exponent of the canonical empty Node header. -/
def nodeLogKBytecode : ℕ := 10

/-- The placement that the mirrors select for the canonical empty Node header: no records at
`logT = 10`, `logKRam = 20` and `logKBytecode = 10`.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node_fields` -/
def Choices.nodePlacement (choices : Choices) : Option Placement :=
  choices.choosePlacement nodeFields.configuration nodeLogT nodeLogKRam nodeLogKBytecode []

end BinaryJoltQed.Full

/-! ### Epoch-1 key families -/

namespace BinaryJoltQed.Full.Epoch1

/-- The catalogue row of a family code, `none` for a code outside the model's rows.
`crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind::from_code` -/
def familyOfCode (code : ℕ) : Option FamilyKind :=
  FamilyKind.all.find? (·.code == code)

/-- The binary and crossing families, whose classes share one table and one key bound.
`crates/binary-jolt-verifier/src/key.rs::FamilyEntry::admit_records` -/
def _root_.BinaryJoltQed.Full.FamilyKind.boundsFamilyTotal : FamilyKind → Bool
  | .gfMultiply | .carrylessMultiply | .straddleLoad | .straddleStore => true
  | _ => false

/-- The key family admits one epoch-1 entry: the codes match and the class capacity has at most
`n_max` index bits. `crates/binary-jolt-verifier/src/key.rs::FamilyEntry::admits_record` -/
def admitsRecord (family : KeyFamily) (entry : RecordEntry) : Bool :=
  family.kind == entry.type.family.code && bitWidth (entry.capacity - 1) ≤ family.nMax

/-- The memory families `Rmw` and `Trap`, codes 7 and 8. Rust recognizes their codes, and the
model has no catalogue row for them. `ValidMetadata.familiesExact` excludes them from configured
keys. `crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind::from_code` -/
def memoryCode (code : ℕ) : Bool :=
  code == 7 || code == 8

/-- The key family bounds its family total. A binary or crossing family reserves one table for
all its classes, so its capacity sum must have at most `n_max` index bits. The other known
families pass, including `Rmw` and `Trap`. An unknown code fails.
`crates/binary-jolt-verifier/src/key.rs::FamilyEntry::admit_records` -/
def admitsFamilyTotal (family : KeyFamily) (entries : RecordEntries) : Bool :=
  match familyOfCode family.kind with
  | none => memoryCode family.kind
  | some kind => !kind.boundsFamilyTotal || bitWidth (familyCapacity entries kind - 1) ≤ family.nMax

/-- `FamilyEntry::admit_records`: some key family admits every entry, and every key family bounds
its family total. `crates/binary-jolt-verifier/src/key.rs::FamilyEntry::admit_records` -/
def admitRecords (families : List KeyFamily) (entries : RecordEntries) : Bool :=
  entries.all (fun entry => families.any (admitsRecord · entry)) &&
    families.all (admitsFamilyTotal · entries)

end BinaryJoltQed.Full.Epoch1
