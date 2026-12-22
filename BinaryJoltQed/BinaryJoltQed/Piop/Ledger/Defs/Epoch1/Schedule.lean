import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Front

/-!
# The epoch-1 replay schedule

This file lists, in the epoch-1 verifier's order, the absorbs, checks, draws and Sum-check
windows that one single-chunk execution reaches. Every count follows from the configuration and
the public dimensions: the native challenges and batching coefficients of each batch, the
per-round degrees, the BitZ front, the family coefficients of the cycle reduction, and the
trace opening. A draw that would draw no field element is left out, as Rust leaves out empty
phases. The prices and coordinate counts in `Piop/Ledger/Defs/Epoch1/Prices.lean` are read off
this list.

The scope is the M extension, the two Zicclsm crossing families, the GF product of Xgf128 and
the CL product of Zbc. Keccak and Xbigint draw nothing here. The following inputs stand in for objects
that other layers define:

* `BridgePlan` (an R1/V3 object) gives the public dimensions of a reserved M table;
* `ProductShape` (an X1 object) gives the record dimension and pointer digits of a binary
  product;
* `FamilyClaims` (an R1 object) gives the lengths of the M and straddle family claim lists of
  the cycle reduction;
* `crossingMembers` is the candidate degree table of a crossing's bytecode members (R1).

## Main definitions

* `ReplayShape`: the configuration and public dimensions of one execution.
* `ReplayShape.bytecodeChallenges`, `ReplayShape.reduceChallenges`: the native challenge counts.
* `ReplayShape.schedule`: the events of a shape in verifier order.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

open BinaryJoltQed.Spec (StraddleFamily)

/-! ### Inputs -/

/-- The public dimensions of one binary product.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
structure ProductShape where
  /-- The record dimension $m_P$: the base-2 logarithm of the family capacity, rounded up. -/
  recordBits : ℕ
  /-- The number of balanced digits of the record pointer over the cycle bits.
  `crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine` -/
  digits : ℕ

/-- The column reads of a product after the cycle stage: both products read the destination
increment for their `RdOut` source, and no other source reads a column.
`crates/binary-jolt-verifier/src/bitz/bridge/gf.rs::SOURCES`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads` -/
def ProductShape.reads (_ : ProductShape) : ℕ := 1

/-- The bytecode member of a product: one member over all $m_P$ record rounds, each of the
masked record degree $\max(d + 1, 3)$ for $d$ pointer digits.
`crates/binary-jolt-verifier/src/stages/link/binary.rs::BinaryRecordShape::degrees`,
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation::masked_degree` -/
def ProductShape.bytecodeMembers (dims : ProductShape) : List (List ℕ) :=
  [List.replicate dims.recordBits (max (dims.digits + 1) 3)]

/-- The M table of the configuration. A reserved table always runs the BitZ front. An empty
table is configured but holds no records, so the verifier only checks that it has no pointer.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
inductive MTable
  /-- The configuration has no M extension. -/
  | absent
  /-- M is configured but the execution reserves no integer records. -/
  | empty
  /-- A reserved M table with its coverage and record dimensions and its BitZ front. -/
  | reserved (bridge : BridgePlan) (front : FrontShape)

/-- **The lengths of the ordered family claims of the cycle reduction.** R1 owns the claim lists;
this structure gives the lengths of the M and straddle lists; the product lists are the products'
output claims, which the schedule derives. The verifier draws one coefficient per tensor claim and
per deferred port claim, group by group. The straddle group starts with the store's $\Delta$
claim, which the schedule adds itself.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted` -/
structure FamilyClaims where
  /-- The M claims: the pointer reads, then the arithmetic advice claims. -/
  integer : ℕ
  /-- The port straddle endpoint claims, after the store's $\Delta$ claim.
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::take_straddles` -/
  straddleEndpoints : ℕ
  /-- The deferred straddle port claims. -/
  straddleDeferred : ℕ

/-- **The configuration and public dimensions of one epoch-1 execution** that fix its schedule. -/
structure ReplayShape where
  /-- The trace exponent $t$. -/
  logT : ℕ
  /-- The RAM exponent $a$. -/
  logKRam : ℕ
  /-- The program-table exponent $b$. -/
  logKBytecode : ℕ
  /-- The chunk widths of the program and RAM addresses. -/
  widths : Protocol.Layout.ChunkWidths
  /-- Whether the configuration enables Xgf128. An occupied GF product requires it. -/
  xgf128 : Bool
  /-- Whether the configuration enables Zbc. An occupied CL product requires it. -/
  zbc : Bool
  /-- Whether the configuration enables Zicclsm. An occupied crossing family requires it. -/
  zicclsm : Bool
  /-- The M table. -/
  m : MTable
  /-- The GF product, when its family is occupied. -/
  gf : Option ProductShape
  /-- The CL product, when its family is occupied. -/
  cl : Option ProductShape
  /-- The record dimension of the straddle load family, when occupied. -/
  load : Option ℕ
  /-- The record dimension of the straddle store family, when occupied. -/
  store : Option ℕ
  /-- The base-2 logarithm of the image words of a committed program. -/
  logImageWords : ℕ
  /-- Whether the program is committed, with an image and static column points. -/
  committed : Bool
  /-- The base-2 logarithm of the trace sheets. -/
  logSheets : ℕ
  /-- The base-2 logarithm of the committed sheets, at least `logSheets`. -/
  logCommittedSheets : ℕ
  /-- The lengths of the ordered family claims of the cycle reduction. -/
  families : FamilyClaims

namespace ReplayShape

variable (shape : ReplayShape)

/-- The reserved M bridge, absent for an empty or missing M table. -/
def reserved : Option BridgePlan :=
  match shape.m with
  | .reserved bridge _ => some bridge
  | .absent | .empty => none

/-- The BitZ front of a reserved M table. -/
def front : Option FrontShape :=
  match shape.m with
  | .reserved _ front => some front
  | .absent | .empty => none

/-- Whether the configuration enables M, reserved or not. -/
def mConfigured : Bool :=
  match shape.m with
  | .absent => false
  | .empty | .reserved .. => true

/-- The occupied products with their shapes, GF first. -/
def products : List (Product × ProductShape) :=
  (shape.gf.map (Product.gf, ·)).toList ++ (shape.cl.map (Product.cl, ·)).toList

/-- The occupied crossing families with their record dimensions, load first.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_straddle_draws` -/
def crossings : List (StraddleFamily × ℕ) :=
  (shape.load.map (StraddleFamily.load, ·)).toList ++
    (shape.store.map (StraddleFamily.store, ·)).toList

/-- The product whose gather closes the slot inputs: the last product when no crossing
follows. -/
def finalProduct : Option Product :=
  if shape.crossings.isEmpty then shape.products.getLast?.map Prod.fst else none

/-- The crossing family whose gather closes the slot inputs: the last occupied family. -/
def finalCrossing : Option StraddleFamily :=
  shape.crossings.getLast?.map Prod.fst

/-- Whether a gather closes the slot inputs, so that the slot lanes and mix join its phase. -/
def gathered : Bool :=
  !shape.products.isEmpty || !shape.crossings.isEmpty

/-- Whether the slot stage has gathers, so that it leaves a pending cycle claim.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::claim` -/
def pending : Bool :=
  shape.reserved.isSome || shape.gathered

/-- Whether the register reads come in pairs, as an occupied GF product requires.
`crates/binary-jolt-verifier/src/grinding.rs::register_read_coefficients` -/
def pairReads : Bool :=
  shape.gf.isSome

/-- The digit widths of a product's record pointer: balanced over the $t$ cycle bits.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine` -/
def productWidths (dims : ProductShape) : List ℕ :=
  Protocol.Layout.balancedWidths shape.logT dims.digits

/-- The pointer mirror coefficients of a product's record phase: one per digit and one more per
digit wider than one bit.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::draws` -/
def productMirrors (dims : ProductShape) : ℕ := mirrorDraws (shape.productWidths dims)

/-- **The output claims of a product's record**: the pointer reads (two per digit for GF, one
for CL), the mirror reads (one per digit wider than one bit, and one more), the GF increment, and
the count.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::output_count` -/
def productOutputs (product : Product) (dims : ProductShape) : ℕ :=
  let gf := (decide (product = .gf)).toNat
  dims.digits * (1 + gf) + ((shape.productWidths dims).countP (· ≠ 1) + 1) + gf + 1

/-- The number of cycle-pointer digits $d$ of a crossing record. -/
def cycleDigits : ℕ := (Spec.straddleWidths shape.logT).length

/-- The number of base-address digits $e$ of a crossing record. -/
def baseDigits : ℕ := (Spec.straddleWidths shape.logKRam).length

/-- The cycle mirror coefficients of one crossing family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
def cycleMirrors : ℕ := mirrorDraws (Spec.straddleWidths shape.logT)

/-- The base mirror coefficients of one crossing family. -/
def baseMirrors : ℕ := mirrorDraws (Spec.straddleWidths shape.logKRam)

/-- The degree $D$ of the cycle reduction: at least 3, and one more than the number of program or
RAM chunks. -/
def reduceDegree : ℕ := Verifier.Stages.Reduce.Cycles.degreeFor shape.widths

/-- The number of address chunks wider than one bit, which need a mirror coefficient: program,
RAM and the two position chunks.
`crates/binary-jolt-arith/src/layout.rs::Layout::certified_chunks` -/
def certifiedChunks : ℕ :=
  (Protocol.Layout.constraintChunks shape.widths).countP fun chunk => chunk.2 ≠ 1

/-- **The native challenges of the bytecode batch**: 17 field-folding coefficients, then one per
present consumer (the exit port with Xgf128, the advice port with M, Zbc or Xgf128), five for the
reflected register reads of an occupied GF product, and one for the crossings.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::present`,
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv` -/
def bytecodeChallenges : ℕ :=
  17 + shape.xgf128.toNat + (shape.mConfigured || shape.zbc || shape.xgf128).toNat +
    5 * (shape.xgf128 && shape.pairReads).toNat + (!shape.crossings.isEmpty).toNat

/-- Whether the cycle stage leaves column claims for the bits reduction: a reserved M table or
a product with column reads.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def bridged : Bool :=
  shape.reserved.isSome || shape.products.any fun product => 0 < product.2.reads

/-- **The native challenges of the cycle reduction** in draw order. The five fixed bits
coefficients precede the increment link for a reserved load, the optional bridge and one
shared address for any crossings. The two RAM product coefficients and one mirror coefficient
per certified chunk follow. In this scope only the load can own the increment link, including
at record dimension zero.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def reduceChallenges : ℕ :=
  5 + shape.load.isSome.toNat + shape.bridged.toNat + (!shape.crossings.isEmpty).toNat + 2 +
    shape.certifiedChunks

/-- Whether the cycle reduction hosts the quadratic family member: some crossing, product or
reserved M table has records.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def familyReduction : Bool :=
  shape.reserved.isSome || !shape.products.isEmpty || !shape.crossings.isEmpty

/-- The family groups of the cycle reduction in kind order, each with its tensor and deferred
claim counts. The straddle group starts with the store's $\Delta$ claim.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::split_ordered`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::take_straddles` -/
def familyGroups : List (FamilyGroup × ℕ × ℕ) :=
  if !shape.familyReduction then [] else
    (shape.gf.toList.map fun dims => (.gf, shape.productOutputs .gf dims, 0)) ++
      (if shape.reserved.isSome then [(.integer, shape.families.integer, 0)] else []) ++
      (shape.cl.toList.map fun dims => (.cl, shape.productOutputs .cl dims, 0)) ++
      (if shape.crossings.isEmpty then [] else
        [(.straddle, shape.store.isSome.toNat + shape.families.straddleEndpoints,
          shape.families.straddleDeferred)])

/-- Whether the records grow beyond the trace sheets, so that the column opening runs.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def grows : Bool :=
  shape.familyReduction && decide (shape.logSheets < shape.logCommittedSheets)

/-- The number of trace columns, 256 per trace sheet. -/
def traceColumns : ℕ := 256 * 2 ^ shape.logSheets

/-- How a batch closes: under growth the cycle reduction defers its family residual to the
column opening, and every other batch checks its terminal equation.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` -/
def closure (stage : Stage) : Closure :=
  if stage = .reduction ∧ shape.grows then .deferred else .checked

/-- The terminal check of a batch under its closure and the absorb of its outputs. -/
def exit (stage : Stage) : List Event := Epoch1.exit stage (shape.closure stage)

end ReplayShape

/-! ### Draw builders -/

/-- The parts of a gather with `claims` coefficients after `head`. The closing gather also
draws the slot lane pair with the coefficients and then the slot coefficient and the one
multiplier. The ledger charges these two as a separate part.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::binary_gather`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
def gatherParts (head : List ChallengeGroup) (claims : ℕ) (closing : Bool) :
    List (List ChallengeGroup) :=
  if closing then [head ++ group (.linear (claims + 2)) 0, group (.linear 2) 0]
  else [head ++ group (.linear claims) 0]

/-- The width of a crossing family's value point: $m + 6$ for loads, $m + 7$ for stores.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::point_width` -/
def straddleValueWidth : StraddleFamily → ℕ → ℕ
  | .load, records => records + 6
  | .store, records => records + 7

/-- **Candidate degrees of a crossing family's bytecode members** with $d$ cycle digits, $e$
base digits and $m$ record bits, in Rust's member order: the link weights, the link count, the
link table, the cycle OneHot, the access, the write of a store, the bounds and the base OneHot.
This is the plan's degree table, standing in for the R1 member list.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::members`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::RELATIONS` -/
def crossingMembers (cycleDigits baseDigits : ℕ) (family : StraddleFamily) (records : ℕ) :
    List (List ℕ) :=
  let rows := fun degree : ℕ => List.replicate records degree
  let access := 2 :: rows (2 + cycleDigits + baseDigits)
  [1 :: rows (cycleDigits + 1), rows (cycleDigits + 1), rows 3, rows 3, access] ++
    (if family = .store then [access] else []) ++ [rows (2 + baseDigits), rows 3]

namespace ReplayShape

variable (shape : ReplayShape)

/-- The F2 groups: $\tau$ over $6 + t$ coordinates in relation 0 and each product's point in its
own relation.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::native` -/
def f2Groups : List ChallengeGroup :=
  group (.point (6 + shape.logT)) 0 ++
    shape.products.zipIdx.flatMap fun ((_, product), index) =>
      group (.point product.recordBits) (index + 1)

/-- The link groups: per occupied crossing family, two coefficients and the record point, in
the family's own relation. There is no binary link.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def linkGroups : List ChallengeGroup :=
  shape.crossings.zipIdx.flatMap fun ((_, records), relation) =>
    group (.linear 2) relation ++ group (.point records) relation

/-- The `RamProtect` groups with crossings: the address when the store writes, $\gamma$ and one
virtual read fold.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
def protectGroups : List ChallengeGroup :=
  ramProtectGroups shape.store.isSome shape.logKRam 1

/-- The port parameter groups: per crossing family, its cycle mirrors, the store's protection
weight, the record point, the bound and the base mirrors, in the family's own relation.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
def portGroups : List ChallengeGroup :=
  shape.crossings.zipIdx.flatMap fun ((family, records), relation) =>
    group (.linear shape.cycleMirrors) relation ++
      group (.linear (decide (family = .store)).toNat) relation ++
      group (.point records) relation ++ group (.linear 1) relation ++
      group (.linear shape.baseMirrors) relation

/-- A product's record groups: its source coefficients, its record point and its mirrors.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::gf_record_phase` -/
def recordGroups (product : Product) (dims : ProductShape) : List ChallengeGroup :=
  group (.linear product.recordCoefficients) 0 ++ group (.point dims.recordBits) 0 ++
    group (.linear (shape.productMirrors dims)) 0

/-- The members of Spartan's outer Sum-check: the sparse and auxiliary members of the front,
then each product's cubic member. -/
def outerMembers : List (List ℕ) :=
  (shape.front.map FrontShape.outerMembers).getD [] ++
    shape.products.map fun (_, dims) => List.replicate dims.recordBits 3

/-- The bytecode members: the M record member, the product members, then each crossing's
members. -/
def bytecodeMembers : List (List ℕ) :=
  shape.reserved.toList.map BridgePlan.degrees ++ shape.products.flatMap (·.2.bytecodeMembers) ++
    shape.crossings.flatMap fun (family, records) =>
      crossingMembers shape.cycleDigits shape.baseDigits family records

/-- The cycle members: the pending claim and one claim per crossing family, quadratic in each
cycle variable.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def cycleMembers : List (List ℕ) :=
  List.replicate (shape.pending.toNat + shape.crossings.length) (List.replicate shape.logT 2)

/-- The register member of the read batch with GF pair reads: $5 + t$ rounds of degree 4.
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::RegistersReadCheckingSymbolic::degree` -/
def readMembers : List (List ℕ) :=
  if shape.pairReads then [List.replicate (5 + shape.logT) 4] else []

/-! ### The schedule -/

/-- The front of the M table: the BitZ front when reserved, and the pointer check when empty.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def frontEvents : List Event :=
  match shape.m with
  | .absent => []
  | .empty => [.check .noPointer]
  | .reserved _ front => front.events

/-- Spartan's outer Sum-check: the sparse prologue of a reserved M table, F2, one native and
one hosted batching coefficient per member, $6 + t$ cubic rounds, the terminal check and the
absorbed $A_z$, $B_z$, $C_z$ with the hosted outputs.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def outerEvents : List Event :=
  (shape.front.map FrontShape.sparseEvents).getD [] ++
    draw .f2 (.phase 1) [shape.f2Groups] ++
    plainLinear (.batching .outer) (1 + shape.outerMembers.length) ++
    sumcheck ⟨.outer, .binary, 6 + shape.logT, 3, shape.outerMembers, [], []⟩ ++
    shape.exit .outer

/-- The slot inputs: the M membership point and gather coefficients, each product's gather,
then each crossing's value point, the check and absorb of its term vector, and its gather. The
closing gather carries the slot draws; without one they are plain, with one multiplier when M
gathers.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def slotInputEvents : List Event :=
  shape.reserved.toList.flatMap (fun bridge =>
      draw .membership (.phase 1) [group (.point bridge.logRecords) 0] ++
        plainLinear .gather (bridge.endpointCount + 2)) ++
    shape.products.flatMap (fun (product, dims) =>
      draw (.binaryGather product) (.phase 2)
        (gatherParts (group (.point dims.recordBits) 0) 5 (shape.finalProduct = some product))) ++
    shape.crossings.flatMap (fun (family, records) =>
      draw (.straddleValue family) (.phase 1)
          [group (.point (straddleValueWidth family records)) 0] ++
        [.check (.valueIdentity family), .absorb (.straddleTerms family)] ++
        draw (.straddleGather family) (.phase 1)
          (gatherParts [] 3 (shape.finalCrossing = some family))) ++
    (if shape.gathered then [] else
      plainLinear .slotLanes 2 ++ plainLinear .slotMix (1 + shape.reserved.isSome.toNat))

/-- The slot stage: its inputs, 17 quadratic rounds, the terminal check and the absorbed output
values. With gathers, the
first six rounds carry the gather prefix and are followed by the native exit and, with
crossings, the memory exit.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::reduce_prefix` -/
def slotEvents : List Event :=
  let exits : List Absorb := .slotExit :: if shape.crossings.isEmpty then [] else [.slotMemory]
  shape.slotInputEvents ++
    sumcheck ⟨.slots, .binary, 17, 2, [], if shape.pending then List.replicate 6 2 else [],
      if shape.pending then [(6, exits)] else []⟩ ++
    shape.exit .slots

/-- The cycle stage: the link phase, the crossing inputs, five native and one hosted batching
coefficient per member, $t$ rounds of degree 5, the terminal check and the absorbed outputs.
Then the crossing weights; per product its absorbed count, its advice check and its column
reads; and the coverage check with the absorbed M contribution and the pointer certificate. The
five native members draw no challenge.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::residual`,
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
def cycleEvents : List Event :=
  draw .link (.phase 1) [shape.linkGroups] ++
    (if shape.crossings.isEmpty then [] else [.absorb .cycleInputs]) ++
    plainLinear (.batching .cycles) (5 + shape.cycleMembers.length) ++
    sumcheck ⟨.cycles, .binary, shape.logT, 5, shape.cycleMembers, [], []⟩ ++
    shape.exit .cycles ++
    plainLinear .straddleWeights shape.crossings.length ++
    shape.products.flatMap (fun (product, dims) =>
      [.absorb (.productCount product), .check (.productAdvice product)] ++
        plainLinear (.productReads product) dims.reads) ++
    [.check .coverage] ++
    shape.reserved.toList.flatMap fun bridge =>
      .absorb .coverage :: draw .pointerCertificate (.phase 1) [bridge.sharedGroups]
        ((.recordCoefficients, bridge.sourceCount + 1) ::
          if bridge.readCount = 0 then [] else [(.columnReads, bridge.readCount)])

/-- The memory-read batch: the output point with the register-read tail, the protection
coefficients, three batching coefficients (registers, RAM reads, output check), $a + t$ rounds,
the terminal check and the absorbed outputs. The rounds are cubic, except that GF pair reads
raise the last $5 + t$ to degree 4.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/proof/schedule.rs::Schedule` -/
def readEvents : List Event :=
  draw .output (.phase 1)
      [group (.point shape.logKRam) 0 ++ group (.linear (3 + 3 * shape.pairReads.toNat)) 1] ++
    (if shape.crossings.isEmpty then plainLinear .readProtection 1
    else draw .ramProtect (.phase 1) [shape.protectGroups]) ++
    plainLinear (.batching .read) 3 ++
    sumcheck ⟨.read, .binary, shape.logKRam + shape.logT, 3, shape.readMembers, [], []⟩ ++
    shape.exit .read

/-- The memory-image batch of a committed program: the absorbed image claim, its batching
coefficient, quadratic rounds over the image words, the terminal check, the absorbed outputs and
the image column point.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs::verify_stream` -/
def imageEvents : List Event :=
  if shape.committed then
    [.absorb .imageClaim] ++ plainLinear (.batching .image) 1 ++
      sumcheck ⟨.image, .binary, shape.logImageWords, 2, [], [], []⟩ ++ shape.exit .image ++
      draw (.staticColumns .image) (.phase 1) [group (.columnPoint 8) 0]
  else []

/-- The memory value batch: the RAM value and final coefficients, two batching coefficients,
$t$ rounds of degree 4, the terminal check and the absorbed outputs. A single chunk has no final register state, so the register member draws
no challenge.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
def valueEvents : List Event :=
  plainLinear (.challenges .value) 2 ++ plainLinear (.batching .value) 2 ++
    sumcheck ⟨.value, .binary, shape.logT, 4, [], [], []⟩ ++ shape.exit .value

/-- The bytecode batch: for a public program the check that its final row is the claimed halt,
then its native challenges, each product's record phase, the port
parameters, one native and one hosted batching coefficient per member (a phase when ports
mix), $b$ quadratic rounds hosting the record and port members, the terminal check, the absorbed
outputs and the bytecode column point of a committed program.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream`,
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_memory_ingress` -/
def bytecodeEvents : List Event :=
  (if shape.committed then [] else [.check .publicHalt]) ++
    plainLinear (.challenges .bytecode) shape.bytecodeChallenges ++
    shape.products.flatMap (fun (product, dims) =>
      draw (.binaryRecords product) (.phase 1) [shape.recordGroups product dims]) ++
    draw .ports (.phase 1) [shape.portGroups] ++
    draw (.batching .bytecode) (if shape.crossings.isEmpty then .plain else .phase 1)
      [group (.linear (1 + shape.bytecodeMembers.length)) 0] ++
    sumcheck ⟨.bytecode, .binary, shape.logKBytecode, 2, shape.bytecodeMembers, [], []⟩ ++
    shape.exit .bytecode ++
    (if shape.committed then
      draw (.staticColumns .bytecode) (.phase 1) [group (.columnPoint 8) 0] else [])

/-- The cycle reduction: its native challenges, one coefficient per ordered family claim
group by group, four native and one family batching coefficient, $t$ rounds of degree $D$, the
terminal check under its closure and the absorbed column values. Under growth the family residual
is deferred, so the terminal equation is checked only at the column endpoint. Each group's tensor and deferred coefficients
weight one linear aggregate, so they are one linear group.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted` -/
def reductionEvents : List Event :=
  let members := if shape.familyReduction then [List.replicate shape.logT 2] else []
  plainLinear (.challenges .reduction) shape.reduceChallenges ++
    shape.familyGroups.flatMap (fun (family, tensor, deferred) =>
      draw (.familyGammas family) .plain [group (.linear (tensor + deferred)) 0]) ++
    plainLinear (.batching .reduction) (4 + members.length) ++
    sumcheck ⟨.reduction, .binary, shape.logT, shape.reduceDegree, members, [], []⟩ ++
    shape.exit .reduction

/-- The trace opening. After growth: one coefficient $\delta$ per trace column, the coefficient
$\alpha$, $8 + s$ quadratic rounds over the committed sheets, the 128 absorbed partials and the
endpoint check that closes the deferred residual. Otherwise: one fold coordinate per trace sheet
and the eight late coordinates $\rho$, which the opening prices.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def openingEvents : List Event :=
  if shape.grows then
    plainLinear (.challenges .columns) shape.traceColumns ++ plainLinear (.batching .columns) 1 ++
      sumcheck ⟨.columns, .binary, 8 + shape.logCommittedSheets, 2, [], [], []⟩ ++
      [.absorb .columnPartials, .check .columnEndpoint]
  else
    draw .sheetFold .opening [group (.point shape.logSheets) 0] ++
      draw .rho .opening [group (.point 8) 0]

/-- **The epoch-1 schedule of a shape**, in verifier order, ending with the auxiliary opening
after the trace opening.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def schedule : List Event :=
  shape.frontEvents ++ shape.outerEvents ++ shape.slotEvents ++ shape.cycleEvents ++
    shape.readEvents ++ shape.imageEvents ++ shape.valueEvents ++ shape.bytecodeEvents ++
    shape.reductionEvents ++ shape.openingEvents ++
    (shape.front.map FrontShape.openingEvents).getD []

end ReplayShape

end BinaryJoltQed.Piop.Ledger.Epoch1
