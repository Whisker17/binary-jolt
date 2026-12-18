import BinaryJoltQed.Piop.Reduce.Ports.Defs.Memory

/-!
# Statements about the straddle port reductions

The statements of `reduce.ports` under RV64IM_Zicclsm: the completeness and soundness of the
parameter phase as ArkLib defines them, the conditions the hosted batch needs of the port
members, and what the members' claims mean for the records. Each statement is a `Prop`; its
proof is in `BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements`.

Soundness is round-by-round soundness of the interactive protocol with uniform challenges. The
Fiat-Shamir transform, the hash sponge and grinding are outside these statements.

## Main definitions

The statements use the members in `Defs.Members`, the family endpoints in `Defs.Endpoints`
and the memory tables in `Defs.Memory`.

## Main results

* `RecordsDecodeIff` characterizes the flag, pointer and bounds checks.
* `HeadLaneDegreeEq` counts the lane factors. `PortMemberDegreesRespected` bounds the formal degrees before the host checks them.
* `BatchInputIff`, `PortTermsAfterRecords`, `PortClaimsHoldIff` and `PortClaimsTrue` connect the
  two hosted batches.
* `RouterSumsEq`, `PortReadSumsEq`, `PortReadClaimsIff` and `PortWriteClaimsIff` identify the earlier claims.

* `ParameterComplete`, `ParameterRoundByRoundSound`, `ParameterKnowledgeSound`: ArkLib's
  completeness, round-by-round soundness and round-by-round knowledge soundness of
  `parameterProtocol`.
* `PortMemberTermsAgree`, `PortMembersPositiveDegrees`, `PortMembersNoDeferral`: the premises of
  the hosted batch for `portMembers`.
* `LinkCountSumEq`, `StraddleCountOfLinkCount`: the link count and the parity of the
  straddle records at each cycle.
* `LinkTableSumEq`, `LinkTableIdentityIff`, `RecordKeyOfDecodes`: the record link compares each
  record's kind code, address and value.
* `DeltaFormEqIncrement`, `PortWriteSumEq`, `WriteSharesKeepProtected`: the store increments and
  the protected words.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

-- CHECK: no executable stage of `reduce.ports` exists yet, so no `Refines` statement is made.
-- The terminal formulas that one would refine are the members' expected final claims
-- (`columnMember`, from `formulaPolynomial`), and `portWriteTarget` for the write target.

open scoped ENNReal
open Interactive Interaction OracleComp Verifier.Transcript BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode
open BinaryJoltQed.Piop.Hosted (MemberTermsAgree NativePart NativeShape cubeSum deferralCount)

/-! ### The parameter phase -/

/-- **Completeness of the parameter phase**, ArkLib's completeness with error `0`, for every
challenge oracle: from true inputs (`parameterInputLanguage`, the record relations hold for
every value of the parameters) the verifier accepts and the output claims are true
(`parameterOutputLanguage`, they hold at the drawn parameters). -/
def ParameterComplete : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (parameterProtocolSpec geometry))),
    (Choreo.oracleReduction (parameterProtocol (O := O) geometry)).completeness oracle
      {pair | pair.1 ∈ parameterInputLanguage geometry reads view}
      {pair | pair.1 ∈ parameterOutputLanguage geometry reads view} 0

/-- **Round-by-round soundness of the parameter phase.** The verifier of `parameterProtocol`
with a uniform draw is round-by-round sound from `parameterInputLanguage` to
`parameterOutputLanguage` with the ledger error `parameterRbrError`: if some member's claim
fails for some value of the parameters, the drawn parameters make every claim true with
probability at most $\max_P \mathrm{loss}_P / q$, since each family's claims are polynomials in
its parameters of total degree at most its loss. -/
def ParameterRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry),
    (Choreo.oracleVerifier (parameterProtocol (O := O) geometry)).rbrSoundness
      (parameterInputLanguage geometry reads view) (parameterOutputLanguage geometry reads view)
      (parameterRbrError geometry)

/-- **Round-by-round knowledge soundness of the parameter phase**, with the uniform draw and
error of `ParameterRoundByRoundSound`, and the languages as relations with an empty auxiliary
witness (`Unit`): the record tables are attached as oracles, so there is nothing left to
extract. -/
def ParameterKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry),
    (Choreo.oracleVerifier (parameterProtocol (O := O) geometry)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ parameterInputLanguage geometry reads view)
      (fun _ _ output (_ : Unit) => output ∈ parameterOutputLanguage geometry reads view)
      (parameterRbrError geometry)

/-! ### The premises of the hosted batch -/

/-- **The port members' terms are their summands** (`Hosted.MemberTermsAgree`), for every member
of every occupied family: `LinkWeights`, `LinkCount`, `LinkTable`, `OneHot`, `GroupFlags`,
`PortTable`, `PortAccess`, `PortWrite`, `PortBounds` and `PortOneHot`. At every point of a member's
window, its terminal formula on the true column values equals its summand there. Every member reads the linear
values sent by its family's LinkWeights member. -/
def PortMemberTermsAgree : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry) {shape : NativeShape} (native : NativePart O shape),
    MemberTermsAgree native (portMembers geometry reads view input draws)

/-- A two-word port needs at least one address bit. Exactly one factor per path uses the
lane coordinate, and every other factor has the same affine read in both lanes. This gives
degree two after including the comparison equality or the increment.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::ReadPlan::new` -/
def HeadLaneDegreeEq : Prop :=
  ∀ (geometry : PortGeometry) (family : StraddleFamily) (reads : PointerReads geometry family),
    0 < geometry.logRamWords →
    reads.headLaneDegree = 1 ∧
    ∀ address term factor, reads.headUsesLane term factor = false →
      reads.headFactor address term factor 0 = reads.headFactor address term factor 1

/-- The formal polynomial after column substitution satisfies the degree schedule before
`withinDegrees` checks it. Only the low RAM digit depends on the lane, so the lane degree of
both access and write is two even when each record round uses several head factors.
`crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` -/
def PortMemberDegreesRespected : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (reads : PointerReads geometry family) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (parameters : FamilyParameters geometry family) (data : O.Data),
    ∀ claim ∈ familyMemberClaims geometry family reads view input parameters,
      ∀ round, (claim.1.raw data).degreeOf round ≤ claim.1.degrees round

/-- With earlier record members present, each port terminal still evaluates its summand.
The lower bound on the index restricts the assertion to ports. The earlier members have
their own terminal obligations.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def PortTermsAfterRecords : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (draws : ParameterDraws geometry)
    {shape : NativeShape} (native : NativePart O shape) (preceding : List (HostedClaim O)),
    let claims := batchClaims geometry (pointerReads geometry) view input draws preceding
    let shapes := claimShapes claims
    let members := claimMembers claims
    ∀ member : Fin shapes.length, preceding.length ≤ member.val →
      ∀ data (point : Fin (Hosted.hostRounds shape shapes) → F128),
        (members member).expectedFinalClaim
          (Hosted.hostView shape shapes point (native.values data (Hosted.tailPoint shape.rounds point))
            (Hosted.honestMemberOutputs shape members data point) member) =
          MvPolynomial.eval (Hosted.tailPoint (shapes.get member).windowLength point)
            ((members member).summand data)

/-- The host input language requires the true native and earlier record claims together
with the output language of the parameter phase. The projection fixes the port inputs before
the parameter draw. The one native target is the configured bytecode claim.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def BatchInputIff : Prop :=
  ∀ {O : OracleBundle} {admitted : Verifier.Admitted} (geometry : PortGeometry)
    {configuration : Memory.Bytecode.NativeConfiguration admitted}
    {occupancy : Memory.Bytecode.Occupancy} (record : AfterBytecode geometry configuration occupancy)
    (draws : ParameterDraws geometry) (view : O.Data → PortTables geometry)
    {shape : NativeShape} (native : NativePart O shape)
    (preceding : List (HostedClaim O)) (data : O.Data),
    ∀ hNative : shape.claimCount = 1,
    let input := projectInput AfterBytecode.portInput record
    let claims := batchClaims geometry (pointerReads geometry) view input draws preceding
    let target := Memory.Bytecode.configuredInputClaim admitted configuration occupancy
      record.bytecode record.coefficients
    let nativeTargets := ![target] ∘ Fin.cast hNative
    (batchTargets (shape := shape) nativeTargets claims, data) ∈
        Hosted.hostInputLanguage native (claimMembers claims) ↔
      (batchTargets (shape := shape) nativeTargets preceding, data) ∈
        Hosted.hostInputLanguage native (claimMembers preceding) ∧
      ((input, draws), data) ∈ parameterOutputLanguage geometry (pointerReads geometry) view

/-- The tensor claims hold exactly when each port member reports its true outputs at the
tail of the host point for its window. Binary cells let the record view read the same bits
that the tensor claims weight. The cutoff excludes earlier record members. Native values
and deferred claims have separate checks.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
def PortClaimsHoldIff : Prop :=
  ∀ {O : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (input : PortInput geometry) (draws : ParameterDraws geometry)
    (shape : NativeShape) (preceding : List (HostedClaim O)) (data : O.Data),
    placement.Binary data →
    let claims := batchClaims geometry (pointerReads geometry) placement.tables input draws preceding
    let shapes := claimShapes claims
    let members := claimMembers claims
    ∀ output : Hosted.HostOutput shape shapes,
      PortClaimsHold view data (reportedPortClaims placement input draws preceding shape output) ↔
        ∀ member : Fin shapes.length, preceding.length ≤ member.val →
          output.2.2.2.1 member = (members member).outputs data
            (Hosted.tailPoint (shapes.get member).windowLength output.1)

/-- Every reported linear value gives a true tensor claim on the same committed cells.
Binary cells let the record view read each cell as a bit. The host output language supplies the honest
values at the common point, including the blocks after any earlier record members.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
def PortClaimsTrue : Prop :=
  ∀ {O : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (input : PortInput geometry) (draws : ParameterDraws geometry)
    {shape : NativeShape} (native : NativePart O shape) (preceding : List (HostedClaim O))
    (data : O.Data),
    placement.Binary data →
    let claims := batchClaims geometry (pointerReads geometry) placement.tables input draws preceding
    ∀ output : Hosted.HostOutput shape (claimShapes claims),
      (output, data) ∈ Hosted.hostOutputLanguage native (claimMembers claims) →
      PortClaimsHold view data (reportedPortClaims placement input draws preceding shape output)

/-- **Every round of every port member has positive degree**, as the hosted batch requires
(`Hosted.PositiveDegrees`). -/
def PortMembersPositiveDegrees : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry),
    ∀ member ∈ portShapes (O := O) geometry reads view input draws,
      ∀ round, 0 < member.degrees round

/-- **No port member defers its final claim.**
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::family_checks` -/
def PortMembersNoDeferral : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry),
    deferralCount (portShapes (O := O) geometry reads view input draws) = 0

/-! ### Record validity -/

/-- The flag, mirror, padding and overflow checks hold identically exactly for tables with
a decoding. Varying the record points isolates each slot. Varying the link and RAM points
tests each digit, and the independent folds separate the individual checks. Inactive slots
must have zero pointer bits. A live slot must select one pair and both words must fit in RAM.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
def RecordsDecodeIff : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (view : O.Data → PortTables geometry) (data : O.Data),
    let reads := pointerReads geometry family
    (∀ (input : PortInput geometry) (parameters : FamilyParameters geometry family),
      cubeSum ((groupFlagsMember geometry family view input parameters).summand data) = 0 ∧
      cubeSum ((oneHotMember geometry family reads view input parameters).summand data) = 0 ∧
      cubeSum ((portOneHotMember geometry family reads view input parameters).summand data) = 0 ∧
      cubeSum ((portBoundsMember geometry family reads view parameters).summand data) = 0) ↔
    ∃ decoded, TableDecodes reads (view data family) decoded

/-- A live row's committed indicator bits recover the cycle weight, aligned address and
both RAM weights. The bound in `Decodes` rules out a carry past the top RAM digit.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::head_terms` -/
def PointerReadsOfDecodes : Prop :=
  ∀ (geometry : PortGeometry) (family : StraddleFamily) (reads : PointerReads geometry family)
    (row : RecordRow family (geometry.shape family)) (record : StraddleRecord),
    Decodes reads row record →
    (∀ point, cycleProduct reads point row =
      equalityWeight point (indexPoint geometry.logCycles record.cycle)) ∧
    (∀ bitPoint, (reads.baseRead bitPoint).apply row.baseAux =
      wordLift bitPoint (BitVec.ofNat 64 (8 * record.baseWord))) ∧
    ∀ address lane, headValue reads address lane row =
      equalityWeight address (indexPoint geometry.logRamWords (record.baseWord + lane.val))

/-! ### The link count and the straddle parity -/

/-- **The link count sums the selected cycle reads**: the sum of `LinkCount_P`'s summand over
the records is $\sum_g s_P(g) \Phi_{r_3}(g)$, so the claim $\mathrm{Cnt}_P(r_3) = $ this sum is
the link count at the router cycle point (`docs/book/src/04-families.md`, "The link reduction").
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddlePoint::Link` -/
def LinkCountSumEq : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (reads : PointerReads geometry family) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (data : O.Data),
    cubeSum ((linkCountMember geometry family reads view input).summand data) =
      ∑ slot, (view data family slot).selectorSum *
        cycleProduct reads input.shared.link (view data family slot)

/-- **The straddle records have the parity of the straddle indicator.** Suppose the
occupied families' tables decode to records, every family's link count claim holds at every
link point (`count family r` is the claimed $\mathrm{Cnt}_P(r)$), and the router's straddle
identity $\sum_P \mathrm{Cnt}_P(r) = \widetilde{\mathrm{Str}}(r)$ holds at every point $r$, where
$\mathrm{Str}(j)$ = `straddle j` is the cycle's crossing indicator. Then at every cycle $j$ the
number of records naming $j$, over both families, is $\mathrm{Str}(j)$ in the field, that is,
modulo two. This is the parity clause of `Rv64i.StraddleObligations`.
`docs/book/src/security/proofs.md` -/
def StraddleCountOfLinkCount : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) (data : O.Data)
    (decoded : (family : StraddleFamily) → Vertex (geometry.recordBits family) →
      Option StraddleRecord)
    (count : StraddleFamily → (Fin geometry.logCycles → F128) → F128) (straddle : ℕ → F128),
    (∀ family ∈ occupiedFamilies geometry,
      TableDecodes (reads family) (view data family) (decoded family)) →
    (∀ family ∈ occupiedFamilies geometry, ∀ input : PortInput geometry,
      count family input.shared.link =
        cubeSum ((linkCountMember geometry family (reads family) view input).summand data)) →
    (∀ point, ((occupiedFamilies geometry).map fun family => count family point).sum =
      ∑ cycle ∈ Finset.range (2 ^ geometry.logCycles),
        equalityWeight point (indexPoint geometry.logCycles cycle) * straddle cycle) →
    ∀ cycle < 2 ^ geometry.logCycles,
      (((occupiedFamilies geometry).map fun family =>
          (decodedAt (decoded family) cycle).card).sum : F128) = straddle cycle

/-! ### The record link -/

/-- **The link table sums the weighted record keys**: the sum of `LinkTable_P`'s summand over
the records is $\sum_g \mathrm{eq}(u_P, g) (\alpha_K K_g + \alpha_A A_g + \alpha_V V_g)$ for the
link key $(K_g, A_g, V_g)$ of each row (`recordKey`). -/
def LinkTableSumEq : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (reads : PointerReads geometry family) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (data : O.Data),
    cubeSum ((linkTableMember geometry family reads view input).summand data) =
      ∑ slot, equalityWeight (input.family family).linkPoint (vertexPoint slot) *
        ((input.family family).link.kind * (recordKey reads input.shared.wordBits (view data family slot)).1 +
          (input.family family).link.address *
            (recordKey reads input.shared.wordBits (view data family slot)).2.1 +
          (input.family family).link.value * (recordKey reads input.shared.wordBits (view data family slot)).2.2)

/-- On the same decoded slots, LinkWeights evaluates the router's record weights at the
link point, and LinkTable sums its record keys with this family's coefficient triple.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def RouterSumsEq : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (view : O.Data → PortTables geometry) (data : O.Data) (input : PortInput geometry)
    (decoded : Vertex (geometry.recordBits family) → Option StraddleRecord),
    let reads := pointerReads geometry family
    let upstream := input.family family
    let records := fun index : Fin (2 ^ geometry.recordBits family) =>
      decoded (recordVertex _ index.val)
    TableDecodes reads (view data family) decoded →
    cubeSum ((linkWeightsMember geometry family reads view input).summand data) =
      Straddle.tableValue (Straddle.recordWeight records upstream.linkPoint) input.shared.link ∧
    cubeSum ((linkTableMember geometry family reads view input).summand data) =
      Straddle.recordLinkSum family upstream.link input.shared.wordBits upstream.linkPoint records

-- CHECK: crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::fields
-- counts the accessors and writers of the same occupied families as the port batch.
/-- The read openings of the admitted port plan. Every straddle accessor compares
the old word, and only stores contribute a write opening. -/
def PortGeometry.readShape (geometry : PortGeometry) : Straddle.ReadShape :=
  ⟨geometry.logRamWords, geometry.logCycles, Memory.Read.accessorCount (memoryPlan geometry),
    Memory.Read.writerCount (memoryPlan geometry)⟩

/-- The router identity, old-word comparisons and store output equations hold exactly when
each record agrees with its cycle and both store post-words are correct. The address bounds
prevent the shift by three from losing a high bit. Varying the bit point checks all load bits,
including sign fill, zero fill and the zero result of a discard. The comparison point separates
records and lanes, so agreement includes the two old words even for a discard.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_bit`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_words` -/
def LinkTableIdentityIff : Prop :=
  ∀ (geometry : PortGeometry) (family : StraddleFamily) (config : Configuration)
    (rows : Fin (2 ^ geometry.logCycles) → BytecodeRow)
    (base : Fin (2 ^ geometry.logCycles) → BaseWords)
    (parts : Fin (2 ^ geometry.logCycles) → SourceParts)
    (states : Fin (2 ^ geometry.logCycles) → State (2 ^ geometry.logRamWords))
    (table : Vertex (geometry.recordBits family) → RecordRow family (geometry.shape family))
    (decoded : Vertex (geometry.recordBits family) → Option StraddleRecord)
    (postWord : Vertex (geometry.recordBits family) → Fin 2 → BitVec 64),
    geometry.logRamWords ≤ 61 →
    (∀ cycle, (parts cycle).ramIndex.toNat < 2 ^ 61) →
    TableDecodes (pointerReads geometry family) table decoded →
    let cycles := fun cycle => Straddle.linkCycleOf config (rows cycle) (base cycle) (parts cycle)
    let records := fun index : Fin (2 ^ geometry.recordBits family) =>
      decoded (recordVertex _ index.val)
    let comparison := fun bitPoint =>
      (⟨fun cycle => (states ⟨cycle % 2 ^ geometry.logCycles,
          Nat.mod_lt _ (Nat.two_pow_pos _)⟩).ram, records, bitPoint⟩ :
        Straddle.ComparisonStatement geometry.readShape
          (geometry.recordBits family))
    (Straddle.LinkIdentity family cycles records ∧
      (∀ bitPoint draw, (comparison bitPoint).HoldsAt draw) ∧
      (family = .store → ∀ slot flag, (table slot).flag flag = true →
        ∀ lane bitPoint, wordLift bitPoint (postWord slot lane) =
          oldWordForm lane bitPoint (table slot) +
            deltaForm (family.pair flag) lane bitPoint (table slot))) ↔
    ∀ slot record, decoded slot = some record →
      ∃ hCycle : record.cycle < 2 ^ geometry.logCycles,
        let cycle : Fin (2 ^ geometry.logCycles) := ⟨record.cycle, hCycle⟩
        record.Agrees config (states cycle) (rows cycle) (base cycle) (parts cycle) ∧
        (family = .store → ∀ lane,
          postWord slot lane = Straddle.oldWord record lane ^^^ record.increment lane)

/-- **The link key of a decoded record** is the kind code of its kind, the lift of its relative
address $8A + o$, and the lift of its value: the load result $R$ for a load (zero for a discard
kind) and the source word $S$ for a store. Together with `LinkTableIdentityIff`, the record link
compares exactly the kind, address and value of `Rv64i.StraddleRecord.Agrees`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::value_form` at `9780f8d31a` -/
def RecordKeyOfDecodes : Prop :=
  ∀ (geometry : PortGeometry) (family : StraddleFamily) (reads : PointerReads geometry family)
    (row : RecordRow family (geometry.shape family)) (record : StraddleRecord)
    (bitPoint : Fin 6 → F128),
    Decodes reads row record →
    recordKey reads bitPoint row =
      (kindCode record.kind,
        wordLift bitPoint (BitVec.ofNat 64 (8 * record.baseWord + record.offset)),
        if family = StraddleFamily.store then wordLift bitPoint record.source
        else wordLift bitPoint record.loadResult)

/-! ### The store increments and the protected words -/

/-- **The increment form of a decoded store is its increment**: for the set flag of a row that
decodes to a store record, the form $D_h[\ell]$ at every word-bit point is the lift of the
record's increment $D_\ell$ (`Rv64i.StraddleRecord.increment`), so $M_\ell \oplus D_h[\ell]$ is
the record's post-word. -/
def DeltaFormEqIncrement : Prop :=
  ∀ (geometry : PortGeometry) (reads : PointerReads geometry StraddleFamily.store)
    (row : RecordRow StraddleFamily.store (geometry.shape StraddleFamily.store))
    (record : StraddleRecord),
    Decodes reads row record →
    ∀ flag, row.flag flag = true → ∀ (lane : Fin 2) (bitPoint : Fin 6 → F128),
      deltaForm (StraddleFamily.store.pair flag) lane bitPoint row =
        wordLift bitPoint (record.increment lane)

/-- **`PortWrite_P` sums the write shares**: the sum of its summand over the lane and records
is the write share at $(a_{\mathrm{ram}}, b, r_5)$ plus $\mu$ times the write share at
$(a_{\mathrm{ram}}, b, r_4)$, so its claim with target `portWriteTarget` binds
$\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_4)$ to the protected share of the RAM read check. -/
def PortWriteSumEq : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry)
    (reads : PointerReads geometry StraddleFamily.store) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (parameters : FamilyParameters geometry StraddleFamily.store)
    (data : O.Data),
    cubeSum ((portWriteMember geometry reads view input parameters).summand data) =
      writeShare reads (view data StraddleFamily.store) input.shared.address
          input.shared.wordBits input.shared.value +
        (parameters.protectionWeight.map fun weight => weight *
          writeShare reads (view data StraddleFamily.store) input.shared.address
            input.shared.wordBits input.shared.read).getD 0

-- CHECK: `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access`
-- The read endpoints use the native address and cycle dimensions.
/-- The old-word sum is the comparison target and the access sum is the folded read
endpoint. The position selects the same family in both ordered lists. The three draw
equalities identify its point, port coefficient and protection fold with the read stage's.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortRead` at `9780f8d31a`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def PortReadSumsEq : Prop :=
  ∀ {O : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (input : PortInput geometry) (data : O.Data) (family : StraddleFamily)
    (draws : Memory.Read.PortDraws admitted.logKRam (memoryPlan geometry))
    (accessor : Fin (Memory.Read.accessorCount (memoryPlan geometry))),
    (occupiedFamilies geometry)[accessor.val]? = some family →
    let parameters := readParameters geometry family draws accessor.val
    let upstream := input.family family
    upstream.readPoint = parameters.1.point →
    upstream.readWeight = parameters.1.coefficient →
    upstream.readFold = parameters.2 →
    let hooks := memoryHooks placement
    let endpoints := Memory.Read.portEndpoints (Memory.Read.ReadConfig.native admitted) hooks data
      input.shared.wordBits draws (placement.addressPoint input)
      (placement.cyclePoint input.shared.read)
    cubeSum ((portTableMember geometry family placement.tables input).summand data) =
      hooks.target accessor.val ⟨geometry.recordBits family + 1, 1⟩
        (parameters.1.point, fun _ => parameters.1.coefficient) input.shared.wordBits data ∧
    cubeSum ((portAccessMember geometry family (pointerReads geometry family)
      placement.tables input).summand data) =
      endpoints (Fin.castAdd (Memory.Read.writerCount (memoryPlan geometry)) accessor)

/-- On decoded slots, the two read claims hold exactly when the reported target compares
the old words and the reported read address evaluates the folded comparison table. The
comparison uses the same records as the router identity, including discarded loads.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_table` at `9780f8d31a`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def PortReadClaimsIff : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (view : O.Data → PortTables geometry) (data : O.Data) (input : PortInput geometry)
    (decoded : Vertex (geometry.recordBits family) → Option StraddleRecord),
    let reads := pointerReads geometry family
    let upstream := input.family family
    let shape := geometry.readShape
    let records := fun index : Fin (2 ^ geometry.recordBits family) =>
      decoded (recordVertex _ index.val)
    let draw : Straddle.ComparisonDraw (geometry.recordBits family) :=
      ⟨upstream.readPoint, upstream.readWeight⟩
    TableDecodes reads (view data family) decoded →
    ((upstream.readTarget = cubeSum ((portTableMember geometry family view input).summand data) ∧
      upstream.accessClaim =
        cubeSum ((portAccessMember geometry family reads view input).summand data)) ↔
    upstream.readTarget = Straddle.portReadTarget records draw input.shared.wordBits ∧
      upstream.accessClaim = upstream.readFold *
        ∑ index, equalityWeight input.shared.address (Protocol.bits (Straddle.addressPart shape index)) *
          equalityWeight input.shared.read (Protocol.bits (Straddle.cyclePart shape index)) *
          Straddle.portReadTable shape records draw index)

-- CHECK: `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::write`
-- The store uses the same admitted layout in both endpoint vectors.
/-- The write claim holds for every protection weight exactly when the reported shares
are the read and value endpoints of the same write table. The writer index exists only
when the store family is occupied. The read draws fix the endpoint vector of that batch.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::write` -/
def PortWriteClaimsIff : Prop :=
  ∀ {O : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (input : PortInput geometry) (data : O.Data)
    (draws : Memory.Read.PortDraws admitted.logKRam (memoryPlan geometry))
    (writer : Fin (Memory.Read.writerCount (memoryPlan geometry)))
    (parameters : FamilyParameters geometry .store),
    let claims := (input.family .store).writeClaims
    let address := placement.addressPoint input
    let read := placement.cyclePoint input.shared.read
    let value := placement.cyclePoint input.shared.value
    (∀ weight, portWriteTarget claims (some weight) =
      cubeSum ((portWriteMember geometry (pointerReads geometry .store) placement.tables input
        { parameters with protectionWeight := some weight }).summand data)) ↔
    claims.protectedShare =
      Memory.Read.portEndpoints (Memory.Read.ReadConfig.native admitted) (memoryHooks placement)
        data input.shared.wordBits draws address read
        (Fin.natAdd (Memory.Read.accessorCount (memoryPlan geometry)) writer) ∧
    claims.written = Memory.Value.portValuesAt (valueConfig placement) address
      input.shared.wordBits value data writer

-- CHECK: `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect`
-- The native read configuration fixes the protected words.
/-- The address-separated protection check keeps each protected word of a split store.
The table must decode. Records naming the same cycle must agree and occur an odd number
of times whenever present, so equal increments cannot cancel. Testing the read residual
at all bit and cycle points isolates each increment.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def WriteSharesKeepProtected : Prop :=
  ∀ {O : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view) (data : O.Data)
    (decoded : Vertex (geometry.recordBits .store) → Option StraddleRecord),
    geometry.occupied .store = true →
    TableDecodes (pointerReads geometry .store) (placement.tables data .store) decoded →
    (∀ slot other record otherRecord, decoded slot = some record →
      decoded other = some otherRecord → record.cycle = otherRecord.cycle →
      record = otherRecord) →
    (∀ cycle, (decodedAt decoded cycle).card = 0 ∨ (decodedAt decoded cycle).card % 2 = 1) →
    (∀ bitPoint point index,
      Memory.Read.portWriteResidual (Memory.Read.ReadConfig.native admitted) (memoryHooks placement)
        data bitPoint point index = 0) →
    ∀ slot record, decoded slot = some record →
      record.KeepsProtected (Protocol.ProtectedWord (n := admitted.logKRam) admitted.protectedWords)

end BinaryJoltQed.Piop.Reduce.Ports
