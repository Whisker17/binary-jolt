import BinaryJoltQed.Piop.Straddle.Defs.Summand
import BinaryJoltQed.Protocol.Constraints.Protection

/-!
# Straddle records and the tables built from them

The port protocols check claims about tables. This file builds those tables from the machine's
straddling accesses, so that the meaning statements can say what an accepted claim implies for
the records (`Rv64i.StraddleRecord`, `Cycle/Straddle.lean`).

A family's records are indexed by the record cube: `records g` is the live record at index `g`,
or `none` for an inactive record, which contributes nothing. The cycle pointer of a record is its
field `cycle`.

## Main definitions

* `LinkCycle`, `linkCycleOf`: the trace words that the link reads at one cycle, and their values
  for a decoded row.
* `cycleLinkValue`, `recordLinkValue`: the trace-side and record-side link values.
* `recordWeight`, `LinkIdentityAt`, `LinkIdentity`: the link weight $W_P$ and the link identity
  $\sum_j W_P(j)T_P(j)=\sum_g E(g)U_P(g)$, at given challenges and at every choice of them.
* `linkColumnsOf`: the link columns from the cycle words and records.
* `LinkAgrees`, `LinkAgreement`: what agreement with a cycle means for the link.
* `Occupancy`, `straddleShape`, `ProtectionVector`: the occupied families, their openings and draws.
* `NativeAccess`, `PortTrace`: the native RAM accesses and the records of one execution.
* `laneIncrementAt`, `portIncrement`: the port increments at a word.
* `ramHistory`, `PortTrace.history`: RAM before each cycle under native and port writes.
* `ComparisonDraw`, `portReadTable`, `portReadTarget`, `historyTable`, `ComparisonStatement`: the
  comparison of a family's old words with RAM.
* `protectionColumnsOf`: the joint protection residual's columns.
* `readColumnsOf`, `nativeReadSum`, `ReadComponents`, `readComponentsOf`: the read check's columns
  and the components its claim combines.
* `nativeWrite`, `valueColumnsOf`, `valueColumnsAt`: the value check's columns.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript

/-! ## The link -/

/-- The trace words that the straddle link reads at one cycle: the kind code, the relative RAM
byte address, the old destination value and the cycle's increment. -/
structure LinkCycle where
  /-- The kind code $C(j)$ as a field element. -/
  code : F128
  /-- The relative RAM byte address. -/
  address : BitVec 64
  /-- The old destination value `RdPreValue`, which holds a store's source. -/
  rdPre : BitVec 64
  /-- The cycle's XOR increment `Inc`. -/
  inc : BitVec 64

/-- The link words of a decoded row: the kind code of its access kind whatever the offset ($0$
for a row without one), the relative address `RamAddress`
$=8\cdot\mathrm{ramIndex}\oplus(\mathrm{pos}\wedge 7)$ of `Sources.fromParts`, the old destination
value and the increment.
`crates/binary-jolt-prover/src/stages/router/cycles/straddle.rs::StraddleCodes::new` -/
def linkCycleOf (config : Configuration) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) : LinkCycle where
  code := match row.accessKind config with
    | some kind => kindCodeField kind
    | none => 0
  address := (parts.ramIndex <<< 3) ^^^ ((parts.pos.zeroExtend 64) &&& 7#64)
  rdPre := base.rdPreValue
  inc := parts.inc

/-- The trace-side link value $T_P(j)$ of one cycle at the word bit point `b`. -/
def cycleLinkValue (family : Family) (α : LinkCoefficients) (b : Fin 6 → F128)
    (cycle : LinkCycle) : F128 :=
  linkValue family α cycle.code (lift cycle.address b) (lift cycle.rdPre b) (lift cycle.inc b)

/-- The word a record compares with the trace's value: a load's result $R_h$, a store's source
$S$. -/
def recordValueWord : Family → StraddleRecord → BitVec 64
  | .load, record => record.loadResult
  | .store, record => record.source

/-- The word of a cycle that the link compares with a record's value word:
$\mathrm{RdPre}\oplus\mathrm{Inc}$ for a load, $\mathrm{RdPre}$ for a store. -/
def cycleValueWord : Family → LinkCycle → BitVec 64
  | .load, cycle => cycle.rdPre ^^^ cycle.inc
  | .store, cycle => cycle.rdPre

/-- The record-side link value
$U_P(g)=\alpha_K c_k+\alpha_A(\mathrm{lift}_b(8A)+\mathrm{lift}_b(o))+\alpha_V Q_h(b,g)$ of one
record (`docs/book/src/04-families.md`). -/
def recordLinkValue (family : Family) (α : LinkCoefficients) (b : Fin 6 → F128)
    (record : StraddleRecord) : F128 :=
  α.kind * kindCodeField record.kind +
    α.address * (lift (BitVec.ofNat 64 (8 * record.baseWord)) b +
      lift (BitVec.ofNat 64 record.offset) b) +
    α.value * lift (recordValueWord family record) b

/-- The link weight $W_P(j)=\sum_g E(g)s(g)[\sigma(g)=j]$ at the record point `u`, with
$E(g)=\mathrm{eq}(u,g)$. -/
def recordWeight {logT recordBits : ℕ} (records : Fin (2 ^ recordBits) → Option StraddleRecord)
    (u : Fin recordBits → F128) : Fin (2 ^ logT) → F128 :=
  fun cycle => ∑ index, Protocol.eq u (bits index) *
    match records index with
    | some record => if record.cycle = cycle.val then 1 else 0
    | none => 0

/-- The record side's link sum $z_P=\sum_g E(g)U_P(g)$. -/
def recordLinkSum {recordBits : ℕ} (family : Family) (α : LinkCoefficients) (b : Fin 6 → F128)
    (u : Fin recordBits → F128) (records : Fin (2 ^ recordBits) → Option StraddleRecord) : F128 :=
  ∑ index, Protocol.eq u (bits index) *
    match records index with
    | some record => recordLinkValue family α b record
    | none => 0

/-- The link identity of a family at the link coefficients $\alpha$, the bit point $b$ and the
record point $u$: the trace side $\sum_j W_P(j)T_P(j)$ equals the record side
$\sum_g E(g)U_P(g)$. The router's link member reduces the trace side to its claim, and the
record-side members reduce the record side. -/
def LinkIdentityAt {logT recordBits : ℕ} (family : Family) (cycles : Fin (2 ^ logT) → LinkCycle)
    (records : Fin (2 ^ recordBits) → Option StraddleRecord) (α : LinkCoefficients)
    (b : Fin 6 → F128) (u : Fin recordBits → F128) : Prop :=
  ∑ cycle, recordWeight records u cycle * cycleLinkValue family α b (cycles cycle) =
    recordLinkSum family α b u records

/-- **The link identity** of a family: `LinkIdentityAt` for every choice of the link coefficients,
the bit point and the record point. -/
def LinkIdentity {logT recordBits : ℕ} (family : Family) (cycles : Fin (2 ^ logT) → LinkCycle)
    (records : Fin (2 ^ recordBits) → Option StraddleRecord) : Prop :=
  ∀ (α : LinkCoefficients) (b : Fin 6 → F128) (u : Fin recordBits → F128),
    LinkIdentityAt family cycles records α b u

/-- The link columns built from the trace's link words and the family's records at the record
point $u$ and the bit point $b$: the weight $W_P$ and the lifted words. -/
def linkColumnsOf {logT recordBits : ℕ} (cycles : Fin (2 ^ logT) → LinkCycle)
    (records : Fin (2 ^ recordBits) → Option StraddleRecord) (u : Fin recordBits → F128)
    (b : Fin 6 → F128) : LinkColumn → Fin (2 ^ logT) → F128
  | .weight => recordWeight records u
  | .code => fun cycle => (cycles cycle).code
  | .address => fun cycle => lift (cycles cycle).address b
  | .rdPre => fun cycle => lift (cycles cycle).rdPre b
  | .inc => fun cycle => lift (cycles cycle).inc b

/-- A record agrees with the link words of its cycle: equal kind codes, the address
$8A + o$, and equal value words. -/
structure LinkAgrees (family : Family) (cycle : LinkCycle) (record : StraddleRecord) : Prop where
  /-- The cycle's kind code is the record's. -/
  code : cycle.code = kindCodeField record.kind
  /-- The cycle's relative address is $8A + o$. -/
  address : cycle.address = BitVec.ofNat 64 (8 * record.baseWord + record.offset)
  /-- The cycle's value word is the record's. -/
  value : cycleValueWord family cycle = recordValueWord family record

/-- The part of `StraddleRecord.Agrees` that the link establishes: the record's kind, first word,
offset, and source or result agree with the cycle's row. The old words come from the read check
(`PortReadsMatchHistory`). -/
structure LinkAgreement (config : Configuration) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (record : StraddleRecord) : Prop where
  /-- The record's kind is the access kind of the row. -/
  kind : row.accessKind config = some record.kind
  /-- The record's first word is the row's RAM word. -/
  baseWord : record.baseWord = parts.ramIndex.toNat
  /-- The record's byte offset is the row's byte offset. -/
  offset : record.offset = parts.pos.toNat % 8
  /-- For a store, the source equals the register value before the cycle. -/
  source : record.kind.isStore = true → record.source = base.rdPreValue
  /-- For a load, the result equals the old destination value XOR the cycle's increment. -/
  result : record.kind.isStore = false → record.loadResult = base.rdPreValue ^^^ parts.inc

/-! ## Protection -/

/-- The increment a record writes to word `word`: $D_0$ at $A$, $D_1$ at $A+1$, and zero
elsewhere, as `StraddleRecord.applyIncrements` applies them. -/
def laneIncrementAt (record : StraddleRecord) (word : ℕ) : BitVec 64 :=
  if word = record.baseWord then record.increment 0
  else if word = record.baseWord + 1 then record.increment 1
  else 0

/-- The combined port increment at word `word` and cycle `cycle`: the XOR of the increments that
the records naming this cycle write there. This is the Boolean port write table
$\sum_P\mathrm{WA}_P$ at that word and cycle, one bit per word bit. -/
def portIncrement (records : List StraddleRecord) (cycle word : ℕ) : BitVec 64 :=
  ((StraddleRecord.recordsAt records cycle).map fun record => laneIncrementAt record word).foldl (· ^^^ ·) 0

/-! ## The occupied families -/

/-- The nonempty plans of straddling accesses. Each occupied family compares both old words
with RAM. Only the store family writes.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
inductive Occupancy where
  /-- The load family alone. -/
  | loadOnly
  /-- The store family alone. -/
  | storeOnly
  /-- The load family followed by the store family. -/
  | both
  deriving DecidableEq, Repr

/-- The number of comparisons, read folds and read tables, one per occupied family.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::readers` at `9780f8d31a` -/
def Occupancy.readers : Occupancy → ℕ
  | .loadOnly | .storeOnly => 1
  | .both => 2

/-- The number of write tables, one exactly when the store family is occupied.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::writers` -/
def Occupancy.writers : Occupancy → ℕ
  | .loadOnly => 0
  | .storeOnly | .both => 1

/-- The family of each reading port in plan order, skipping absent families.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
def Occupancy.family : (plan : Occupancy) → Fin plan.readers → Family
  | .loadOnly => fun _ => .load
  | .storeOnly => fun _ => .store
  | .both => ![.load, .store]

/-- The shape of the read check with one read opening per occupied family and one write
opening if the store family is occupied.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::fields` -/
abbrev straddleShape (plan : Occupancy) (logK logT : ℕ) : ReadShape :=
  ⟨logK, logT, plan.readers, plan.writers⟩

/-- The verifier draws all $a$ = `logK` address coordinates for an occupied writer and none
otherwise.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_address` -/
def Occupancy.addressBits (plan : Occupancy) (logK : ℕ) : ℕ :=
  match plan with
  | .loadOnly => 0
  | .storeOnly | .both => logK

/-- The address point for the read summand. Without a writer the write sum is empty and the
native residual is constant in the address. We evaluate it at zero without drawing a point. -/
def Occupancy.protectionPoint (logK : ℕ) :
    (plan : Occupancy) → (Fin (plan.addressBits logK) → F128) → Fin logK → F128
  | .loadOnly => fun _ _ => 0
  | .storeOnly => fun address => address
  | .both => fun address => address

/-- The single challenge of the protection phase, in draw order: the address coordinates for
an occupied writer, the coefficient $\gamma$ and one fold per comparison.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
abbrev ProtectionVector (plan : Occupancy) (logK : ℕ) :=
  (Fin (plan.addressBits logK) → F128) × F128 × (Fin plan.readers → F128)

/-- The parameters of the read summand obtained from the protection challenge. -/
def ProtectionVector.draws {plan : Occupancy} {logK : ℕ} (vector : ProtectionVector plan logK) :
    ProtectionDraws logK plan.readers :=
  ⟨plan.protectionPoint logK vector.1, vector.2.1, vector.2.2⟩

/-! ## One execution -/

/-- The native RAM access of one cycle: whether it addresses RAM and which word, whether it
stores, and its XOR increment. -/
structure NativeAccess where
  /-- The cycle addresses RAM natively, so its row of $\mathrm{RamRa}$ is one-hot. -/
  addressesRam : Bool
  /-- The RAM word index the cycle addresses. -/
  word : ℕ
  /-- The cycle is a native store. -/
  isStore : Bool
  /-- The cycle's XOR increment. -/
  inc : BitVec 64

/-- The data of one execution that every port protocol's columns are built from: the initial RAM,
the native access of each cycle, and each occupied family's records over its
`recordBits family` record bits. -/
structure PortTrace (plan : Occupancy) (logK logT : ℕ) (recordBits : Family → ℕ) where
  /-- RAM before the first cycle. -/
  initial : Fin (2 ^ logK) → BitVec 64
  /-- The native access of each cycle. -/
  accesses : Fin (2 ^ logT) → NativeAccess
  /-- Each occupied family's records in plan order, with `none` for an inactive record. -/
  records : (port : Fin plan.readers) → Fin (2 ^ recordBits (plan.family port)) → Option StraddleRecord

/-- The native increment $\mathrm{RamRa}\cdot\mathrm{Store}\cdot\mathrm{Inc}$ at word `word` and
cycle `cycle`, as a word. -/
def nativeWrite {logT logK : ℕ} (accesses : Fin (2 ^ logT) → NativeAccess) (cycle : ℕ)
    (word : Fin (2 ^ logK)) : BitVec 64 :=
  if hCycle : cycle < 2 ^ logT then
    let access := accesses ⟨cycle, hCycle⟩
    if access.addressesRam ∧ access.isStore ∧ access.word = word.val then access.inc else 0
  else 0

/-- RAM before each cycle, the strict-prefix history
$M_{j+1}[k]=M_j[k]\oplus\mathrm{native}_j[k]\oplus\mathrm{port}_j[k]$ from the initial RAM
`initial`, the native store increments `nativeWrite` and the records' port increments. A port write
is visible from the next cycle (`docs/arklib-model/mask3-ports.md`, item 2). -/
def ramHistory {logK : ℕ} (initial : Fin (2 ^ logK) → BitVec 64)
    (nativeWrite : ℕ → Fin (2 ^ logK) → BitVec 64) (records : List StraddleRecord) :
    ℕ → Fin (2 ^ logK) → BitVec 64
  | 0 => initial
  | cycle + 1 => fun word => ramHistory initial nativeWrite records cycle word ^^^
      nativeWrite cycle word ^^^ portIncrement records cycle word.val

/-- The live store records in record order, empty when only the load family is occupied. -/
def PortTrace.storeRecords {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) : List StraddleRecord :=
  (List.finRange plan.readers).flatMap fun port =>
    if plan.family port = .store then
      (List.finRange (2 ^ recordBits (plan.family port))).filterMap (trace.records port)
    else []

/-- RAM before each cycle of the execution under its native writes and its store records. -/
def PortTrace.history {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) : ℕ → Fin (2 ^ logK) → BitVec 64 :=
  ramHistory trace.initial (nativeWrite trace.accesses) trace.storeRecords

/-- The native read one-hot $\mathrm{RamRa}[k,j]$ of the execution. -/
def PortTrace.ramRa {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (word : Fin (2 ^ logK)) (cycle : Fin (2 ^ logT)) :
    F128 :=
  if (trace.accesses cycle).addressesRam ∧ (trace.accesses cycle).word = word.val then 1 else 0

/-- The store indicator $\mathrm{Store}(j)$ of the execution. -/
def PortTrace.store {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (cycle : Fin (2 ^ logT)) : F128 :=
  if (trace.accesses cycle).isStore then 1 else 0

/-- A straddling access's native $\mathrm{Store}\cdot\mathrm{Inc}$ is zero: at every cycle that a
live record of either family names, the native access stores nothing or has a zero increment.
The empty native store form of a straddling store gives this (`Configured.postWithRecord`). -/
def PortTrace.PortCyclesQuiet {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) : Prop :=
  ∀ (port : Fin plan.readers) (index : Fin (2 ^ recordBits (plan.family port)))
    (record : StraddleRecord) (hCycle : record.cycle < 2 ^ logT), trace.records port index = some record →
      (trace.accesses ⟨record.cycle, hCycle⟩).isStore = false ∨
        (trace.accesses ⟨record.cycle, hCycle⟩).inc = 0

/-! ## Comparisons -/

/-- The lane factor $\mathrm{eq}(x,\ell)$ of the comparison point's lane coordinate $x$: $1+x$ for
the first word and $x$ for the second. -/
def laneWeight (x : F128) (lane : Fin 2) : F128 :=
  if lane = 0 then 1 + x else x

/-- A family's comparison draws: the point $\rho$ over the lane bit and the record bits, lane bit
first, and the one port coefficient $\beta$ of the straddle lowering, which assigns both words to
port $0$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
structure ComparisonDraw (recordBits : ℕ) where
  /-- The comparison point $\rho$; coordinate $0$ is the lane bit. -/
  point : Fin (recordBits + 1) → F128
  /-- The port coefficient $\beta$. -/
  coefficient : F128

/-- The comparison weight $\beta\,\mathrm{eq}(\rho,(\ell,g))$ of word $\ell$ of record $g$. -/
def ComparisonDraw.weight {recordBits : ℕ} (draw : ComparisonDraw recordBits) (lane : Fin 2)
    (index : Fin (2 ^ recordBits)) : F128 :=
  draw.coefficient * laneWeight (draw.point 0) lane *
    Protocol.eq (Fin.tail draw.point) (bits index)

/-- The unfolded port read table of one family at its comparison draws: record $g$ reads word
$A+\ell$ at its cycle with weight $\beta\,\mathrm{eq}(\rho,(\ell,g))$. -/
def portReadTable (shape : ReadShape) {recordBits : ℕ}
    (records : Fin (2 ^ recordBits) → Option StraddleRecord) (draw : ComparisonDraw recordBits) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => ∑ recordIndex, ∑ lane : Fin 2,
    match records recordIndex with
    | some record =>
      if (cyclePart shape index).val = record.cycle ∧
          (addressPart shape index).val = record.baseWord + lane.val then
        draw.weight lane recordIndex
      else 0
    | none => 0

/-- The old word of record `record` in lane `lane`: $M_0$ for the first word, $M_1$ for the
second. -/
def oldWord (record : StraddleRecord) (lane : Fin 2) : BitVec 64 :=
  if lane = 0 then record.oldLow else record.oldHigh

/-- The comparison target of one family: $\sum_g\sum_\ell\beta\,\mathrm{eq}(\rho,(\ell,g))
\,\mathrm{lift}_b(M_\ell(g))$, from the records' committed old words.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::table` at `9780f8d31a` -/
def portReadTarget {recordBits : ℕ} (records : Fin (2 ^ recordBits) → Option StraddleRecord)
    (draw : ComparisonDraw recordBits) (b : Fin 6 → F128) : F128 :=
  ∑ recordIndex, ∑ lane : Fin 2,
    match records recordIndex with
    | some record => draw.weight lane recordIndex * lift (oldWord record lane) b
    | none => 0

/-- The RAM history as a table over the read check's cube: $\mathrm{lift}_b(M_j[k])$ at address
`k` and cycle `j`. -/
def historyTable (shape : ReadShape)
    (history : ℕ → Fin (2 ^ shape.addressBits) → BitVec 64) (b : Fin 6 → F128) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => lift (history (cyclePart shape index).val (addressPart shape index)) b

/-- The RAM history, records and bit point $b$ used to evaluate a family's comparison. -/
structure ComparisonStatement (shape : ReadShape) (recordBits : ℕ) where
  /-- RAM before each cycle. -/
  history : ℕ → Fin (2 ^ shape.addressBits) → BitVec 64
  /-- The family's records. -/
  records : Fin (2 ^ recordBits) → Option StraddleRecord
  /-- The word bit point $b$. -/
  bitPoint : Fin 6 → F128

/-- The read side of a family's comparison: the unfolded port read table against the history,
$\sum_{k,j}\mathrm{RA}_P[k,j]\,\mathrm{lift}_b(M_j[k])$. -/
def ComparisonStatement.readSide {shape : ReadShape} {recordBits : ℕ}
    (statement : ComparisonStatement shape recordBits) (draw : ComparisonDraw recordBits) : F128 :=
  ∑ index, portReadTable shape statement.records draw index *
    historyTable shape statement.history statement.bitPoint index

/-- The comparison identity at the draws `draw`: the read side equals the records' target. -/
def ComparisonStatement.HoldsAt {shape : ReadShape} {recordBits : ℕ}
    (statement : ComparisonStatement shape recordBits) (draw : ComparisonDraw recordBits) : Prop :=
  statement.readSide draw = portReadTarget statement.records draw statement.bitPoint

/-! ## The read check -/

/-- The joint protection residual's columns at the bit point `b` and cycle point `r₃`: the native
residual $N(b,r_3)=\sum_{k,j}\mathrm{eq}(r_3,j)\mathrm{RamRa}[k,j]C(k)\mathrm{Store}(j)
\mathrm{lift}_b(\mathrm{Inc}(j))$ as a constant table, and the summed port writes
$\mathrm{WA}_{b,r_3}(k)=\sum_j\mathrm{eq}(r_3,j)\,\mathrm{lift}_b(\text{port increment at }k,j)$. -/
def protectionColumnsOf {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ)) (b : Fin 6 → F128)
    (r₃ : Fin logT → F128) : ProtectionColumn → Fin (2 ^ logK) → F128
  | .native => fun _ => ∑ word : Fin (2 ^ logK), ∑ cycle : Fin (2 ^ logT),
      Protocol.eq r₃ (bits cycle) * trace.ramRa word cycle * maskTable logK protectedWords word *
        trace.store cycle * lift (trace.accesses cycle).inc b
  | .writes => fun word => ∑ cycle : Fin (2 ^ logT),
      Protocol.eq r₃ (bits cycle) * lift (portIncrement trace.storeRecords cycle.val word.val) b

/-- The read check's columns over $(k,j)$, address first, built from the execution: the native
one-hot, the protected value $Z=\mathrm{lift}_b(M_j[k])+\gamma C(k)\mathrm{Store}(j)
\mathrm{lift}_b(\mathrm{Inc}(j))$, each comparing family's port read table times its fold
$\gamma_c$, and the store family's port writes. -/
def readColumnsOf {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ))
    (comparisons : (port : Fin plan.readers) → ComparisonDraw (recordBits (plan.family port)))
    (draws : ProtectionDraws logK plan.readers) (b : Fin 6 → F128) :
    ReadColumn plan.readers plan.writers → Fin (2 ^ (logK + logT)) → F128
  | .ramRa => fun index => trace.ramRa (addressPart (straddleShape plan logK logT) index)
      (cyclePart (straddleShape plan logK logT) index)
  | .value => fun index =>
      let word := addressPart (straddleShape plan logK logT) index
      let cycle := cyclePart (straddleShape plan logK logT) index
      lift (trace.history cycle.val word) b + draws.coefficient *
        maskTable logK protectedWords word * trace.store cycle * lift (trace.accesses cycle).inc b
  | .portRa port => fun index => draws.folds port *
      portReadTable (straddleShape plan logK logT) (trace.records port) (comparisons port) index
  | .portWa _ => fun index =>
      lift (portIncrement trace.storeRecords (cyclePart (straddleShape plan logK logT) index).val
        (addressPart (straddleShape plan logK logT) index).val) b

/-- The native read sum $\sum_{k,j}\mathrm{eq}(r_3,j)\mathrm{RamRa}[k,j]\,\mathrm{lift}_b(M_j[k])$,
which the native router's claim $\mathrm{RamRead}(b,r_3)$ states. -/
def nativeReadSum {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (b : Fin 6 → F128) (r₃ : Fin logT → F128) : F128 :=
  ∑ word : Fin (2 ^ logK), ∑ cycle : Fin (2 ^ logT),
    Protocol.eq r₃ (bits cycle) * trace.ramRa word cycle * lift (trace.history cycle.val word) b

/-- The components that the read check's claim combines, each zero when its part of the memory
argument holds: the native read discrepancy, one port read discrepancy per comparing family, and
the weighted joint protection residual. -/
structure ReadComponents (comparisons : ℕ) where
  /-- The native read sum minus the native router's claim $\mathrm{RamRead}(b,r_3)$. -/
  native : F128
  /-- Each family's read side minus its target $z_c$. -/
  ports : Fin comparisons → F128
  /-- The weighted residual $\sum_k\mathrm{eq}(q,k)(N(b,r_3)+C(k)\mathrm{WA}_{b,r_3}(k))$. -/
  protection : F128

/-- The read check's components for the execution, the native claim `ramRead`, the targets
`targets` that the prover sent after each comparison, and the protection address point. -/
def readComponentsOf {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ))
    (comparisons : (port : Fin plan.readers) → ComparisonDraw (recordBits (plan.family port))) (b : Fin 6 → F128)
    (r₃ : Fin logT → F128) (ramRead : F128) (targets : Fin plan.readers → F128)
    (address : Fin logK → F128) : ReadComponents plan.readers where
  native := nativeReadSum trace b r₃ - ramRead
  ports port := (∑ index,
      portReadTable (straddleShape plan logK logT) (trace.records port) (comparisons port) index *
      historyTable (straddleShape plan logK logT) trace.history b index) - targets port
  protection := ∑ word : Fin (2 ^ logK), Protocol.eq address (bits word) *
    (protectionColumnsOf trace protectedWords b r₃ .native word +
      maskTable logK protectedWords word * protectionColumnsOf trace protectedWords b r₃ .writes word)

/-- The combined identity that the read check's claim states once $\gamma$ and the folds are
drawn: $\delta_N+\gamma\,\delta_C+\sum_c\gamma_c\,\delta_c=0$. -/
def ReadComponents.CombineToZero {comparisons : ℕ} (components : ReadComponents comparisons)
    (coefficient : F128) (folds : Fin comparisons → F128) : Prop :=
  components.native + coefficient * components.protection +
    ∑ port, folds port * components.ports port = 0

/-! ## The value check -/

/-- The value check's columns at the RAM word `address` and bit point `b`, for the native accesses
and the store family's records as the one port writer. -/
def valueColumnsOf {logT logK : ℕ} (accesses : Fin (2 ^ logT) → NativeAccess)
    (records : List StraddleRecord) (address : Fin (2 ^ logK)) (b : Fin 6 → F128) :
    ValueColumn 1 → Fin (2 ^ logT) → F128
  | .ramRa => fun cycle =>
      if (accesses cycle).addressesRam ∧ (accesses cycle).word = address.val then 1 else 0
  | .store => fun cycle => if (accesses cycle).isStore then 1 else 0
  | .inc => fun cycle => lift (accesses cycle).inc b
  | .portWa _ => fun cycle => lift (portIncrement records cycle.val address.val) b

/-- The column in the single-writer formula that corresponds to each opening in the plan.
With only loads the plan has no write opening. -/
def Occupancy.valueColumn (plan : Occupancy) : ValueColumn plan.writers → ValueColumn 1
  | .ramRa => .ramRa
  | .store => .store
  | .inc => .inc
  | .portWa _ => .portWa 0

/-- The value check's columns of the execution at the address point $a_{\rm ram}$: the multilinear
extension in the address of the columns of `valueColumnsOf` that the plan opens.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationOutputClaims` -/
def valueColumnsAt {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (address : Fin logK → F128) (b : Fin 6 → F128) :
    ValueColumn plan.writers → Fin (2 ^ logT) → F128 :=
  fun column cycle => ∑ word : Fin (2 ^ logK), Protocol.eq address (bits word) *
    valueColumnsOf trace.accesses trace.storeRecords word b (plan.valueColumn column) cycle

end BinaryJoltQed.Piop.Straddle
