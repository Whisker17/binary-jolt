import BinaryJoltQed.Piop.Memory.Read.Defs.PortTables
import BinaryJoltQed.Piop.Ports.VirtualRead

/-!
# The epoch-1 port plan of the memory read batch

Epoch 1 removes the old-word comparisons. A port family no longer commits the words it reads,
so `memory.read` draws no comparison point, receives no comparison target and folds no
per-family share. Each occupied family either reads virtually, writes, or both. Every virtual
read goes into one bridge target $c_{\rm mem}$ with one fold $f$, and every writer opens one
write-address share. The batch (`Epoch1/Protocol.lean`) is the configured batch of
`Defs/ProtocolSpec.lean` at a plan whose families have no comparison
(`ReadPlan.toPortPlan`): the output point with the register coefficients, the protection draw
$(q, \gamma_p, f)$ with $q$ only for a writer and $f$ only for a virtual reader, the batching
coefficients, the rounds, and the seven values followed by one $\mathrm{RA}_P$ per virtual reader
and one $\mathrm{WA}_P$ per writer. After the protection draw it checks that $c_{\rm mem}$ is
present exactly when a family reads virtually (`targetPresent`).

The port data of the batch come from the committed records of each family. A family registers
RAM endpoints in the bridge: `RamPre` endpoints read the word before the record's cycle and
`RamPost` endpoints read the word after it. Each endpoint carries its own weight by record, port
and lane at the word-bit point, already scaled by its coefficient. The memory part of every
endpoint reads the RAM history before the cycle, so the read-address share of a family adds the
weights of all its endpoints, and only the `RamPost` weights multiply the family's increments
(`FamilyReads.memoryWeight`, `FamilyReads.incrementWeight`). A crossing registers two `RamPre`
endpoints, one per word, and no `RamPost` endpoint, so it has no increment part.

Two native variations stay outside this model, as in the epoch-5 batch: the pair register reads
of Xgf128, with six register coefficients, and a continuation chunk with an output snapshot,
which draws no output point. Neither occurs in a single run of masks 0 to 3.

## Main definitions

* `ReadFamily`, `ReadPlan`, `ReadPlan.toPortPlan`, `crossingFamily`: the occupancy.
* `memoryFold`: the fold $f$ of the protection draw.
* `targetPresent`: the presence check of $c_{\rm mem}$.
* `hooks`: the comparison-free port hooks of the read and write tables.
* `RamSource`, `RecordWeights`, `Endpoint`, `FamilyReads`: the endpoints of a family.
* `pointWeight`, `laneWeights`: a record weight at the word-bit point as a lane weight.
* `FamilyReads.memoryWeight`, `FamilyReads.incrementWeight`: the weights on the old words and on
  the increments.
* `Endpoint.value`, `FamilyReads.endpointSum`, `FamilyReads.memoryPart`,
  `FamilyReads.incrementPart`: the true endpoint values and their split.
* `atLane`, `crossingReads`: the two `RamPre` endpoints of a crossing family, one per lane.
* `readShare`, `writeBits`, `writeWeights`, `allWrites`, `recordHooks`: the port tables from
  committed records.
* `virtualTarget`: the true bridge target $c_{\rm mem}$.
* `IsProtected`: a word under the protected-word mask.

## Main results

`Proofs/Epoch1/Plan.lean`, `Proofs/Epoch1/Records.lean` and `Proofs/Epoch1/Protection.lean`
state the reductions.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read.Epoch1

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Ports (Ram)
open Ports.Epoch1 (CommittedRecord LaneWeights readSum afterSum incrementSum portWrite)
open Straddle (wordBits)

/-! ## The plan -/

/-- **One occupied port family of epoch 1**: whether it reads RAM virtually through
$c_{\rm mem}$ and whether it writes RAM. It has no comparison.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortFamily` -/
structure ReadFamily where
  /-- Some active port routes an old word through $c_{\rm mem}$
  (`RamPortFamily::reads_virtually`). -/
  readsVirtually : Bool
  /-- The family writes RAM and opens a write-address share (`RamPortFamily::writes`). -/
  writes : Bool
  deriving DecidableEq, Repr

/-- The occupied families of an epoch-1 batch in key order.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan` -/
abbrev ReadPlan := List ReadFamily

/-- The epoch-5 family of an epoch-1 family: the same reads and writes, no comparison. -/
def ReadFamily.toPort (family : ReadFamily) : PortFamily :=
  ⟨none, family.readsVirtually, family.writes⟩

/-- The epoch-5 plan of an epoch-1 plan. The configured batch at this plan is the epoch-1
batch. -/
def ReadPlan.toPortPlan (plan : ReadPlan) : PortPlan :=
  plan.map ReadFamily.toPort

/-- **A crossing family**: both crossing families read their two words virtually, and only the
store family writes.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::old_word` -/
def crossingFamily (store : Bool) : ReadFamily :=
  ⟨true, store⟩

/-- **The fold $f$ of the virtual read** in the protection draw: the only fold of a plan without
comparisons, and zero when no family reads virtually.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
def memoryFold (plan : ReadPlan) {addressBits : ℕ}
    (draw : ProtectionDraw addressBits plan.toPortPlan) : F128 :=
  (List.ofFn (protectionFolds plan.toPortPlan draw)).getD 0 0

/-- **The bridge target is present exactly when a family reads virtually.**
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
def targetPresent (plan : PortPlan) (target : Option F128) : Bool :=
  target.isSome == plan.any PortFamily.readsVirtually

-- With no occupied family, a supplied target fails the check.
example (target : F128) : targetPresent [] (some target) = false := rfl

/-- **The comparison-free port hooks** of the read-address shares `virtualRead` of the virtual
readers and the write-address shares `writeTable` of the writers. No old word and no compared
read remains.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::accessors`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::writers` -/
def hooks {config : ReadConfig} {oracle : OracleBundle} (plan : ReadPlan)
    (virtualRead : Fin (accessorCount plan.toPortPlan) → oracle.Data →
      Fin (2 ^ config.logKRam) → Fin (2 ^ config.logT) → F128)
    (writeTable : Fin (writerCount plan.toPortPlan) → oracle.Data → Fin (2 ^ config.logKRam) →
      Fin 64 → Fin (2 ^ config.logT) → F128) :
    PortHooks config oracle plan.toPortPlan where
  oldWords _ _ _ _ _ _ := 0
  comparedRead _ _ _ _ _ _ _ := 0
  virtualRead := virtualRead
  writeTable := writeTable

/-! ## Endpoints and their weights -/

/-- The RAM gather of a port endpoint: `RamPre` reads the word before the record's cycle and
`RamPost` the word after it.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
inductive RamSource
  /-- The word before the cycle. -/
  | pre
  /-- The word after the cycle, the word before plus the port's own increment. -/
  | post
  deriving DecidableEq, Repr

/-- A weight by record position, port and lane, at the word-bit point. -/
abbrev RecordWeights := ℕ → ℕ → ℕ → F128

/-- **A port endpoint**: its gather and its weight
$\alpha_c\,\tilde\omega_c(g, \pi, \ell, r_{\rm bit})$ by record $g$, port $\pi$ and lane $\ell$,
with the endpoint's own coefficient $\alpha_c$ multiplied in. The bridge combines the endpoints
of one source with one coefficient each.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with`,
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortWeights::evaluate_pushed` -/
structure Endpoint where
  /-- The gather of the endpoint. -/
  source : RamSource
  /-- The weight at the word-bit point, scaled by the endpoint's coefficient. -/
  weight : RecordWeights

/-- **The reads of one family**: its committed records and its endpoints. -/
structure FamilyReads where
  /-- The committed records of the family, in record order. -/
  records : List CommittedRecord
  /-- The RAM endpoints that the family registers. -/
  endpoints : List Endpoint

/-- The weight $\mathrm{eq}(x, i)$ of index `i` at the point $x$, zero from $2^n$ on. -/
def pointWeight {n : ℕ} (x : Fin n → F128) (i : ℕ) : F128 :=
  if h : i < 2 ^ n then Protocol.eq x (Protocol.bits (⟨i, h⟩ : Fin (2 ^ n))) else 0

/-- A record weight at the bit point $p$ as a lane weight: the record weight times
$\mathrm{eq}(p, z)$. The bridge evaluates every RAM word at $p$, so this is the weight of bit `z`
of the word a record lane reads. -/
def laneWeights (p : Fin 6 → F128) (weight : RecordWeights) : LaneWeights F128 :=
  fun r port lane z => weight r port lane * pointWeight p z

/-- **The weight on the old words**: the sum of the weights of all endpoints. Both gathers read
the word before the cycle, since the word after it is that word plus the increment.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
def FamilyReads.memoryWeight (family : FamilyReads) : RecordWeights :=
  fun r port lane => (family.endpoints.map fun endpoint => endpoint.weight r port lane).sum

/-- **The weight on the increments**: the sum of the weights of the `RamPost` endpoints only.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
def FamilyReads.incrementWeight (family : FamilyReads) : RecordWeights :=
  fun r port lane =>
    ((family.endpoints.filter fun endpoint => endpoint.source == RamSource.post).map
      fun endpoint => endpoint.weight r port lane).sum

/-- **The true value of one endpoint** at the bit point $p$ on the RAM history `ram`: its weights
on the words before the cycles for `RamPre`, and on the words after them for `RamPost`. The word
after a record's cycle is port-local: the word before plus the port's own increment, which can
differ from the next cycle's RAM word when writes alias.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
def Endpoint.value (ram : ℕ → Ram) (records : List CommittedRecord) (p : Fin 6 → F128)
    (endpoint : Endpoint) : F128 :=
  match endpoint.source with
  | .pre => readSum ram records (laneWeights p endpoint.weight)
  | .post => afterSum ram records (laneWeights p endpoint.weight)

/-- The sum of the true values of a family's endpoints. -/
def FamilyReads.endpointSum (ram : ℕ → Ram) (p : Fin 6 → F128) (family : FamilyReads) : F128 :=
  (family.endpoints.map (Endpoint.value ram family.records p)).sum

/-- **The memory part of a family**: its weights on the old words of its records. The sum over
the families is $c_{\rm mem}$.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamMemoryRead` -/
def FamilyReads.memoryPart (ram : ℕ → Ram) (p : Fin 6 → F128) (family : FamilyReads) : F128 :=
  readSum ram family.records (laneWeights p family.memoryWeight)

/-- **The increment part of a family**: its `RamPost` weights on its committed increments. This
is the family's increment target $c_\Delta$, which `reduce.ports` checks.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def FamilyReads.incrementPart (p : Fin 6 → F128) (family : FamilyReads) : F128 :=
  incrementSum family.records (laneWeights p family.incrementWeight)

/-- **A record weight on one lane**: `weight` on lane `offset` of a record's first port, and zero
on every other port and lane. A crossing record has one port of two words, and each bridge
endpoint names its lane.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetWeight` -/
def atLane (offset : ℕ) (weight : ℕ → F128) : RecordWeights :=
  fun r port lane => if port = 0 ∧ lane = offset then weight r else 0

/-- **The reads of a crossing family**: two `RamPre` endpoints, the record weight `low` on lane 0
and the record weight `high` on lane 1, each under its own coefficient, and no `RamPost` endpoint.
No crossing endpoint reads a word after the cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def crossingReads (records : List CommittedRecord) (low high : ℕ → F128) : FamilyReads :=
  ⟨records, [⟨.pre, atLane 0 low⟩, ⟨.pre, atLane 1 high⟩]⟩

/-- **The true bridge target** $c_{\rm mem}$: the memory parts of the virtual readers. -/
def virtualTarget (ram : ℕ → Ram) (p : Fin 6 → F128) (families : List FamilyReads) : F128 :=
  (families.map (FamilyReads.memoryPart ram p)).sum

/-! ## The port tables from committed records -/

/-- **The read-address share at word `k` and cycle `j`** under the record weight `weight`: the
weights of every record lane whose record names `j` and whose word is `k`. Aliased lanes add.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def readShare (records : List CommittedRecord) (weight : RecordWeights) (k j : ℕ) : F128 :=
  ∑ r : Fin records.length, if records[r].cycle = j then
    ∑ port : Fin records[r].accesses.length,
      ∑ lane ∈ Finset.range records[r].accesses[port].words,
        if records[r].accesses[port].base + lane = k then weight r port lane else 0
  else 0

/-- **The write-address share** $\mathrm{WA}_P[k, z, j]$ of committed records: bit `z` of their
port write at word `k` and cycle `j`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
def writeBits (records : List CommittedRecord) (k z j : ℕ) : F128 :=
  wordBits (portWrite records j k) z

/-- **The weight of a write-address opening** at $(a_{\rm ram}, p, r)$ on the increments of
`records`: $\mathrm{eq}(r, \sigma)\,\mathrm{eq}(a_{\rm ram}, k + \ell)\,\mathrm{eq}(p, z)$ for
record lane $\ell$ of a port at word $k$, record cycle $\sigma$ and bit `z`. `reduce.ports`
checks the opening $\mathrm{WA}_P(a_{\rm ram}, p, r)$ against this sum.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def writeWeights {a t : ℕ} (records : List CommittedRecord) (aRam : Fin a → F128)
    (p : Fin 6 → F128) (r : Fin t → F128) : LaneWeights F128 :=
  fun g port lane z => ((records[g]?).bind fun record => (record.accesses[port]?).map
    fun access => pointWeight r record.cycle * pointWeight aRam (access.base + lane) *
      pointWeight p z).getD 0

/-- The committed records of all writers in writer order. Their port writes are the aggregate
$\sum_P \mathrm{WA}_P$ that the RAM history and the protection term read. -/
def allWrites {writers : ℕ} {Data : Type}
    (writes : Fin writers → Data → List CommittedRecord) (data : Data) :
    List CommittedRecord :=
  (List.ofFn fun writer => writes writer data).flatten

/-- **The port hooks of committed records**: each virtual reader's share is `readShare` of its
memory weight, and each writer's share is `writeBits` of its records. The weights come from the
bridge gathers, which precede this batch, so they are fixed data of the hooks. -/
def recordHooks {config : ReadConfig} {oracle : OracleBundle} (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord) :
    PortHooks config oracle plan.toPortPlan :=
  hooks plan
    (fun reader data k j => readShare (reads reader data).records (reads reader data).memoryWeight
      k.val j.val)
    (fun writer data k z j => writeBits (writes writer data) k.val z.val j.val)

/-- **A protected word**: the protected-word mask $C$ that the verifier evaluates is nonzero at
`k`. Rust merges the protected intervals, so this is membership in one of them.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def IsProtected (config : ReadConfig) (k : ℕ) : Prop :=
  ∃ h : k < 2 ^ config.logKRam,
    (Tables.protectedMask config.protectedWords (⟨k, h⟩ : Fin (2 ^ config.logKRam)) : F128) ≠ 0

end BinaryJoltQed.Piop.Memory.Read.Epoch1
