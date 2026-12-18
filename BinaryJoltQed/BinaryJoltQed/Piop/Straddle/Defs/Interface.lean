import BinaryJoltQed.Piop.Memory.Value.Defs.Records
import BinaryJoltQed.Piop.Straddle.Defs.Records

/-!
# Public claims and witness projections for straddling accesses

The verifier keeps the points, draws and reported values. The prover computes the columns of
each member from the same oracle data. In particular the transcript contains the reported link
and comparison targets even when they disagree with the committed records.

## Main definitions

* `PortConfig`, `LinkVector`, `RouterClaims`: the common oracle and the router's public data.
* `LinkInput.recordLink`: the claim and draws of one family for the record reduction.
* `ComparisonPrefix`, `ComparisonPrefix.append`: the targets in comparison order.
* `ReadInput`, `ValueInput`: the inputs of the two RAM members.
* `LinkInput.linkMember`, `ReadInput.readMember`, `ValueInput.valueMember`: the three
  Sum-check summands over the host oracle.

## Main results

The statements in `Statements.lean` relate these projections to the member languages.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open Interactive Sumcheck Verifier.Transcript

/-- The dimensions, public protection mask and projections of the committed witness. The host
supplies the same oracle bundle for every member. The link and the RAM history read the same
increments and the same records.
`crates/binary-jolt-verifier/src/statement/ports.rs::FamilyDescriptor::key_port_plan` -/
structure PortConfig where
  /-- The occupied families in comparison order. -/
  plan : Occupancy
  /-- Admission fixes the dimensions, the public initial RAM and the protected words. -/
  admitted : Verifier.Admitted
  /-- The record cube dimension of each family. -/
  recordBits : Family → ℕ
  /-- The host's oracle bundle. -/
  Oracle : OracleBundle
  /-- The native RAM accesses from the committed data. -/
  accesses : Oracle.Data → Fin (2 ^ admitted.logT) → NativeAccess
  /-- The committed records of each occupied family. -/
  records : Oracle.Data → (port : Fin plan.readers) →
    Fin (2 ^ recordBits (plan.family port)) → Option Rv64i.StraddleRecord
  /-- The access kind code at each cycle. -/
  code : Oracle.Data → Fin (2 ^ admitted.logT) → F128
  /-- The relative byte address at each cycle. -/
  address : Oracle.Data → Fin (2 ^ admitted.logT) → BitVec 64
  /-- The old destination value at each cycle. -/
  rdPre : Oracle.Data → Fin (2 ^ admitted.logT) → BitVec 64

/-- The number of address bits in the admitted RAM layout. -/
abbrev PortConfig.logK (config : PortConfig) := config.admitted.logKRam

/-- The number of cycle bits in the public statement. -/
abbrev PortConfig.logT (config : PortConfig) := config.admitted.logT

/-- The intervals of protected words that admission computed. -/
abbrev PortConfig.protectedWords (config : PortConfig) := config.admitted.protectedWords

/-- The execution starts from the admitted input and program image. Only the accesses and
records depend on the witness.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def PortConfig.trace (config : PortConfig) (data : config.Oracle.Data) :
    PortTrace config.plan config.logK config.logT config.recordBits :=
  ⟨config.admitted.pub.initialRam, config.accesses data, config.records data⟩

/-- The cycle words for the router's link members. -/
def PortConfig.cycles (config : PortConfig) (data : config.Oracle.Data)
    (cycle : Fin (2 ^ config.logT)) : LinkCycle :=
  ⟨config.code data cycle, config.address data cycle, config.rdPre data cycle,
    ((config.trace data).accesses cycle).inc⟩

/-- The RAM read shape of this plan. -/
abbrev PortConfig.shape (config : PortConfig) :=
  straddleShape config.plan config.logK config.logT

/-- The indices of occupied families, in load-before-store order. -/
abbrev PortConfig.Port (config : PortConfig) := Fin config.plan.readers

/-- The number of record bits at one position in the plan. -/
abbrev PortConfig.width (config : PortConfig) (port : config.Port) :=
  config.recordBits (config.plan.family port)

/-- The link phase draws three coefficients and a record point per occupied family.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
abbrev LinkVector (config : PortConfig) :=
  (port : config.Port) → (Fin 3 → F128) × (Fin (config.width port) → F128)

/-- The public inputs of the router's straddle links. Each target still requires a
record-side check after the router verifies the cycle side.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
structure LinkInput (config : PortConfig) where
  /-- The bit point from the slot router. -/
  bitPoint : Fin 6 → F128
  /-- The link coefficients and record points. -/
  links : LinkVector config
  /-- The reported link values. -/
  targets : config.Port → F128

/-- The cycle router appends its final point, link openings and native read claim to the inputs.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
structure RouterClaims (config : PortConfig) extends LinkInput config where
  /-- The cycle router's final point. -/
  cycle : FixedPoint config.logT 0
  /-- The openings projected from the router wire for each occupied family. -/
  openings : (port : config.Port) → LinkWire (config.plan.family port)
  /-- The native RAM read claim. -/
  ramRead : F128

/-- A comparison challenge consists of the lane and record coordinates followed by the
coefficient of the single port. -/
abbrev ComparisonVector (recordBits : ℕ) := (Fin (recordBits + 1) → F128) × F128

/-- The draws and targets already absorbed when the verifier has finished `count` comparisons.
The next family cannot change an earlier target.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
structure ComparisonPrefix (config : PortConfig) (count : ℕ) where
  /-- The claims from the cycle router. -/
  router : RouterClaims config
  /-- Each completed comparison's draws and the target that the prover sent. -/
  reports : (port : config.Port) → port.val < count → ComparisonDraw (config.width port) × F128

variable {config : PortConfig}

/-- The honest link targets at the drawn coefficients and record points, in family order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def linkTargets (config : PortConfig) (bitPoint : Fin 6 → F128) (links : LinkVector config)
    (data : config.Oracle.Data) (port : config.Port) : F128 :=
  recordLinkSum (config.plan.family port) (LinkCoefficients.ofVector (links port).1)
    bitPoint (links port).2 ((config.trace data).records port)

/-- The inputs of one family's link table in the record reduction. The two families may have
different record dimensions and always use separately drawn coefficients.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
structure RecordLink (config : PortConfig) (family : Family) where
  /-- The coefficients of kind, address and value for this family. -/
  coefficients : LinkCoefficients
  /-- The family's record point. -/
  linkPoint : Fin (config.recordBits family) → F128
  /-- The link target that the prover reported to the router. -/
  linkValue : F128

/-- Retrieve the draws and reported target by family. An absent family has no link claim.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def LinkInput.recordLink (input : LinkInput config) (family : Family) :
    Option (RecordLink config family) :=
  (List.finRange config.plan.readers).findSome? fun port =>
    if hFamily : config.plan.family port = family then
      some ⟨LinkCoefficients.ofVector (input.links port).1,
        hFamily ▸ (input.links port).2, input.targets port⟩
    else none

/-- The link columns for a single family, projected from the common witness. -/
def LinkInput.columns (claims : LinkInput config) (data : config.Oracle.Data)
    (port : config.Port) :=
  linkColumnsOf (config.cycles data) ((config.trace data).records port)
    (claims.links port).2 claims.bitPoint

/-- Start the comparisons with the reported link targets and openings still present. -/
def RouterClaims.startComparisons (claims : RouterClaims config) : ComparisonPrefix config 0 :=
  ⟨claims, fun _ hEarlier => False.elim (Nat.not_lt_zero _ hEarlier)⟩

/-- Append the current family's draws and reported target before the next comparison. -/
def ComparisonPrefix.append (port : config.Port) (previous : ComparisonPrefix config port.val)
    (vector : ComparisonVector (config.width port)) (target : F128) :
    ComparisonPrefix config (port.val + 1) where
  router := previous.router
  reports earlier hEarlier :=
    if hSame : earlier = port then
      hSame.symm ▸ ((⟨vector.1, vector.2⟩ : ComparisonDraw (config.width port)), target)
    else previous.reports earlier (lt_of_le_of_ne (Nat.le_of_lt_succ hEarlier) (mt Fin.ext hSame))

/-- The public data just before the protection phase. -/
abbrev Comparisons (config : PortConfig) := ComparisonPrefix config config.plan.readers

/-- The draws of each completed comparison. -/
def comparisonDraws (claims : Comparisons config) (port : config.Port) :=
  (claims.reports port port.isLt).1

/-- The sent target of each completed comparison. -/
def comparisonTargets (claims : Comparisons config) (port : config.Port) :=
  (claims.reports port port.isLt).2

/-- The public input after the protection phase. -/
structure ReadInput (config : PortConfig) where
  /-- The router claims, comparisons and reported targets. -/
  claims : Comparisons config
  /-- The address coordinates, if any, followed by the protection coefficient and read folds. -/
  vector : ProtectionVector config.plan config.logK

/-- The read summand's parameters. A reader-only plan has no address challenge. -/
def ReadInput.draws (input : ReadInput config) : ProtectionDraws config.logK config.plan.readers :=
  ProtectionVector.draws (plan := config.plan) (logK := config.logK) input.vector

/-- The read columns from the same records and history used in the comparisons. -/
def ReadInput.columns (input : ReadInput config) (data : config.Oracle.Data) :=
  readColumnsOf (config.trace data) config.protectedWords (comparisonDraws input.claims)
    input.draws input.claims.router.bitPoint

/-- The native read claim plus the folded targets, including any incorrect report.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::targets` -/
def ReadInput.target (input : ReadInput config) : F128 :=
  input.claims.router.ramRead +
    ∑ port, input.draws.folds port * comparisonTargets input.claims port

/-- The reported RAM openings at the end of the read batch. The value check uses both the
protected value and the final RAM claim. The other openings remain pending.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Output` -/
structure ValueInput (config : PortConfig) where
  /-- The public inputs of the read check. -/
  read : ReadInput config
  /-- The final address and cycle point of the read check. -/
  point : FixedPoint (config.logK + config.logT) 0
  /-- The read member's reported openings, including the protected value. -/
  openings : ReadOpenings config.plan.readers config.plan.writers
  /-- The reported final RAM value. -/
  ramFinal : F128

/-- Append the read member's openings and the host's final RAM claim. The verifier computes
the initial value from the public memory at the reported point.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Output` -/
def ReadInput.withOpenings (input : ReadInput config)
    (output : FixedPoint (config.logK + config.logT) 0 ×
      ReadOpenings config.plan.readers config.plan.writers)
    (ramFinal : F128) : ValueInput config :=
  ⟨input, output.1, output.2, ramFinal⟩

/-- The RAM address at which the value check opens the history. -/
def ValueInput.address (input : ValueInput config) : Fin config.logK → F128 :=
  readAddressPoint config.shape input.point.point

/-- The value coefficients in Rust order and the protection weight recomputed at the address.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::output` -/
def ValueInput.challenges (input : ValueInput config) (coefficients : Fin 2 → F128) :
    ValueChallenges config.logT :=
  ⟨readCyclePoint config.shape input.point.point, coefficients 0, coefficients 1,
    input.read.draws.coefficient * tableValue (maskTable config.logK config.protectedWords)
      input.address⟩

/-- The public initial RAM evaluated at the same address and bit points as the read opening.
The host's evaluation uses only the admitted public rows.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def ValueInput.initialMemory (input : ValueInput config) : F128 :=
  Memory.Value.initialMemoryAt (Memory.Value.ValueConfig.native config.admitted)
    input.address input.read.claims.router.bitPoint

/-- The RAM member combines two reported values with the public initial evaluation.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
def ValueInput.target (input : ValueInput config) (coefficients : Fin 2 → F128) : F128 :=
  coefficients 0 * (input.openings.value + input.initialMemory) +
    coefficients 1 * (input.ramFinal + input.initialMemory)

/-- The cycle router's link summand over the shared witness. Each round fixes a coordinate
of the projected polynomial and leaves the committed data unchanged. -/
def LinkInput.linkMember (claims : LinkInput config) (port : config.Port) :
    Summand F128 2 :=
  let member := linkSummand config.logT (config.plan.family port)
    (LinkCoefficients.ofVector (claims.links port).1)
  { Stmt := member.Stmt
    Oracle := fun _ => config.Oracle
    poly := fun fixed data => member.poly fixed (claims.columns data port)
    fixStmt := member.fixStmt
    fixOracle := fun _ => OracleMap.id _
    poly_fix := fun challenge fixed data =>
      member.poly_fix challenge fixed (claims.columns data port) }

/-- The read member uses the router's cycle point and the joint protection draw. -/
def ReadInput.challenges (input : ReadInput config) : ReadChallenges config.shape :=
  ReadChallenges.ofDraws config.shape input.claims.router.cycle.point input.draws

/-- The RAM read summand over the shared witness. The projection includes exactly the
comparisons and write tables of this plan. -/
def ReadInput.readMember (input : ReadInput config) : Summand F128 3 :=
  let member := readSummand config.shape config.protectedWords input.challenges
  { Stmt := member.Stmt
    Oracle := fun _ => config.Oracle
    poly := fun fixed data => member.poly fixed (input.columns data)
    fixStmt := member.fixStmt
    fixOracle := fun _ => OracleMap.id _
    poly_fix := fun challenge fixed data => member.poly_fix challenge fixed (input.columns data) }

/-- The value columns at the address and bit points of the read check. -/
def ValueInput.columns (input : ValueInput config) (data : config.Oracle.Data) :=
  valueColumnsAt (config.trace data) input.address input.read.claims.router.bitPoint

/-- The RAM value summand over the shared witness. The initial and final states use the
same native and port increments as the read member. -/
def ValueInput.valueMember (input : ValueInput config) (coefficients : Fin 2 → F128) :
    Summand F128 4 :=
  let member := valueSummand config.logT config.plan.writers (input.challenges coefficients)
  { Stmt := member.Stmt
    Oracle := fun _ => config.Oracle
    poly := fun fixed data => member.poly fixed (input.columns data)
    fixStmt := member.fixStmt
    fixOracle := fun _ => OracleMap.id _
    poly_fix := fun challenge fixed data => member.poly_fix challenge fixed (input.columns data) }

/-- The value member appends its final cycle point and openings. The earlier reports remain
available for the record reduction.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_with_advice` -/
structure ValueOutput (config : PortConfig) where
  /-- The public record before the value fold. -/
  input : ValueInput config
  /-- The coefficients of the two RAM claims. -/
  coefficients : Fin 2 → F128
  /-- The value member's final cycle point. -/
  cycle : FixedPoint config.logT 0
  /-- The native and port openings at that cycle. -/
  openings : ValueOpenings config.plan.writers

end BinaryJoltQed.Piop.Straddle
