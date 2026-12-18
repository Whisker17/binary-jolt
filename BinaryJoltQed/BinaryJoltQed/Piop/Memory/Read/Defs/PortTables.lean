import BinaryJoltQed.Piop.Memory.Read.Defs.Ports
import BinaryJoltQed.Piop.Memory.Read.Defs.Tables
import BinaryJoltQed.Run.Sound.Words

/-!
# The port tables of the memory read batch

With a nonempty port plan the occupied families read and write RAM beside the native accesses.
This file gives the port data that the batch reads from its oracles (`PortHooks`) and the RAM
history that includes the port writes. RAM before cycle $j$ is the strict-prefix history
$$M_j[k, i] = M_0[k, i] + \sum_{j' < j} \bigl(\mathrm{RamRa}[k, j']\,\mathrm{Store}[j']\,
\mathrm{Inc}[i, j'] + \sum_P \mathrm{WA}_P[k, i, j']\bigr),$$
so a port write is visible from the next cycle (`docs/arklib-model/mask3-ports.md`, item 2). The
read claim, the protected state $Z$, the final RAM and the output residual of a port plan are
derived from this history, and so are the honest opening values.

The comparison target of a family is derived from its records' old words: with the comparison
point $\rho_{0,P}$ over lane and record coordinates, the port coefficients $\beta_\pi$ and the
bit point $p$,
$z_{0,P} = \sum_x \mathrm{eq}(\rho_{0,P}, x) \sum_\pi \beta_\pi \widetilde V_\pi(x, p)$
(see `docs/arklib-model/mask3-ports.md`, item 3).

## Main definitions

* `PortHooks`, `emptyHooks`: the port data of a plan.
* `PortHooks.readTable`: the read share from the fixed contributions and fresh folds.
* `comparisonValue`, `PortHooks.target`: the comparison target from the old words.
* `portWrites`, `portRamVal`, `portRamFinal`, `portProtectedRamVal`, `portRamRead`,
  `portRamAt`: the RAM history with the port writes.
* `comparedHistoryBit`, `comparisonResidual`: the old bits read from RAM and their
  discrepancies with the recorded bits.
* `portOutputResidual`, `portWriteResidual`: the output residual of that history and the
  address-separated port-write residual.
* `combinedProtectionResidual`: the coefficient of the shared protection draw at each word.
* `portRamReadFactors`, `portOutputFactors`, `portMemberFactors`: the native terms of the members
  over that history.
* `portTrueValues`, `portEndpoints`: the seven true values over that history and the honest
  port endpoint values.

## References

* `crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic`
* `crates/binary-jolt-prover/src/stages/memory/ports.rs::draw_comparisons` at `9780f8d31a`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

-- CHECK: the hooks name the port tables; `reduce.ports` must authenticate them against the
-- committed records (`docs/arklib-model/mask3-ports.md`, items 1 to 5). Until then the
-- configured statements hold relative to these tables.
/-- **The port data of a port plan**, read from the oracle data:
* `oldWords`: for the comparing family at a position in comparison order, the selected and
  masked old word $V_\pi$ of each lane and record index $x$ and port $\pi$, bit by bit
  (`PortTable_P`, $\sum_{f \in C_\pi} s_f\,\mathrm{mask}_{f,\pi} V_{f,\pi}$);
* `comparedRead` and `virtualRead`: the contributions to an accessor's read-address share
  before the comparison draws and the folds;
* `writeTable`: the write-address share $\mathrm{WA}_P[k, i, j]$ of each writing family at RAM
  word $k$, bit $i$ and cycle $j$ (`RamPortPlan::writers`). It is part of the witness and does
  not depend on this batch's draws. -/
structure PortHooks (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan) where
  /-- The selected old words of the comparison at a position. -/
  oldWords : ℕ → (shape : ComparisonShape) → oracle.Data → Fin (2 ^ shape.pointBits) →
    Fin shape.ports → Fin 64 → F128
  /-- The selector times the lane mask and the address and cycle indicators, summed over
  comparing flavours for this lane, record and port. -/
  comparedRead : Fin (accessorCount plan) → (shape : ComparisonShape) → oracle.Data →
    Fin (2 ^ shape.pointBits) → Fin shape.ports →
    Fin (2 ^ config.logKRam) → Fin (2 ^ config.logT) → F128
  /-- The virtual reads at this word and cycle, with their weights from the bridge. -/
  virtualRead : Fin (accessorCount plan) → oracle.Data →
    Fin (2 ^ config.logKRam) → Fin (2 ^ config.logT) → F128
  /-- The write-address share of each writing family. -/
  writeTable : Fin (writerCount plan) → oracle.Data → Fin (2 ^ config.logKRam) → Fin 64 →
    Fin (2 ^ config.logT) → F128

/-- The port hooks of the empty plan, which has no comparison, accessor or writer. -/
def emptyHooks (config : ReadConfig) (oracle : OracleBundle) : PortHooks config oracle [] where
  oldWords _ _ _ _ _ _ := 0
  comparedRead index := Fin.elim0 index
  virtualRead index := Fin.elim0 index
  writeTable index := Fin.elim0 index

/-- **The comparison value** for the draws `draw` at the bit point $p$:
$\sum_x \mathrm{eq}(\rho, x) \sum_\pi \beta_\pi \widetilde V_\pi(x, p)$, with the old words
`words` (`RamReadPorts::draw_comparisons`, `z_{0,P} = Σ β_π eq(ρ, lane ‖ record) lift(old)`). -/
def comparisonValue (shape : ComparisonShape) (draw : ComparisonDraw shape) (p : Fin 6 → F128)
    (words : Fin (2 ^ shape.pointBits) → Fin shape.ports → Fin 64 → F128) : F128 :=
  ∑ index, Protocol.eq draw.1 (Protocol.bits index) *
    ∑ port, draw.2 port * mleAt p (words index port)

/-- The honest comparison target of the family at `position` for the draws `draw` at the bit
point $p$, from its old words. -/
def PortHooks.target {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (position : ℕ) (shape : ComparisonShape)
    (draw : ComparisonDraw shape) (p : Fin 6 → F128) (data : oracle.Data) : F128 :=
  comparisonValue shape draw p (hooks.oldWords position shape data)

/-- The comparison contribution at a position in the list of comparing families, before
the read fold. Only the point and port coefficients of that family enter the sum. The sent
target and register coefficients do not enter it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::access` -/
def comparisonRead (share : (shape : ComparisonShape) → Fin (2 ^ shape.pointBits) →
    Fin shape.ports → F128) :
    (shapes : List ComparisonShape) → PhasesOutcome shapes → ℕ → F128
  | [], _, _ => 0
  | shape :: _, outcome, 0 =>
    let draw := outcome.1.1
    ∑ index, Protocol.eq draw.1 (Protocol.bits index) *
      ∑ port, draw.2 port * share shape index port
  | _ :: rest, outcome, position + 1 => comparisonRead share rest outcome.2 position

/-- **The read-address share of one accessor at word $k$ and cycle $j$.** The comparison
fold multiplies the sum of the record contributions, each weighted by
$\mathrm{eq}(\rho_{0,P},x)\,\beta_\pi$ for its lane and record $x$ and port $\pi$.
The last fold multiplies the virtual reads. Counting the preceding
comparisons gives the same fold index as in `portTarget`, even when an earlier accessor reads
only virtually. Neither the writer address nor the protection coefficient enters a share.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def PortHooks.readTable {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (draws : PortDraws config.logKRam plan)
    (accessor : Fin (accessorCount plan)) (data : oracle.Data)
    (k : Fin (2 ^ config.logKRam)) (cycle : Fin (2 ^ config.logT)) : F128 :=
  let family := (accessorFamilies plan).get accessor
  let position := comparisonPosition plan accessor
  let folds := List.ofFn (protectionFolds plan draws.2)
  let share := fun shape index port => hooks.comparedRead accessor shape data index port k cycle
  let compared : (shapes : List ComparisonShape) → ComparisonOutcome shapes → F128
    | [], _ => 0
    | shape :: rest, outcome => comparisonRead share (shape :: rest) outcome position
  (if family.comparison.isSome then folds.getD position 0 * compared (portComparisons plan) draws.1
    else 0) +
    (if family.readsVirtually then
      folds.getD (portComparisons plan).length 0 * hooks.virtualRead accessor data k cycle
    else 0)

section History

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)

/-- $\sum_P \mathrm{WA}_P[k, i, j]$, the port writes to bit $i$ of word $k$ at cycle $j$. -/
def portWrites (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) :
    F128 :=
  ∑ writer, hooks.writeTable writer data k bit cycle

/-- The RAM state before cycle $j$ with the port writes: `Tables.ramVal` plus the port writes of
the earlier cycles. -/
def portRamVal (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) :
    F128 :=
  Tables.ramVal config.widths (readFieldTable bits) config.pub k bit cycle +
    ∑ earlier : Fin (2 ^ config.logT),
      (if earlier < cycle then 1 else 0) * portWrites config hooks data k bit earlier

/-- **The old bit selected from RAM by one comparison.** The index `laneRecord`
combines the lane and record coordinates, lane first. The read contribution includes
the same selector and lane mask as the corresponding entry of `PortHooks.oldWords`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def comparedHistoryBit (accessor : Fin (accessorCount plan)) (shape : ComparisonShape)
    (laneRecord : Fin (2 ^ shape.pointBits)) (port : Fin shape.ports) (bit : Fin 64) : F128 :=
  ∑ k, ∑ cycle, hooks.comparedRead accessor shape data laneRecord port k cycle *
    portRamVal config hooks bits data k bit cycle

/-- The discrepancy between one recorded old bit and the selected bit of the RAM
history. The comparison point, port coefficients and folds have yet to be drawn.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_table` at `9780f8d31a` -/
def comparisonResidual (accessor : Fin (accessorCount plan)) (shape : ComparisonShape)
    (laneRecord : Fin (2 ^ shape.pointBits)) (port : Fin shape.ports) (bit : Fin 64) : F128 :=
  hooks.oldWords (comparisonPosition plan accessor) shape data laneRecord port bit -
    comparedHistoryBit config hooks bits data accessor shape laneRecord port bit

/-- The RAM state after `count` cycles with the port writes, for a natural cycle count, as
`Run.Sound.ramAt`. -/
def portRamAt (k : Fin (2 ^ Tables.logKRam config.widths)) (bit : Fin 64) (count : ℕ) : F128 :=
  Run.Sound.ramAt config.widths (readFieldTable bits) config.pub k bit count +
    ∑ earlier : Fin (2 ^ config.logT),
      (if earlier.val < count then 1 else 0) * portWrites config hooks data k bit earlier

/-- The final RAM with the port writes: `Tables.ramFinal` plus every port write. -/
def portRamFinal (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) : F128 :=
  Tables.ramFinal config.widths (readFieldTable bits) config.pub k bit +
    ∑ cycle, portWrites config hooks data k bit cycle

/-- The protected state $Z$ that a port plan opens as `RamVal`: `portRamVal` plus $\gamma_p$
times the protected-word mask times the native stored increment, as `Tables.protectedRamVal`. -/
def portProtectedRamVal (γp : F128) (k : Fin (2 ^ config.logKRam)) (bit : Fin 64)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  portRamVal config hooks bits data k bit cycle +
    γp * Tables.protectedMask config.protectedWords k *
      Tables.store config.widths (readFieldTable bits) config.pub cycle *
      Tables.incTable (readFieldTable bits) bit cycle

/-- The value read at each cycle with the port writes:
$\sum_k \mathrm{RamRa}[k, j]\,M_j[k, i]$. -/
def portRamRead (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) : F128 :=
  ∑ k, Tables.ramRa config.widths (readFieldTable bits) k cycle *
    portRamVal config hooks bits data k bit cycle

/-- The output residual with the port writes at the bit point $p$:
$\mathrm{IoMask}(k)(\widetilde{M}_{\rm final}(k, p) + \widetilde{\mathrm{ValIo}}(k, p))$. -/
def portOutputResidual (p : Fin 6 → F128) (k : Fin (2 ^ config.logKRam)) : F128 :=
  Tables.ioMask config.widths config.pub k *
    mleAt p fun bit =>
      portRamFinal config hooks bits data k bit + Tables.valIo config.widths config.pub k bit

/-- **The address-separated port-write residual** of word $k$ at the bit point $p$ and the cycle
point $r_3$: $C(k) \sum_j \mathrm{eq}(r_3, j) \sum_P \widetilde{\mathrm{WA}}_P(k, p, j)$. The read
member weighs it by $\gamma_p\,\mathrm{eq}(q, k)$ and sums over $k$, so with $q$ drawn after
$p$ and $r_3$, equal changes at two protected words cannot cancel
(`docs/arklib-model/mask3-ports.md`, item 5). -/
def portWriteResidual (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (k : Fin (2 ^ config.logKRam)) : F128 :=
  Tables.protectedMask config.protectedWords k *
    twoPartValue p r₃ fun bit cycle => portWrites config hooks data k bit cycle

/-- **The protection residual at word $k$.** The native term is constant in $k$. Both
terms have coefficient $\gamma_p$, so the writer address $q$ tests the extension of their
sum. They can be separated on Boolean cycles once the write supports are disjoint.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
def combinedProtectionResidual (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (k : Fin (2 ^ config.logKRam)) : F128 :=
  twoPartValue p r₃ (protectedResidual config bits) +
    portWriteResidual config hooks data p r₃ k

/-- The RAM read factors of `ramReadFactors` over the history with the port writes. -/
def portRamReadFactors (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (γp : F128) :
    Fin 3 → BooleanPoint config → F128 :=
  ![fun point => Protocol.eq r₃ (Protocol.bits (cycleIndex point)),
    fun point => Tables.ramRa config.widths (readFieldTable bits) (addressIndex point)
      (cycleIndex point),
    fun point => mleAt p fun bit =>
      portProtectedRamVal config hooks bits data γp (addressIndex point) bit (cycleIndex point)]

/-- The output-check factors of `outputFactors` over the history with the port writes. -/
def portOutputFactors (p : Fin 6 → F128) (τ : Fin config.logKRam → F128) :
    Fin 3 → BooleanPoint config → F128 :=
  ![fun point => Protocol.eq τ (Protocol.bits (addressIndex point)) * cycleZero point,
    fun point => Tables.ioMask config.widths config.pub (addressIndex point),
    fun point => mleAt p fun bit =>
      portRamFinal config hooks bits data (addressIndex point) bit +
        Tables.valIo config.widths config.pub (addressIndex point) bit]

/-- The native terms of the three members over the history with the port writes: the registers
factors, `portRamReadFactors` and `portOutputFactors`. -/
def portMemberFactors (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128) :
    Fin 3 → Fin 3 → BooleanPoint config → F128 :=
  ![registersFactors config bits p r₃ γ, portRamReadFactors config hooks bits data p r₃ γp,
    portOutputFactors config hooks bits data p τ]

/-- **The seven true values over the history with the port writes**: those of `trueValues`, with
`ramVal` read from `portProtectedRamVal` and `ramFinal` from `portRamFinal`. These are the honest
prover's messages for a port plan, and `memory.value` must read the same history. -/
def portTrueValues (p : Fin 6 → F128) (γp : F128) (aRam : Fin config.logKRam → F128)
    (r₄ : Fin config.logT → F128) : ReadValues :=
  let native := trueValues config bits p γp aRam r₄
  { native with
    ramVal := threePartValue aRam p r₄ (portProtectedRamVal config hooks bits data γp)
    ramFinal := twoPartValue aRam p (portRamFinal config hooks bits data) }

end History

/-- The honest port endpoint values at the round point $(a_{\rm ram}, r_4)$: the folded
read-address share of each accessor at $(a_{\rm ram}, r_4)$, then the write-address share of
each writer at $(a_{\rm ram}, p, r_4)$. -/
def portEndpoints (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (data : oracle.Data) (p : Fin 6 → F128)
    (draws : PortDraws config.logKRam plan) (aRam : Fin config.logKRam → F128)
    (r₄ : Fin config.logT → F128) : Fin (endpointCount plan) → F128 :=
  Fin.append (fun accessor => twoPartValue aRam r₄ (hooks.readTable draws accessor data))
    (fun writer => threePartValue aRam p r₄ (hooks.writeTable writer data))

end BinaryJoltQed.Piop.Memory.Read
