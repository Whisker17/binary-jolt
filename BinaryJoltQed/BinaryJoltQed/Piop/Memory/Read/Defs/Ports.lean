import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# The port plan of the memory read batch

Under mask 3 the memory read batch also reduces the RAM claims of the occupied port families
(`docs/arklib-model/mask3-ports.md`, items 3 to
5). The occupancy is a parameter of the batch, `PortPlan`, independent of any hosted-member list.
This file gives the plan as data, the counts derived from it, and the types of the draws that the
plan adds. The empty plan is the RV64I batch: it adds no draw, no message and no term.

For each comparing family the verifier draws a point $\rho_{0,P}$ and one coefficient
$\beta_\pi$ per participating port, and the prover answers with the folded target $z_{0,P}$,
which the transcript absorbs before the next family's draws. These comparison phases come after
the output-check point $\tau$ and before the register coefficients $\gamma$, so they split the
native joint draw of $(\tau, \gamma)$ into two phases. With a nonempty plan the protection phase
draws the writer address $q$ when some family writes, then $\gamma_p$, then one fold per
comparing family and one for the bridge target $c_{\rm mem}$ when some family reads virtually.

## Main definitions

* `ComparisonShape`, `PortFamily`, `PortPlan`: the occupancy.
* `portComparisons`, `accessorCount`, `writerCount`, `memoryReads`, `foldCount`, `writerBits`,
  `endpointCount`: the counts derived from a plan.
* `OutputDraw`, `ComparisonDraw`, `PhasesOutcome`, `ComparisonOutcome`, `ProtectionDraw`,
  `PortDraws`: the types of the draws and of the comparison phases' results.
* `outputPoint`, `registerCoefficients`, `comparisonTargets`, `protectionCoefficient`,
  `writerAddress`, `protectionFolds`, `portTarget`: what the protocol reads from them.

## References

* `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan`
* `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a`
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups`
-/

namespace BinaryJoltQed.Piop.Memory.Read

open BinaryJoltQed.Verifier.Transcript

/-- The draws of one comparing family: $\nu_P + n_P$ point coordinates (`pointBits`, lane
coordinates then record coordinates) and one coefficient per participating port (`ports`).
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortComparison` at `9780f8d31a` -/
structure ComparisonShape where
  /-- $\nu_P + n_P$: the coordinates of $\rho_{0,P}$. -/
  pointBits : ℕ
  /-- The participating ports, one $\beta_\pi$ each. -/
  ports : ℕ

/-- One occupied port family: its comparison, if it has one, whether it reads through the
bridge's memory part $c_{\rm mem}$, and whether it writes.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortFamily` -/
structure PortFamily where
  /-- The family's record-side old-word comparison. -/
  comparison : Option ComparisonShape
  /-- The family reads an old word through $c_{\rm mem}$ (`RamPortFamily::reads_virtually`). -/
  readsVirtually : Bool
  /-- The family writes RAM, and opens a write-address share $\mathrm{WA}_P$. -/
  writes : Bool

/-- The occupied port families of the batch in key order. The RV64I batch has the empty plan. -/
abbrev PortPlan := List PortFamily

/-- The comparisons of the comparing families, in key order. -/
def portComparisons (plan : PortPlan) : List ComparisonShape :=
  plan.filterMap PortFamily.comparison

/-- The families that open a read-address share $\mathrm{RA}_P$: the comparing families and the
families that read virtually (`RamPortPlan::accessors`). -/
def accessorFamilies (plan : PortPlan) : PortPlan :=
  plan.filter fun family => family.comparison.isSome || family.readsVirtually

/-- The number of read-address openings, one per accessor family. -/
def accessorCount (plan : PortPlan) : ℕ :=
  (accessorFamilies plan).length

/-- The position of a comparing accessor among the comparison targets. Only preceding
accessors with comparisons occupy a slot before this one. -/
def comparisonPosition (plan : PortPlan) (accessor : Fin (accessorCount plan)) : ℕ :=
  (portComparisons ((accessorFamilies plan).take accessor.val)).length

/-- The families that write and open a write-address share $\mathrm{WA}_P$
(`RamPortPlan::writers`). -/
def writerCount (plan : PortPlan) : ℕ :=
  (plan.filter PortFamily.writes).length

/-- One when some family reads virtually, so that the bridge target $c_{\rm mem}$ joins the
batch with its own fold, and zero otherwise (`RamReadPorts::read_memory`). -/
def memoryReads (plan : PortPlan) : ℕ :=
  if plan.any PortFamily.readsVirtually then 1 else 0

/-- The protection folds: one per comparing family, then one for $c_{\rm mem}$
(`RamReadPorts::draw_folds`). -/
def foldCount (plan : PortPlan) : ℕ :=
  (portComparisons plan).length + memoryReads plan

/-- The coordinates of the writer address $q$: all $a$ address coordinates when some family
writes, none otherwise (`RamReadPorts::draw_address`). -/
def writerBits (plan : PortPlan) (addressBits : ℕ) : ℕ :=
  if plan.any PortFamily.writes then addressBits else 0

/-- The port endpoint values that the prover sends after the seven native values: one
$\mathrm{RA}_P(a_{\rm ram}, r_4)$ per accessor family, then one
$\mathrm{WA}_P(a_{\rm ram}, p, r_4)$ per writing family.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingOutputClaims` -/
def endpointCount (plan : PortPlan) : ℕ :=
  accessorCount plan + writerCount plan

/-- The first draw of the batch: the output-check point $\tau$ and the register coefficients
$\gamma$ together when no family compares, as the native `Output` phase draws them, and $\tau$
alone otherwise. -/
def OutputDraw (addressBits : ℕ) : List ComparisonShape → Type
  | [] => (Fin addressBits → F128) × (Fin 3 → F128)
  | _ :: _ => Fin addressBits → F128

/-- The draws of the comparison phase of one family: $\rho_{0,P}$ and the $\beta_\pi$. -/
abbrev ComparisonDraw (shape : ComparisonShape) : Type :=
  (Fin shape.pointBits → F128) × (Fin shape.ports → F128)

/-- The results of the comparison phases of the families `shapes`, followed by the register
coefficients $\gamma$ that the `RegisterRead` phase draws after the last absorbed target: each
family's draws and its target $z_{0,P}$, then $\gamma$. -/
def PhasesOutcome : List ComparisonShape → Type
  | [] => Fin 3 → F128
  | shape :: rest => (ComparisonDraw shape × F128) × PhasesOutcome rest

/-- The results of the comparison phases of a plan: nothing without a comparison, since $\gamma$
is then part of the first draw, and `PhasesOutcome` otherwise. -/
def ComparisonOutcome : List ComparisonShape → Type
  | [] => Unit
  | shape :: rest => PhasesOutcome (shape :: rest)

/-- The draw of the protection phase: $\gamma_p$ alone for the empty plan, and otherwise the
writer address $q$ (`writerBits` coordinates), $\gamma_p$ and the folds.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
def ProtectionDraw (addressBits : ℕ) : PortPlan → Type
  | [] => F128
  | family :: families =>
    (Fin (writerBits (family :: families) addressBits) → F128) × F128 ×
      (Fin (foldCount (family :: families)) → F128)

/-- The output-check point $\tau$ of the first draw. -/
def outputPoint {addressBits : ℕ} :
    (shapes : List ComparisonShape) → OutputDraw addressBits shapes → Fin addressBits → F128
  | [], draw => draw.1
  | _ :: _, draw => draw

/-- The register coefficients $\gamma$ at the end of the comparison phases. -/
def phasesRegister : (shapes : List ComparisonShape) → PhasesOutcome shapes → Fin 3 → F128
  | [], γ => γ
  | _ :: rest, outcome => phasesRegister rest outcome.2

/-- The register coefficients $\gamma$: from the first draw without a comparison, and from the
`RegisterRead` phase after the comparisons otherwise. -/
def registerCoefficients {addressBits : ℕ} :
    (shapes : List ComparisonShape) → OutputDraw addressBits shapes → ComparisonOutcome shapes →
      Fin 3 → F128
  | [], draw, _ => draw.2
  | shape :: rest, _, outcome => phasesRegister (shape :: rest) outcome

/-- The targets $z_{0,P}$ that the prover sent in the comparison phases, in family order. -/
def phasesTargets : (shapes : List ComparisonShape) → PhasesOutcome shapes → List F128
  | [], _ => []
  | _ :: rest, outcome => outcome.1.2 :: phasesTargets rest outcome.2

/-- The targets $z_{0,P}$ of the comparison phases, in family order. -/
def comparisonTargets : (shapes : List ComparisonShape) → ComparisonOutcome shapes → List F128
  | [], _ => []
  | shape :: rest, outcome => phasesTargets (shape :: rest) outcome

/-- The protection coefficient $\gamma_p$ of the protection draw. -/
def protectionCoefficient {addressBits : ℕ} :
    (plan : PortPlan) → ProtectionDraw addressBits plan → F128
  | [], γp => γp
  | _ :: _, draw => draw.2.1

/-- The writer address $q$ of the protection draw, on all $a$ address coordinates. It is drawn
only when some family writes; the coordinates that were not drawn read as zero, and no term
reads them, since only writing families carry the factor $\mathrm{eq}(q, k)$. -/
def writerAddress {addressBits : ℕ} :
    (plan : PortPlan) → ProtectionDraw addressBits plan → Fin addressBits → F128
  | [], _ => fun _ => 0
  | family :: families, draw => fun index =>
    if h : index.val < writerBits (family :: families) addressBits then draw.1 ⟨index.val, h⟩
    else 0

/-- The folds of the protection draw: one per comparing family, then one for $c_{\rm mem}$. -/
def protectionFolds {addressBits : ℕ} :
    (plan : PortPlan) → ProtectionDraw addressBits plan → Fin (foldCount plan) → F128
  | [], _ => fun _ => 0
  | _ :: _, draw => draw.2.2

/-- The draws that the port terms read: the comparison phases and the protection draw. -/
abbrev PortDraws (addressBits : ℕ) (plan : PortPlan) : Type :=
  ComparisonOutcome (portComparisons plan) × ProtectionDraw addressBits plan

/-- The port target $z_{\rm port} = \sum_c \gamma_c z_{0,c} + \gamma_{\rm mem} c_{\rm mem}$ that
the RAM read member adds to its claim, for the folds of `draws`, the sent targets and the bridge
target `memoryTarget` (`RamReadPorts::targets`). It is zero for the empty plan, which has no fold. -/
def portTarget {addressBits : ℕ} (plan : PortPlan) (draws : PortDraws addressBits plan)
    (memoryTarget : Fin (memoryReads plan) → F128) : F128 :=
  let targets := comparisonTargets (portComparisons plan) draws.1
  ∑ index : Fin (foldCount plan), protectionFolds plan draws.2 index *
    if index.val < targets.length then targets.getD index.val 0
    else (List.ofFn memoryTarget).getD (index.val - targets.length) 0

end BinaryJoltQed.Piop.Memory.Read
