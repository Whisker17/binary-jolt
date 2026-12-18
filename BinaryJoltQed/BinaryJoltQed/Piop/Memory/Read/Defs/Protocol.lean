import BinaryJoltQed.Piop.Memory.Read.Defs.Interface
import BinaryJoltQed.Piop.Memory.Read.Defs.Summand

/-!
# The memory read batch as a protocol

`protocol` is the memory read batch (paper batch 3: register and RAM reads plus the output
check) as an ArkLib oracle reduction, with the message and challenge types of
`memoryReadProtocolSpec`. It reduces the four read claims at $(p, r_3)$, the protected-write
residual at $(p, r_3)$ and the output residual at $p$ to seven claims about opening values at
points made from $p$ and the round point $(a_{\rm ram}, r_4)$, on the same witness table.

`configuredProtocol` is the batch for a port plan (`Defs/Ports.lean`): it adds the comparison
phases, the writer address, the folds, the port terms of the RAM read member and the port
endpoint values. The batch hosts no member of another batch
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` passes no
hosted member).

## Main definitions

* `pointAddress`, `pointCycle`: the parts $a_{\rm ram}$ and $r_4$ of the round point.
* `registerPlacementWeight`, `outputPlacementWeight`: the scales of the members that do not span
  the batch.
* `terminalClaim`: the final claim that the seven values determine.
* `nativeProtocol`: the batch over any oracles that hold the witness table, one line per move.
* `protocol`: the batch over the witness table.
* `comparisonPhasesProtocol`, `comparisonsProtocol`, `sendValues`: the comparison phases and the endpoint
  messages of a port plan.
* `portRamClaim`: the endpoint values' part of the final claim.
* `portProtocol`, `configuredProtocol`: the batch for a port plan.

## Main results

* `configuredProtocol_native`: the empty plan over the witness table gives `protocol`.

## References

* `sections/04_piop.tex`, batch 3 ("register and RAM reads plus output check").
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The address point $a_{\rm ram}$: the first $a$ round challenges. -/
def pointAddress {config : ReadConfig}
    (point : FixedChallenges (config.logKRam + config.logT) 0) :
    Fin config.logKRam → F128 :=
  fun index => point.val.getD index.val 0

/-- The cycle point $r_4$: the last $t$ round challenges. -/
def pointCycle {config : ReadConfig}
    (point : FixedChallenges (config.logKRam + config.logT) 0) : Fin config.logT → F128 :=
  fun index => point.val.getD (config.logKRam + index.val) 0

/-- The round point as each member's statement records it after the last round. All three
members fix the same challenges. -/
abbrev RoundPoints (config : ReadConfig) :=
  Fin 3 → FixedChallenges (config.logKRam + config.logT) 0

/-- The oracles of the batched summand: one copy of the batch's oracles for each member. -/
abbrev MemberTables (oracle : OracleBundle) := OracleBundle.indexed fun _ : Fin 3 => oracle

/-- The registers scale $\prod_{j < a - 5}(1 + (a_{\rm ram})_j)$, the multilinear extension of
`lowAddressZero` at $a_{\rm ram}$ in characteristic two
(`Verifier.Stages.Memory.Read.registersScale`). -/
def registerPlacementWeight {config : ReadConfig} (aRam : Fin config.logKRam → F128) : F128 :=
  ∏ index : Fin config.logKRam,
    if index.val < config.logKRam - 5 then 1 + aRam index else 1

/-- The output-check scale $\prod_{i < t}(1 + (r_4)_i)$, the multilinear extension of
`cycleZero` at $r_4$ (`Verifier.Stages.Memory.Read.outputScale`). -/
def outputPlacementWeight {config : ReadConfig} (r₄ : Fin config.logT → F128) : F128 :=
  ∏ index, (1 + r₄ index)

/-- **The final claim of the batch at the seven values.** With $e = \mathrm{eq}(r_3, r_4)$ it is
$\beta_R s_R e (\gamma_1 \mathrm{Rs1Ra} + \gamma_2 \mathrm{Rs2Ra} + \gamma_3 \mathrm{RdWa})
\mathrm{RegistersVal} + \beta_M e \cdot \mathrm{RamRa} \cdot \mathrm{RamVal} +
\beta_O s_O \mathrm{eq}(\tau, a_{\rm ram}) \widetilde{\mathrm{IoMask}}(a_{\rm ram})
(\mathrm{RamFinal} + \widetilde{\mathrm{ValIo}}(a_{\rm ram}, p))$, with the placement weights
$s_R$ and $s_O$. The I/O mask and words are public, so the verifier computes their extensions.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def terminalClaim (config : ReadConfig) (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (τ : Fin config.logKRam → F128) (γ β : Fin 3 → F128) (aRam : Fin config.logKRam → F128)
    (r₄ : Fin config.logT → F128) (values : ReadValues) : F128 :=
  let cycleWeight := Protocol.eq r₃ r₄
  β 0 * (registerPlacementWeight aRam * cycleWeight *
      (γ 0 * values.rs1Ra + γ 1 * values.rs2Ra + γ 2 * values.rdWa) * values.registersVal) +
    β 1 * (cycleWeight * values.ramRa * values.ramVal) +
    β 2 * (outputPlacementWeight r₄ * Protocol.eq τ aRam *
      mleAt aRam (Tables.ioMask config.widths config.pub) *
      (values.ramFinal + twoPartValue aRam p (Tables.valIo config.widths config.pub)))

/-- **The memory read batch over the oracles `oracle`** for the public configuration
`config`, with $a$ = `config.logKRam` address variables and $t$ = `config.logT` cycle
variables. The input is the four read claims at $(p, r_3)$, and `bitsOf` reads the witness table
from the attached oracles.

1. The verifier draws the output-check point $\tau \in \mathbb{F}_{2^{128}}^a$ and the register
   coefficients $\gamma \in \mathbb{F}_{2^{128}}^3$.
2. The verifier draws the protection coefficient $\gamma_p$.
3. The verifier draws the batching coefficients $\beta \in \mathbb{F}_{2^{128}}^3$. The batched
   claim is $\beta_R(\gamma_1 \mathrm{rs1} + \gamma_2 \mathrm{rs2} + \gamma_3 \mathrm{rdPre}) +
   \beta_M \mathrm{ramRead} + \beta_O \cdot 0$ about the sum of the members (`members`) weighted
   by $\beta$.
4. Sum-check runs for $a + t$ rounds of degree 3 (`cubicCodec`), ending at the round point
   $(a_{\rm ram}, r_4)$ with claimed sum $s$.
5. The prover sends the seven values (`trueValues`).
6. The verifier checks $s$ against `terminalClaim`.

The output claims are that the seven values are the true values at their points, with the oracles
still attached.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
def nativeProtocol (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) :
    Choreo.OracleScript (ReadInput config) oracle (ReadOutput config) oracle
      (memoryReadProtocolSpec config.logKRam config.logT) Unit Unit :=
  protocol
    input claims, oracles bits
    verifier sends challenge τγ : (Fin config.logKRam → F128) × (Fin 3 → F128)
    verifier sends challenge γp : F128
    verifier sends challenge β : Fin 3 → F128
    -- a + t rounds of degree 3, ending at (a_ram, r₄) with claimed sum s
    run (s, (_, (fixed : RoundPoints config))), oracles tables : MemberTables oracle ← fun _ =>
      (Summand.sumOf (members config oracle bitsOf claims.p claims.r₃ τγ.1 τγ.2 γp)).sumcheckWith ![0, 1]
        cubicCodec (config.logKRam + config.logT) Unit
        (β ⬝ᵥ memberTargets τγ.2 claims.rs1Value claims.rs2Value claims.rdPreValue
            claims.ramReadValue,
          (β, fun _ => initialStatement config))
      using OracleMap.tuple fun _ => bits
    prover sends rs1Ra : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs1Ra
    prover sends rs2Ra : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs2Ra
    prover sends rdWa : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).rdWa
    prover sends registersVal : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).registersVal
    prover sends ramRa : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramRa
    prover sends ramVal : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramVal
    prover sends ramFinal : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramFinal
    verifier checks "memory read" : s = terminalClaim config claims.p claims.r₃ τγ.1 τγ.2 β
      (pointAddress (fixed 0)) (pointCycle (fixed 0))
      ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩
    output (⟨claims.p, pointAddress (fixed 0), pointCycle (fixed 0), γp,
        ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩⟩ : ReadOutput config),
      oracles (OracleMap.component _ 0).comp tables


/-- **The memory read batch** for the admitted configuration `admitted`: `nativeProtocol` with the
witness table as its only oracle. It is `configuredProtocol` at the native configuration
(`configuredProtocol_native`). -/
def «protocol» (admitted : Admitted) :
    Choreo.OracleScript (InputStatement admitted) (bitsOracle admitted) (OutputStatement admitted)
      (bitsOracle admitted) (memoryReadProtocolSpec admitted.logKRam admitted.logT) Unit Unit :=
  nativeProtocol (ReadConfig.native admitted) (bitsOracle admitted) id

/-! ## The batch for a port plan -/

/-- **The comparison phases** of the families `shapes`, the first at position `offset` in
comparison order, then the `RegisterRead` phase. In each comparison phase the verifier draws
$\rho_{0,P}$ and the $\beta_\pi$, and the prover sends the target $z_{0,P}$ at the bit point $p$
(`target`). The
`RegisterRead` phase draws $\gamma$. The oracles pass through unchanged.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
def comparisonPhasesProtocol (oracle : OracleBundle)
    (target : ℕ → (shape : ComparisonShape) → ComparisonDraw shape → (Fin 6 → F128) →
      oracle.Data → F128) (p : Fin 6 → F128) :
    (offset : ℕ) → (shapes : List ComparisonShape) →
      Choreo.OracleScript Unit oracle (PhasesOutcome shapes) oracle
        (comparisonPhasesProtocolSpec shapes) Unit Unit
  | _, [] =>
    protocol
      input _, oracles data
      verifier sends challenge γ : Fin 3 → F128
      output (γ : PhasesOutcome []), oracles data
  | offset, shape :: rest =>
    protocol
      input _, oracles data
      verifier sends challenge draw : ComparisonDraw shape
      prover sends z : F128 := target offset shape draw p data
      run outcome, oracles next : oracle ← fun _ =>
        comparisonPhasesProtocol oracle target p (offset + 1) rest ()
      output (((draw, z), outcome) : PhasesOutcome (shape :: rest)), oracles next

/-- The comparison phases of a plan: nothing without a comparison, and `comparisonPhasesProtocol`
otherwise. -/
def comparisonsProtocol (oracle : OracleBundle)
    (target : ℕ → (shape : ComparisonShape) → ComparisonDraw shape → (Fin 6 → F128) →
      oracle.Data → F128) (p : Fin 6 → F128) :
    (shapes : List ComparisonShape) →
      Choreo.OracleScript Unit oracle (ComparisonOutcome shapes) oracle
        (comparisonsProtocolSpec shapes) Unit Unit
  | [] =>
    protocol
      input _, oracles data
      output (() : ComparisonOutcome []), oracles data
  | shape :: rest => comparisonPhasesProtocol oracle target p 0 (shape :: rest)

/-- The prover sends `count` values in $\mathbb{F}_{2^{128}}$, honestly `values` of the oracle
data, and the protocol outputs them. The oracles pass through unchanged. -/
def sendValues (oracle : OracleBundle) :
    (count : ℕ) → (oracle.Data → Fin count → F128) →
      Choreo.OracleScript Unit oracle (Fin count → F128) oracle (messagesProtocolSpec count) Unit Unit
  | 0, _ =>
    protocol
      input _, oracles data
      output (Fin.elim0 : Fin 0 → F128), oracles data
  | count + 1, values =>
    protocol
      input _, oracles data
      prover sends first : F128 := values data 0
      run others, oracles next : oracle ← fun _ =>
        sendValues oracle count (fun data index => values data index.succ) ()
      output (Fin.cons first others : Fin (count + 1) → F128), oracles next

/-- The port part of the RAM read member's final claim: $(\sum_P \mathrm{RA}_P)\,
\mathrm{RamVal} + \gamma_p\,\mathrm{eq}(r_3, r_4)\,\mathrm{eq}(q, a_{\rm ram})\,
\widetilde C(a_{\rm ram}) \sum_P \mathrm{WA}_P$, with the accessors' and the writers' endpoint
values.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
def portRamClaim (config : ReadConfig) {plan : PortPlan} (r₃ : Fin config.logT → F128)
    (draws : PortDraws config.logKRam plan) (aRam : Fin config.logKRam → F128)
    (r₄ : Fin config.logT → F128) (ramVal : F128) (endpoints : Fin (endpointCount plan) → F128) :
    F128 :=
  (∑ accessor : Fin (accessorCount plan), endpoints (Fin.castAdd _ accessor)) * ramVal +
    protectionCoefficient plan draws.2 * Protocol.eq r₃ r₄ *
      Protocol.eq (writerAddress plan draws.2) aRam *
      mleAt aRam (Tables.protectedMask config.protectedWords) *
      ∑ writer : Fin (writerCount plan), endpoints (Fin.natAdd _ writer)

/-- **The memory read batch for a port plan**, with the port data of `hooks`.

1. The verifier draws $\tau$, with $\gamma$ when no family compares.
2. The comparison phases and the `RegisterRead` phase run when some family compares
   (`comparisonsProtocol`).
3. The verifier draws $q$ if any family writes, then $\gamma_p$ and one fold per read target.
4. The verifier draws $\beta$. The batched claim adds the port target $z_{\rm port}$ to the RAM
   read claim (`portTargets`), whose member gains the port terms (`portMembers`).
5. Sum-check runs for $a + t$ rounds of degree 3.
6. The prover sends the seven values and the port endpoint values.
7. The verifier checks $s$ against `terminalClaim` plus $\beta_M$ times `portRamClaim`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
def portProtocol (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) :
    Choreo.OracleScript (ReadInput config × (Fin (memoryReads plan) → F128)) oracle
      (ReadOutput config × PortOutput config plan) oracle
      (configuredProtocolSpec plan config.logKRam config.logT) Unit Unit :=
  protocol
    input claims, oracles _data
    verifier sends challenge τ : OutputDraw config.logKRam (portComparisons plan)
    run outcome, oracles afterComparisons : oracle ← fun _ =>
      comparisonsProtocol oracle hooks.target claims.1.p (portComparisons plan) ()
    verifier sends challenge protection : ProtectionDraw config.logKRam plan
    verifier sends challenge β : Fin 3 → F128
    run (s, (_, (fixed : RoundPoints config))), oracles tables : MemberTables oracle ← fun _ =>
      (Summand.sumOf (portMembers config oracle bitsOf hooks claims.1.p claims.1.r₃
          (outputPoint (portComparisons plan) τ)
          (registerCoefficients (portComparisons plan) τ outcome) (outcome, protection))).sumcheckWith
        ![0, 1] cubicCodec (config.logKRam + config.logT) Unit
        (β ⬝ᵥ portTargets (registerCoefficients (portComparisons plan) τ outcome)
            claims.1.rs1Value claims.1.rs2Value claims.1.rdPreValue claims.1.ramReadValue
            (outcome, protection) claims.2,
          (β, fun _ => initialStatement config))
      using OracleMap.tuple fun _ => afterComparisons
    prover sends rs1Ra : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs1Ra
    prover sends rs2Ra : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs2Ra
    prover sends rdWa : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0)) (pointCycle (fixed 0))).rdWa
    prover sends registersVal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0))
      (pointCycle (fixed 0))).registersVal
    prover sends ramRa : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramRa
    prover sends ramVal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramVal
    prover sends ramFinal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.1.p
      (protectionCoefficient plan protection) (pointAddress (fixed 0))
      (pointCycle (fixed 0))).ramFinal
    run endpoints, oracles final : oracle ← fun _ =>
      sendValues oracle (endpointCount plan) (fun current =>
        portEndpoints config hooks current claims.1.p (outcome, protection)
          (pointAddress (fixed 0)) (pointCycle (fixed 0))) ()
      using (OracleMap.component _ 0).comp tables
    verifier checks "memory read" : s =
      terminalClaim config claims.1.p claims.1.r₃ (outputPoint (portComparisons plan) τ)
          (registerCoefficients (portComparisons plan) τ outcome) β (pointAddress (fixed 0))
          (pointCycle (fixed 0)) ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩ +
        β 1 * portRamClaim config claims.1.r₃ (outcome, protection) (pointAddress (fixed 0))
          (pointCycle (fixed 0)) ramVal endpoints
    output ((⟨claims.1.p, pointAddress (fixed 0), pointCycle (fixed 0),
        protectionCoefficient plan protection,
        ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩⟩,
        ⟨(outcome, protection), endpoints⟩) : ReadOutput config × PortOutput config plan),
      oracles final

/-- **The memory read batch for a port plan.** The empty plan runs `nativeProtocol`; a nonempty
plan runs `portProtocol` with the port data of `hooks`. Both use the public rows and placement
of `config`, including for an M program without any straddle records. The plan lists the
occupied families independently of the members that other batches host. -/
def configuredProtocol (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) :
    (plan : PortPlan) → PortHooks config oracle plan →
      Choreo.OracleScript (ConfiguredInput config plan) oracle (ConfiguredOutput config plan)
        oracle (configuredProtocolSpec plan config.logKRam config.logT) Unit Unit
  | [], _ => nativeProtocol config oracle bitsOf
  | family :: families, hooks => portProtocol config oracle bitsOf (family :: families) hooks

/-- The RV64I batch is the configured batch over the witness table with the empty plan. -/
theorem configuredProtocol_native (admitted : Admitted) :
    configuredProtocol (ReadConfig.native admitted) (bitsOracle admitted) id []
        (emptyHooks (ReadConfig.native admitted) _) =
      «protocol» admitted :=
  rfl

end BinaryJoltQed.Piop.Memory.Read
