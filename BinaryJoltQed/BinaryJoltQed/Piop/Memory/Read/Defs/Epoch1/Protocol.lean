import BinaryJoltQed.Piop.Memory.Read.Defs.Epoch1
import BinaryJoltQed.Piop.Memory.Read.Defs.Protocol

/-!
# The epoch-1 memory read batch

The epoch-1 batch is the configured batch at a comparison-free plan, with the presence check of
the bridge target $c_{\rm mem}$ after the protection draw. Rust draws as follows.

* With no occupied family: the output point $\tau$ with the register coefficients, then the
  protection coefficient $\gamma_p$. It then checks that no target is sent.
* Otherwise: $\tau$ with the register coefficients, then one `RamProtect` phase. In that phase it
  draws the writer address $q$ if a family writes and $\gamma_p$, checks that the target is sent
  exactly when a family reads virtually, and draws the fold $f$ if the target is sent. A
  writer-only plan therefore draws no fold.

The Lean batch draws the `RamProtect` phase as one challenge (`ProtectionDraw`), with $f$ exactly
when a family reads virtually, and checks presence after it. When the check passes, the draws are
Rust's. When it fails, Rust rejects inside the phase and Lean rejects at its end, and no later draw
follows in either. The composition takes the target from the slot fields of the same admitted
geometry. `Composition.Epoch1.slotTarget_present` proves that this failure cannot arise there.

## Main definitions

* `checkedPortProtocol`: the batch at a nonempty plan.
* `readProtocol`: the batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read.Epoch1

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- **The epoch-1 batch at a nonempty plan**, with the port data of `hooks`: `portProtocol` with
the presence check of $c_{\rm mem}$ after the protection draw.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
def checkedPortProtocol (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) (family : PortFamily) (families : PortPlan)
    (hooks : PortHooks config oracle (family :: families)) :
    Choreo.OracleScript (ReadInput config × Option F128) oracle
      (ReadOutput config × PortOutput config (family :: families)) oracle
      (configuredProtocolSpec (family :: families) config.logKRam config.logT) Unit Unit :=
  protocol
    input input, oracles _data
    verifier sends challenge τ :
      OutputDraw config.logKRam (portComparisons (family :: families))
    run outcome, oracles afterComparisons : oracle ← fun _ =>
      comparisonsProtocol oracle hooks.target input.1.p
        (portComparisons (family :: families)) ()
    verifier sends challenge protection : ProtectionDraw config.logKRam (family :: families)
    verifier checks "StageClaimSumcheckFailed { stage: \"memory.read\", reason: \"c_mem is \
        sent exactly when a port family reads virtually\" }" :
      targetPresent (family :: families) input.2 = true
    verifier sends challenge β : Fin 3 → F128
    run (s, (_, (fixed : RoundPoints config))), oracles tables : MemberTables oracle ← fun _ =>
      (Summand.sumOf (portMembers config oracle bitsOf hooks input.1.p input.1.r₃
          (outputPoint (portComparisons (family :: families)) τ)
          (registerCoefficients (portComparisons (family :: families)) τ outcome)
          (outcome, protection))).sumcheckWith
        ![0, 1] cubicCodec (config.logKRam + config.logT) Unit
        (β ⬝ᵥ portTargets
            (registerCoefficients (portComparisons (family :: families)) τ outcome)
            input.1.rs1Value input.1.rs2Value input.1.rdPreValue input.1.ramReadValue
            (outcome, protection) (fun _ => input.2.getD 0),
          (β, fun _ => initialStatement config))
      using OracleMap.tuple fun _ => afterComparisons
    prover sends rs1Ra : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs1Ra
    prover sends rs2Ra : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs2Ra
    prover sends rdWa : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).rdWa
    prover sends registersVal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).registersVal
    prover sends ramRa : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramRa
    prover sends ramVal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramVal
    prover sends ramFinal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) input.1.p
        (protectionCoefficient (family :: families) protection)
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramFinal
    run endpoints, oracles final : oracle ← fun _ =>
      sendValues oracle (endpointCount (family :: families)) (fun current =>
        portEndpoints config hooks current input.1.p (outcome, protection)
          (pointAddress (fixed 0)) (pointCycle (fixed 0))) ()
      using (OracleMap.component _ 0).comp tables
    verifier checks "TerminalMismatch { batch: \"memory.read\" }" : s =
      terminalClaim config input.1.p input.1.r₃
          (outputPoint (portComparisons (family :: families)) τ)
          (registerCoefficients (portComparisons (family :: families)) τ outcome) β
          (pointAddress (fixed 0)) (pointCycle (fixed 0))
          ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩ +
        β 1 * portRamClaim config input.1.r₃ (outcome, protection)
          (pointAddress (fixed 0)) (pointCycle (fixed 0)) ramVal endpoints
    output ((⟨input.1.p, pointAddress (fixed 0), pointCycle (fixed 0),
        protectionCoefficient (family :: families) protection,
        ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩⟩,
        ⟨(outcome, protection), endpoints⟩) :
          ReadOutput config × PortOutput config (family :: families)),
      oracles final


/-- **The epoch-1 memory read batch** for the plan `plan`, with the port data of `hooks`. The
input is the four read claims and the bridge target $c_{\rm mem}$, if sent.

1. The verifier draws $\tau$ with the register coefficients $\gamma$.
2. With no occupied family it draws $\gamma_p$. Otherwise it draws the `RamProtect` phase as one
   challenge: $q$ if a family writes, $\gamma_p$, and $f$ if a family reads virtually. A
   writer-only plan draws no $f$.
3. The verifier rejects unless $c_{\rm mem}$ is sent exactly when a family reads virtually
   (`targetPresent`), with Rust's `StageClaimSumcheckFailed` at stage `memory.read`. Rust checks
   inside the `RamProtect` phase, after $\gamma_p$ and before $f$.
4. The batching coefficients, the rounds, the values and the final check follow, as in
   `nativeProtocol` for the empty plan and `portProtocol` otherwise. A failed final check is
   Rust's `TerminalMismatch` for `memory.read`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::TerminalError::into_batch_error` -/
def readProtocol (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) :
    (plan : ReadPlan) → PortHooks config oracle plan.toPortPlan →
      Choreo.OracleScript (ReadInput config × Option F128) oracle
        (ConfiguredOutput config plan.toPortPlan) oracle
        (configuredProtocolSpec plan.toPortPlan config.logKRam config.logT) Unit Unit
  | [], _ =>
    protocol
      input input, oracles bits
      verifier sends challenge τγ : (Fin config.logKRam → F128) × (Fin 3 → F128)
      verifier sends challenge γp : F128
      verifier checks "StageClaimSumcheckFailed { stage: \"memory.read\", reason: \"c_mem is \
          sent exactly when a port family reads virtually\" }" :
        targetPresent [] input.2 = true
      verifier sends challenge β : Fin 3 → F128
      run (s, (_, (fixed : RoundPoints config))), oracles tables : MemberTables oracle ← fun _ =>
        (Summand.sumOf (members config oracle bitsOf input.1.p input.1.r₃ τγ.1 τγ.2
            γp)).sumcheckWith ![0, 1] cubicCodec (config.logKRam + config.logT) Unit
          (β ⬝ᵥ memberTargets τγ.2 input.1.rs1Value input.1.rs2Value input.1.rdPreValue
              input.1.ramReadValue,
            (β, fun _ => initialStatement config))
        using OracleMap.tuple fun _ => bits
      prover sends rs1Ra : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs1Ra
      prover sends rs2Ra : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).rs2Ra
      prover sends rdWa : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).rdWa
      prover sends registersVal : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).registersVal
      prover sends ramRa : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramRa
      prover sends ramVal : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramVal
      prover sends ramFinal : F128 := (trueValues config (bitsOf (tables 0)) input.1.p γp
        (pointAddress (fixed 0)) (pointCycle (fixed 0))).ramFinal
      verifier checks "TerminalMismatch { batch: \"memory.read\" }" :
        s = terminalClaim config input.1.p input.1.r₃ τγ.1 τγ.2 β
          (pointAddress (fixed 0)) (pointCycle (fixed 0))
          ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩
      output (⟨input.1.p, pointAddress (fixed 0), pointCycle (fixed 0), γp,
          ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩⟩ : ReadOutput config),
        oracles (OracleMap.component _ 0).comp tables
  | family :: families, hooks =>
    checkedPortProtocol config oracle bitsOf family.toPort (ReadPlan.toPortPlan families) hooks

end BinaryJoltQed.Piop.Memory.Read.Epoch1
