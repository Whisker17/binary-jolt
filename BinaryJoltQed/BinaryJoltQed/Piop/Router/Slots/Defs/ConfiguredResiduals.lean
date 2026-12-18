import BinaryJoltQed.Piop.Memory.Read.Defs.PortTables
import BinaryJoltQed.Piop.Router.Slots.Defs.Machine
import BinaryJoltQed.Piop.Router.Slots.Defs.Residuals

/-!
# Deferred residuals of the router slots batch with RAM ports

The output check uses the final RAM after both native stores and port writes. The slot batch
carries separate obligations for native stores and for port writes at each RAM address. Rust
adds their protection terms in the memory read check and uses one challenge $\gamma$.
To recover the separate obligations from that identity, `Straddle.ProtectionZeroCheckVanishes`
requires `PortCyclesQuiet`. At each cycle with a live record, either there is no native store
or its increment is zero. Thus the two kinds of write cannot cancel each other.

## Main definitions

* `MachineCheck`, `MachineCheck.width`: the checks and their free coordinates after the slot rounds.
* `MachineTables.residual` uses the configured placement, public rows and decoded records.
* `configuredResidual` expresses the same checks with the memory read batch's port tables.
* `MemoryAgrees` identifies the public data and record increments used by both batches.

## Main results

The degree bound, the evaluations used by the memory read batch and round-by-round soundness
are stated in `Statements.lean`.

## References

* `docs/arklib-model/mask3-ports.md`, "Memory identities".
* `crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::output_expression`
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The checks that use the slot challenges. Each output and port-write check names a RAM word
because the memory read batch needs its residual to vanish at every address. -/
inductive MachineCheck (logT logKRam : ℕ) where
  /-- The first instruction starts at the public entry point. -/
  | entry
  /-- The final word agrees with the public output wherever the I/O mask is set. -/
  | output (address : Fin (2 ^ logKRam))
  /-- A native store leaves a protected word unchanged. -/
  | nativeWrite
  /-- The port writes leave this word unchanged if it is protected. -/
  | portWrite (address : Fin (2 ^ logKRam))
  /-- The restored indicators of this position digit are one-hot at every cycle. -/
  | position (digit : Fin 2)

/-- The number of free coordinates after the slot rounds. Only the two kinds of write
protection and the position mirrors still depend on the cycle point. -/
def MachineCheck.width {logT logKRam : ℕ} : MachineCheck logT logKRam → ℕ
  | .entry | .output _ => 0
  | .nativeWrite | .portWrite _ | .position _ => logT

/-- The residuals of the same tables that supply the router folds. The public rows determine
the entry PC, the store flag and the prescribed outputs. The decoded records contribute both
to final RAM and to the increment checked at each protected word. The position digits use
the chunk indices of the configured placement.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::output_expression` -/
def MachineTables.residual {domain : TraceDomain} {oracles : MachineOracles domain}
    (tables : MachineTables oracles) :
    (index : MachineCheck domain.logT (Protocol.Tables.logKRam tables.widths)) →
      oracles.bundle.Data → MvPolynomial (Fin slotCount ⊕ Fin index.width) F128
  | .entry, data =>
    tableResidual (m := 0) bitSlot fun bit _ =>
      Protocol.Tables.pc tables.widths (oracles.bits data) tables.pub bit
        ⟨0, Nat.two_pow_pos domain.logT⟩ + Protocol.Tables.wordBit tables.pub.entry bit
  | .output address, data =>
    tableResidual (m := 0) bitSlot fun bit _ =>
      Protocol.Tables.ioMask tables.widths tables.pub address *
        (Constraints.Run.ramFinal tables.widths (oracles.bits data) (tables.records data)
          tables.pub address bit + Protocol.Tables.valIo tables.widths tables.pub address bit)
  | .nativeWrite, data =>
    let bits := oracles.bits data
    tableResidual (m := domain.logT) bitSlot fun bit cycle =>
      (∑ address, Protocol.Tables.ramRa tables.widths bits address cycle *
        Protocol.Tables.protectedMask tables.protectedWords address) *
          Protocol.Tables.store tables.widths bits tables.pub cycle *
          Protocol.Tables.incTable bits bit cycle
  | .portWrite address, data =>
    tableResidual (m := domain.logT) bitSlot fun bit cycle =>
      Protocol.Tables.protectedMask tables.protectedWords address *
        Constraints.Run.recordIncrement tables.widths (tables.records data) address bit cycle
  | .position digit, data =>
    MvPolynomial.rename (Sum.elim Sum.inr fun bit =>
      Sum.inl (posSlot digit (Fin.cast (posChunk_width tables.widths digit) bit)))
      (OneHotMirror.batchedResidual (Protocol.mirrorFamily tables.widths (oracles.bits data)
        (posChunk tables.widths digit)))

/-- The same index set at the dimensions of the memory read batch. -/
abbrev ConfiguredResidual (admitted : Admitted) :=
  MachineCheck admitted.logT admitted.logKRam

/-- The residual polynomial of each check over the full oracle data. The entry, native write
and position checks use the trace alone. The output check uses the RAM history with port writes
(`Memory.Read.portRamFinal`). At a word with address $k$, the port-write check multiplies the sum
of the writers' increments at each bit and cycle by the protected-word mask $C(k)$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
def configuredResidual (admitted : Admitted) {oracle : OracleBundle}
    (trace : oracle.Data → BitTable admitted) {plan : Memory.Read.PortPlan}
    (hooks : Memory.Read.PortHooks (Memory.Read.ReadConfig.native admitted) oracle plan) :
    (index : ConfiguredResidual admitted) → oracle.Data →
      MvPolynomial (Fin slotCount ⊕ Fin index.width) F128
  | .entry, data => entryResidual admitted (trace data)
  | .output address, data =>
    tableResidual (m := 0) bitSlot fun bit _ =>
      Protocol.Tables.ioMask admitted.widths admitted.pub address *
        (Memory.Read.portRamFinal (Memory.Read.ReadConfig.native admitted) hooks (trace data) data
          address bit +
          Protocol.Tables.valIo admitted.widths admitted.pub address bit)
  | .nativeWrite, data => protectedWriteResidual admitted (trace data)
  | .portWrite address, data =>
    tableResidual (m := admitted.logT) bitSlot fun bit cycle =>
      Protocol.Tables.protectedMask admitted.protectedWords address *
        Memory.Read.portWrites (Memory.Read.ReadConfig.native admitted) hooks data address bit cycle
  | .position digit, data => posMirrorResidual admitted (trace data) digit

/-- The memory batch and the router use the same address chunks, public memory data
and updates at this witness. Only the PC geometry and store flag of the bytecode rows
enter these residuals. The variant encodings can differ. The last equality identifies the
sum of the ports' write shares with the increment of the live records at each word and cycle.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
structure MemoryAgrees {admitted : Admitted} {oracles : Cycles.ConfiguredOracles admitted}
    (tables : MachineTables (MachineOracles.ofCycles oracles)) {plan : Memory.Read.PortPlan}
    (hooks : Memory.Read.PortHooks (Memory.Read.ReadConfig.native admitted) oracles.bundle plan)
    (data : oracles.bundle.Data) : Prop where
  /-- The memory batch uses the configured placement. -/
  placement : tables.widths = admitted.widths
  /-- The fetched PC uses the same base address. -/
  pcBase : tables.pub.pcBase = admitted.pub.pcBase
  /-- Both batches check the public entry PC. -/
  entry : tables.pub.entry = admitted.pub.entry
  /-- The store flags agree at every bytecode address. -/
  store : ∀ row, tables.pub.store row = admitted.pub.store
    (Fin.cast (congrArg (fun widths => 2 ^ Protocol.Tables.logKBytecode widths) placement) row)
  /-- Initial RAM, the output mask and the prescribed words agree at every RAM address. -/
  memory : ∀ address,
    let word := Fin.cast (congrArg (fun widths => 2 ^ Protocol.Tables.logKRam widths)
      placement) address
    tables.pub.initialRam address = admitted.pub.initialRam word ∧
      tables.pub.ioMask address = admitted.pub.ioMask word ∧
      tables.pub.valIo address = admitted.pub.valIo word
  /-- The same word intervals are protected. -/
  protection : tables.protectedWords = admitted.protectedWords
  /-- The memory ports account for precisely the increments of the decoded records. -/
  writes : ∀ address bit cycle,
    Constraints.Run.recordIncrement tables.widths (tables.records data) address bit cycle =
      Memory.Read.portWrites (Memory.Read.ReadConfig.native admitted) hooks data
        (Fin.cast (congrArg (fun widths => 2 ^ Protocol.Tables.logKRam widths) placement) address)
        bit cycle

end BinaryJoltQed.Piop.Router.Slots
