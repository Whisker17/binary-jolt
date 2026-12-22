import BinaryJoltQed.Constraints.Run.Defs.Extract.Epoch1
import BinaryJoltQed.Constraints.Run.Defs.Tables

/-!
# Configured whole runs: the epoch-1 RAM history and entries

The epoch-1 RAM history adds the committed updates of the crossing rows to the native history
`Protocol.Tables.ramVal`. The entries that read RAM or crossing records take the rows instead of
semantic records. The straddle entry checks the records that `Epoch1.reconstruct` builds after
the scan, against the table state from this history, and requires the committed increments to
be the reconstructed ones (`Epoch1.DeltasMatch`).

The epoch-5 entries in `Constraints/Run/Defs/Tables.lean` stay in place until their consumers
switch.

## Main definitions

* `Epoch1.ramVal`, `Epoch1.ramFinal`, `Epoch1.ramRead`: the history, final RAM and read word.
* `Epoch1.laneBase`, `Epoch1.laneWitness`, `Epoch1.tableState`: the witness and the state.
* `Epoch1.LaneRowsHold`, `Epoch1.IntegerRecordsHold`, `Epoch1.StraddleRecordsHold`,
  `Epoch1.RamAccess`, `Epoch1.OutputsAgree`, `Epoch1.ProtectionHolds`: the entries.
-/

open scoped BigOperators

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BaseWords Configuration)
open BinaryJoltQed.Protocol (boolTable wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## The RAM history with committed updates -/

section History

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (widths : ChunkWidths)
  (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- $\mathrm{RamVal}[k,i,j]$ with committed updates: the native history `Tables.ramVal` plus,
for every earlier cycle $\ell<j$, bit `i` of the committed update of word `k` at $\ell$
(`Epoch1.recordIncrement`).
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def ramVal (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) : R :=
  Protocol.Tables.ramVal widths bits pub k i j +
    ∑ l : Fin T, (if l < j then 1 else 0) * recordIncrement widths rows k i l

/-- The final RAM with committed updates: `Tables.ramFinal` plus the updates of every cycle.
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::RamOutputCheckSymbolic` -/
def ramFinal (k : Fin (2 ^ logKRam widths)) (i : Fin 64) : R :=
  Protocol.Tables.ramFinal widths bits pub k i + ∑ l : Fin T, recordIncrement widths rows k i l

/-- $\mathrm{RamRead}[i,j]=\sum_k\mathrm{RamRa}[k,j]\,\mathrm{RamVal}[k,i,j]$ on the history
with committed updates.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
def ramRead (i : Fin 64) (j : Fin T) : R :=
  ∑ k, Protocol.Tables.ramRa widths bits k j * ramVal widths bits rows pub k i j

end History

/-! ## The lane witness and the table state -/

section Witness

variable {T : ℕ} (rows : List CrossingRow) (boolBits : Fin T → Fin 256 → Bool)
  (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The base words of cycle `j`: `Protocol.laneBase`, with the RAM read word taken from the
history with committed updates (`Epoch1.ramRead`).
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic`,
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic` -/
def laneBase (j : Fin T) : BaseWords :=
  { Protocol.laneBase boolBits widths pub j with
    ramReadValue := wordOf fun i => ramRead widths (boolTable boolBits) rows pub i j }

/-- The lane witness of cycle `j` under configuration `cfg`, as `Run.laneWitness` with the base
words `Epoch1.laneBase`.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic` -/
def laneWitness (cfg : Configuration) (lowestAddress : Word) (j : Fin T) : Lane.Witness :=
  (Rv64i.Configured.laneWords cfg lowestAddress (laneRow cfg boolBits widths pub j)
    (laneBase rows boolBits widths pub j) (Protocol.laneParts boolBits widths j)).witness

/-- The machine state before cycle `j`, read from the tables: the fetched PC, the register
history and the RAM history with committed updates (`Epoch1.ramVal`).
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression`,
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic` -/
def tableState (j : Fin T) : State (2 ^ logKRam widths) where
  pc := wordOf fun i => Protocol.Tables.pc widths (boolTable boolBits) pub i j
  regs r := wordOf fun i => Protocol.Tables.regVal widths (boolTable boolBits) pub r.toFin i j
  ram k := wordOf fun i => ramVal widths (boolTable boolBits) rows pub k i j

end Witness

/-! ## The configured entries -/

section Entries

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}

/-- **Lane rows under `cfg`**, as `Run.LaneRowsHold` with the epoch-1 lane witness.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic` -/
def LaneRowsHold (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Word) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ j, Lane.Holds (laneWitness rows boolBits widths pub cfg lowestAddress j)

/-- **Integer records**, as `Run.IntegerRecordsHold` with the epoch-1 base words.
`crates/binary-jolt-verifier/src/bitz/front.rs::IntegerFront` -/
def IntegerRecordsHold (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ j, Rv64i.Configured.IntegerRecord (laneRow cfg boolBits widths pub j)
      (laneBase rows boolBits widths pub j)

/-- **Crossing records.** Every row's class straddles and its cycle lies in the trace, the
committed store increments are the reconstructed ones, and at every cycle `j` the reconstructed
records naming `j` satisfy the straddle obligations against the fetched row, the base words, the
source parts and the table state before `j`. The reconstructed old words and store source come from the
scan and the trace, so the obligations that bind them are the ones the checks still owe: the
link of the class and the address, the bounds, parity coverage and the load result.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def StraddleRecordsHold (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Prop :=
  RowsStraddle rows ∧ (∀ row ∈ rows, row.2.cycle < T) ∧
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    DeltasMatch boolBits widths pub rows ∧
    ∀ j, StraddleObligations cfg (tableState rows boolBits widths pub j)
      (laneRow cfg boolBits widths pub j) (laneBase rows boolBits widths pub j)
      (Protocol.laneParts boolBits widths j) (records boolBits widths pub rows) j.val

/-- **RAM access with committed updates**, as `Run.RamAccess` on the history `Epoch1.ramVal`.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
def RamAccess (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j : Fin T, ∃ k : Fin (2 ^ logKRam widths),
    (∀ k', Protocol.Tables.ramRa widths bits k' j = if k' = k then 1 else 0) ∧
    ∀ i, ramRead widths bits rows pub i j = ramVal widths bits rows pub k i j ∧
      ∀ (h : j.val + 1 < T) (k' : Fin (2 ^ logKRam widths)),
        ramVal widths bits rows pub k' i ⟨j.val + 1, h⟩ =
          ramVal widths bits rows pub k' i j +
            (if k' = k then
              Protocol.Tables.store widths bits pub j * Protocol.Tables.incTable bits i j
            else 0) +
            recordIncrement widths rows k' i j

/-- **Outputs agree with committed updates**: `Protocol.OutputsAgree` on `Epoch1.ramFinal`.
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::RamOutputCheckSymbolic` -/
def OutputsAgree (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ (k : Fin (2 ^ logKRam widths)) (i : Fin 64),
    Protocol.Tables.ioMask widths pub k *
      (ramFinal widths bits rows pub k i + Protocol.Tables.valIo widths pub k i) = 0

/-- **Protection with committed updates.** No native store and no committed update changes a
protected word.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def ProtectionHolds (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (ws : List (ℕ × ℕ)) : Prop :=
  Protocol.ProtectedStoresKeep widths bits pub ws ∧
    ∀ (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T),
      Protocol.Tables.protectedMask (R := R) ws k * recordIncrement widths rows k i j = 0

end Entries

end BinaryJoltQed.Constraints.Run.Epoch1
