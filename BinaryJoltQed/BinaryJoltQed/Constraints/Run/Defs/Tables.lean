import BinaryJoltQed.Constraints.Run.Defs.Records
import BinaryJoltQed.Constraints.Run.Defs.Rows
import BinaryJoltQed.Protocol.Constraints.Protection

/-!
# Configured whole runs: the RAM history and the constraint entries

The configured RAM history adds the increments of the straddle records to the native history
`Protocol.Tables.ramVal`. The configured lane witness reads the fetched row with the variants of
`cfg` and evaluates the lane words of `cfg`. The configured constraint entries replace the RV64I
entries that read either of them, and add the integer and straddle record entries. The other
entries are those of `Protocol.ConstraintEquations`.

The configured route correctness is in `Defs/Routes.lean`, and `Defs/Equations.lean` collects
every entry in `ConstraintEquations`.

Throughout, `bits` is a committed table over a ring of characteristic two, `boolBits` a Boolean
table, `records` the live straddle records and `lowestAddress` the lowest RAM byte address.

## Main definitions

* `ramVal`, `ramFinal`, `ramRead`: the RAM history, final RAM and read word with record increments.
* `laneBase`, `laneWitness`: the base words and lane witness of a cycle under `cfg`.
* `tableState`: the machine state before a cycle, read from the tables.
* `LaneRowsHold`, `IntegerRecordsHold`, `StraddleRecordsHold`, `RamAccess`, `OutputsAgree`,
  `FinalRowHalts`, `ProtectionHolds`: the configured entries.

## Main statements

None.
-/

open scoped BigOperators

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BaseWords Configuration)
open BinaryJoltQed.Protocol (boolTable wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## The RAM history with record increments -/

section History

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (widths : ChunkWidths)
  (bits : Fin T → Fin 256 → R) (records : List StraddleRecord)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- $\mathrm{RamVal}[k,i,j]$ with record increments: the native history `Tables.ramVal` plus,
for every earlier cycle $\ell<j$, bit `i` of the record update of word `k` at $\ell$
(`recordIncrement`). Rust's RAM value check adds the port increments of every live record to the
native increments (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts`). -/
def ramVal (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) : R :=
  Protocol.Tables.ramVal widths bits pub k i j +
    ∑ l : Fin T, (if l < j then 1 else 0) * recordIncrement widths records k i l

/-- The final RAM with record increments: `Tables.ramFinal` plus the record updates of every
cycle. -/
def ramFinal (k : Fin (2 ^ logKRam widths)) (i : Fin 64) : R :=
  Protocol.Tables.ramFinal widths bits pub k i + ∑ l : Fin T, recordIncrement widths records k i l

/-- $\mathrm{RamRead}[i,j]=\sum_k\mathrm{RamRa}[k,j]\,\mathrm{RamVal}[k,i,j]$ on the history
with record increments. -/
def ramRead (i : Fin 64) (j : Fin T) : R :=
  ∑ k, Protocol.Tables.ramRa widths bits k j * ramVal widths bits records pub k i j

end History

/-! ## The lane witness and the table state -/

section Witness

variable {T : ℕ} (records : List StraddleRecord) (boolBits : Fin T → Fin 256 → Bool)
  (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The base words of cycle `j`: `Protocol.laneBase`, with the RAM read word taken from the
history with record increments (`ramRead`). -/
def laneBase (j : Fin T) : BaseWords :=
  { Protocol.laneBase boolBits widths pub j with
    ramReadValue := wordOf fun i => ramRead widths (boolTable boolBits) records pub i j }

/-- The lane witness of cycle `j` under configuration `cfg`: the lane words of `cfg`
(`Rv64i.Configured.laneWords`) on the fetched row `laneRow cfg`, the base words `laneBase` and
the source parts `Protocol.laneParts`. At `Configuration.rv64i` with no records it is
`Protocol.laneWitness`. -/
def laneWitness (cfg : Configuration) (lowestAddress : Word) (j : Fin T) : Lane.Witness :=
  (Rv64i.Configured.laneWords cfg lowestAddress (laneRow cfg boolBits widths pub j)
    (laneBase records boolBits widths pub j) (Protocol.laneParts boolBits widths j)).witness

/-- The machine state before cycle `j`, read from the tables: the fetched PC, the register
history `Tables.regVal` and the RAM history with record increments (`ramVal`). The straddle
obligations compare each record's old words with this RAM. -/
def tableState (j : Fin T) : State (2 ^ logKRam widths) where
  pc := wordOf fun i => Protocol.Tables.pc widths (boolTable boolBits) pub i j
  regs r := wordOf fun i => Protocol.Tables.regVal widths (boolTable boolBits) pub r.toFin i j
  ram k := wordOf fun i => ramVal widths (boolTable boolBits) records pub k i j

end Witness

/-! ## The configured entries -/

section Entries

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}

/-- **Lane rows under `cfg`.** `bits` is the 0/1 embedding of a Boolean table, and at every
cycle the configured lane witness satisfies the 64 packed lane rows. This replaces
`Protocol.LaneRowsHold` and, with it, `Protocol.RoutedWitnessMatches` (see the module note). -/
def LaneRowsHold (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Word) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ j, Lane.Holds (laneWitness records boolBits widths pub cfg lowestAddress j)

-- CHECK: soundness assumes this entry. The claim writer derives it from the BitZ checks over the
-- M records through `Constraints.Run.IntegerArgument.sound`, plus the link from each record's
-- `rs1`, `rs2` and `rd` to the cycle's operands and result.
/-- **Integer records.** At every cycle the integer record of the fetched row holds
(`Rv64i.Configured.IntegerRecord`): for an `ADVICE` row of an M operation, the destination value
is the operation on the two source values. Rows without a mode owe nothing. -/
def IntegerRecordsHold (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ j, Rv64i.Configured.IntegerRecord (laneRow cfg boolBits widths pub j)
      (laneBase records boolBits widths pub j)

/-- **Straddle records.** Every live record names a cycle of the trace, and at every cycle `j`
the records naming `j` satisfy the straddle obligations (`Rv64i.StraddleObligations`) against the
fetched row, the base words, the source parts and the table state before `j`: their count is odd
exactly when the access crosses a word, and each agrees with the cycle. The cycle bound comes
from Rust's cycle pointer, stored as one-hot digit blocks over the $\log T$ cycle bits
(`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment`). Without it a record past the trace
would be named by no cycle and checked by nothing. -/
def StraddleRecordsHold (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Prop :=
  (∀ record ∈ records, record.cycle < T) ∧
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ j, StraddleObligations cfg (tableState records boolBits widths pub j)
      (laneRow cfg boolBits widths pub j) (laneBase records boolBits widths pub j)
      (Protocol.laneParts boolBits widths j) records j.val

/-- **RAM access with record increments.** `Protocol.RamAccess` on the history `ramVal`: the RAM
chunks select one word $k_j$, the read word is $\mathrm{RamVal}[k_j,i,j]$, and the next history
adds the native store increment at $k_j$ and the record update of every word. -/
def RamAccess (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j : Fin T, ∃ k : Fin (2 ^ logKRam widths),
    (∀ k', Protocol.Tables.ramRa widths bits k' j = if k' = k then 1 else 0) ∧
    ∀ i, ramRead widths bits records pub i j = ramVal widths bits records pub k i j ∧
      ∀ (h : j.val + 1 < T) (k' : Fin (2 ^ logKRam widths)),
        ramVal widths bits records pub k' i ⟨j.val + 1, h⟩ =
          ramVal widths bits records pub k' i j +
            (if k' = k then Protocol.Tables.store widths bits pub j * Protocol.Tables.incTable bits i j
              else 0) +
            recordIncrement widths records k' i j

/-- **Outputs agree with record increments.** `Protocol.OutputsAgree` on the final RAM
`ramFinal`. -/
def OutputsAgree (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Prop :=
  ∀ (k : Fin (2 ^ logKRam widths)) (i : Fin 64),
    Protocol.Tables.ioMask widths pub k *
      (ramFinal widths bits records pub k i + Protocol.Tables.valIo widths pub k i) = 0

/-- **Final row halts under `cfg`.** `Protocol.FinalRowHalts` with the variant selector of `cfg`
(`Protocol.Configured.SelectsVariant`). Mask 3 puts `ADVICE` before `SUCCESS`, so the RV64I
selector of `SUCCESS` names a different lane there. -/
def FinalRowHalts (cfg : Configuration) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (panic : Bool) : Prop :=
  pub.PcRangeFits ∧ ∃ f : Fin (2 ^ logKBytecode widths),
    pub.finalRow = some f ∧ pub.valid f = true ∧
      Protocol.Configured.SelectsVariant cfg widths pub f (Protocol.haltVariant panic) ∧
      (pub.imm f).setWidth 32 = 0#32 ∧
      Protocol.registerXor (pub.rs1Ra f) = Protocol.registerXor (pub.rs2Ra f)

/-- **Protection with record increments.** No native store and no record changes a protected
word: `Protocol.ProtectedStoresKeep`, and the record update of every protected word is zero at
every cycle. Rust checks the combined port increment at each protected address
(`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect`). -/
def ProtectionHolds (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (ws : List (ℕ × ℕ)) : Prop :=
  Protocol.ProtectedStoresKeep widths bits pub ws ∧
    ∀ (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T),
      Protocol.Tables.protectedMask (R := R) ws k * recordIncrement widths records k i j = 0

end Entries

end BinaryJoltQed.Constraints.Run
