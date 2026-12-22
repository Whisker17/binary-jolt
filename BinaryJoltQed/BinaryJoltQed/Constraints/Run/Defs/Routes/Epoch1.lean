import BinaryJoltQed.Constraints.Run.Defs.Routes
import BinaryJoltQed.Constraints.Run.Defs.Tables.Epoch1

/-!
# Configured whole runs: the epoch-1 router sources

The configured routers read the crossing records in two places: the Variant router reads the
number of live load and store records naming each cycle, and the Memory router reads
`RamReadValue` from the RAM history. In epoch 1 both come from the crossing rows: the count from
the rows' public classes and cycle pointers, and the history from their committed updates
(`Epoch1.ramRead`). The route tensors and selectors do not depend on the records and stay those
of `Constraints/Run/Defs/Routes.lean`.

## Main definitions

* `Epoch1.familyCount`, `Epoch1.source`: the record count and the source table of a router.
* `Epoch1.routedWitness`, `Epoch1.crossingCorrection`: the routed witness and the crossing term.
* `Epoch1.RoutedWitnessIdentity`: the routed witness is the lane witness plus the crossing term.

On straddling rows with matching increments, this identity is `Run.RoutedWitnessIdentity` of the
reconstructed records (`Piop/Ports/Proofs/Run/Tables.lean`), so `Run.RoutesRealize` gives it.
-/

open scoped BigOperators

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow Configuration)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (LaneRouter PublicRows logKRam logKBytecode)

section Sources

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (widths : ChunkWidths)
  (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The number of rows naming cycle `j` whose class is a store (`isStore = true`, the
`StraddleStore` family) or a load (`isStore = false`), in `R`.
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::VARIANT_COUNT_SOURCES` -/
def familyCount (isStore : Bool) (j : Fin T) : R :=
  ((rows.filter fun row => row.2.cycle == j.val && row.1.kind.isStore == isStore).length : R)

/-- The configured source table of router `r`, as `Run.source` with the epoch-1 record counts
and the read word of the history with committed updates (`Epoch1.ramRead`).
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for` -/
def source (zicclsm straddleLoad : Bool) :
    (r : LaneRouter) → Fin (2 ^ sourceBits zicclsm r) → Fin T → R
  | .variant, s, j =>
      Protocol.Tables.source widths bits pub .variant s j +
        (if s.val = 64 * 13 then familyCount rows false j else 0) +
        (if s.val = 64 * 14 then familyCount rows true j else 0)
  | .memory, s, j =>
      let bit : Fin 64 := ⟨s.val % 64, Nat.mod_lt _ (by norm_num)⟩
      if s.val / 64 = 0 then ramRead widths bits rows pub bit j
      else if s.val / 64 = 1 then Protocol.Tables.rdPre widths bits pub bit j
      else if s.val / 64 = 2 ∧ straddleLoad = true then Protocol.Tables.incTable bits bit j
      else 0
  | .shift, s, j => Protocol.Tables.source widths bits pub .shift s j
  | .compare, s, j => Protocol.Tables.source widths bits pub .compare s j
  | .branch, s, j => Protocol.Tables.source widths bits pub .branch s j

end Sources

/-- The routed witness under the configured routes, as `Run.routedWitness` with the epoch-1
sources (`Epoch1.source`).
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def routedWitness {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} {cfg : Configuration}
    (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (routes : ConfiguredRoutes cfg)
    (c : Fin 448) (j : Fin T) : R :=
  (∑ r, ∑ s, ∑ h, Protocol.Tables.ofBool (routes.route r c s h) *
      source widths bits rows pub cfg.zicclsm routes.straddleLoad r s j *
      Protocol.Tables.select widths bits pub r h j) +
    (if c.val = Lane.controlResidualColumn then 1 else 0)

/-- The crossing term that the Variant router adds to control bit 3 under Zicclsm: the crossing
bit plus both epoch-1 record counts. Without Zicclsm it is zero.
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect` -/
def crossingCorrection {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (cfg : Configuration)
    (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) : R :=
  if cfg.zicclsm then
    Protocol.Tables.ofBool (crossingBit cfg boolBits widths pub j) +
      familyCount rows false j + familyCount rows true j
  else 0

/-- **Configured routed witness, before cancellation**, as `Run.RoutedWitnessIdentity` with the
epoch-1 sources, lane witness and crossing term.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane`,
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect` -/
def RoutedWitnessIdentity {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ c, Protocol.routedColumn c → ∀ j,
      routedWitness widths bits rows pub routes c j =
        Protocol.Tables.ofBool
            ((laneWitness rows boolBits widths pub cfg lowestAddress j).column c.val) +
          if c.val = crossingColumn then
            crossingCorrection cfg boolBits widths rows pub j
          else 0

end BinaryJoltQed.Constraints.Run.Epoch1
