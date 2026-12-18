import BinaryJoltQed.Constraints.Run.Defs.Equations
import BinaryJoltQed.Constraints.Run.Defs.Extract
import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Run.Statements.RV64I

/-!
# Configured whole runs: the premises

Soundness and completeness of a configured proof quantify over the same public instances,
`ValidInstance`: the admitted exponents and widths, the encoded rows of `cfg`, the PC range, the
RAM window, an aligned program and both directions between the program and its rows. The
configured `SoundPremises` add the constraint entries of a committed table and its records; the
configured `HonestPremises` add a run that halts with the public outputs.

## Main definitions

* `ValidInstance`: a valid public instance of configuration `cfg`.
* `SoundPremises`: the premises of configured extraction soundness.
* `HonestPremises`: the premises of configured completeness.
* `ProtectionPremises`: the premises that RAM protection adds to `SoundPremises`.

## Main statements

None. `Constraints/Run/Statements.lean` derives the public parts of both bundles from
`ValidInstance` (`SoundPremisesOfValidInstance`, `HonestPremisesOfValidInstance`).
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol (ExponentRange)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- A valid public instance of configuration `cfg`: trace exponent `logT`, chunk widths `widths`,
public rows `pub`, lowest RAM byte address `lowestAddress` and program `prog`.

* `dims`, `widthsChecked`, `admissible`: the admitted exponents (`ExponentRange`, which bounds
  only the sums of the widths), Rust's per-width checks (`Exec.WidthsChecked`) and the fit in one
  sheet (`Layout.Admissible`), which the exponent bounds do not imply. The native columns start
  after the 81 fixed columns in every configuration
  (`crates/binary-jolt-arith/src/layout.rs::FIXED_COLUMNS`), so this check is the same for every
  `cfg`. The placement of the record families, in spare columns or growth sheets, is a separate
  condition (`WitnessGeometry.Fits`).
* `encoded`: the rows are encoded under `cfg` (`Protocol.Configured.RowsEncoded`), which sets
  every field of an invalid row but the geometric PC and FT to zero.
* `pcRange`: the public PC aperture fits (`PublicRows.PcRangeFits`), which program alignment does
  not imply.
* `windowAligned`, `windowFits`: the checks of `Layout::check_domain`
  (`crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`).
* `programAligned`: every listed PC and every branch and JAL offset is aligned.
* `lists`, `rows`: every valid row is the lowered row of a listed instruction, and every listed
  instruction has its lowered row (`ListsProgram`, `ProgramRows`).

`Spec.validInstance_of_admission` derives these premises from an admitted instance
with the preprocessing assumptions in `docs/trust.md`. -/
structure ValidInstance (cfg : Configuration) (logT : ℕ) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (prog : Program) : Prop where
  /-- The exponents are admitted. -/
  dims : ExponentRange logT widths
  /-- Each chunk width passes Rust's per-width checks. -/
  widthsChecked : Exec.WidthsChecked widths
  /-- The layout fits in one sheet. -/
  admissible : Protocol.Layout.Admissible widths
  /-- The public rows are encoded under `cfg`. -/
  encoded : Protocol.Configured.RowsEncoded cfg lowestAddress pub
  /-- The PC range fits. -/
  pcRange : pub.PcRangeFits
  /-- The lowest address is a multiple of 8. -/
  windowAligned : lowestAddress.toNat % 8 = 0
  /-- The RAM window does not wrap. -/
  windowFits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64
  /-- The program is aligned. -/
  programAligned : prog.Aligned
  /-- Every valid row is the lowered row of a listed instruction. -/
  lists : ListsProgram cfg prog lowestAddress pub
  /-- Every listed instruction has its lowered row. -/
  rows : ProgramRows cfg prog lowestAddress pub

/-- The premises of configured extraction soundness, for a committed table `bits` over
$T=2^{\mathit{logT}}$ cycles, live straddle records `records` and configured routes `routes`: the
configured counterpart of `Run.SoundPremises`, with the row encoding, program admission, row
listing and constraint entries of `cfg`. -/
structure SoundPremises {F : Type} [Field F] [CharP F 2] {logT : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) (panic : Bool) (prog : Program) : Prop where
  /-- The exponents are admitted. -/
  dims : ExponentRange logT widths
  /-- The public rows are encoded under `cfg`. -/
  encoded : Protocol.Configured.RowsEncoded cfg lowestAddress pub
  /-- The program is aligned. -/
  aligned : prog.Aligned
  /-- The program lists an M instruction only if `cfg` has M. -/
  admits : prog.AdmittedBy cfg
  /-- Every valid row is the lowered row of a listed instruction. -/
  lists : ListsProgram cfg prog lowestAddress pub
  /-- The configured entries hold at some terminal point and claimed row. -/
  constraints : ∃ (r₆ : Fin logT → F) (claimedRow : Fin Protocol.Layout.width → F),
    ConstraintEquations cfg widths bits records pub lowestAddress routes panic r₆ claimedRow

/-- The premises of configured completeness on public rows `pub`, program `prog`, window `w`,
panic bit `panic` and final state `σ`: the configured counterpart of `Run.HonestPremises`.

* `windowFlag`: the window allows misaligned accesses exactly when `cfg` has Zicclsm, as
  `windowOf cfg` does. The base lines reject a misaligned access, and the Zicclsm lines accept
  every access either window admits.
* `rows`, `admits`: every listed instruction has its lowered row under `cfg`, and the program
  lists an M instruction only if `cfg` has M.
* `runs`, `halts`, `final`, `outputs`: as in `Run.HonestPremises`. -/
structure HonestPremises {logT : ℕ} (cfg : Configuration) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths)) : Prop where
  /-- The window allows misaligned accesses exactly when `cfg` has Zicclsm. -/
  windowFlag : w.zicclsm = cfg.zicclsm
  /-- The layout fits in one sheet. -/
  admissible : Protocol.Layout.Admissible widths
  /-- The PC range fits. -/
  pcRange : pub.PcRangeFits
  /-- Every listed instruction has its lowered row. -/
  rows : ProgramRows cfg prog w.lowestAddress pub
  /-- The program lists an M instruction only if `cfg` has M. -/
  admits : prog.AdmittedBy cfg
  /-- The run of $2^{\mathit{logT}}$ cycles from the initial state ends at `σ`. -/
  runs : run prog w (2 ^ logT) (Run.initialState pub) = some σ
  /-- The final state fetches the selected halt. -/
  halts : prog σ.pc = some (Run.haltInstr panic)
  /-- The declared final PC is the final state's PC. -/
  final : pub.final = σ.pc
  /-- The final RAM matches the public outputs. -/
  outputs : Run.OutputsMatch pub σ

/-- The premises that RAM protection adds to the configured `SoundPremises`, for the protected
word intervals `ws`: the configured protection entry (`ProtectionHolds`, which also covers the
record increments), the mask over every byte of every valid row (`Run.CodeProtected`), and every
listed instruction has its lowered row (`ProgramRows`). -/
structure ProtectionPremises {F : Type} [Field F] [CharP F 2] {logT : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (prog : Program) (ws : List (ℕ × ℕ)) : Prop where
  /-- The protection entry holds, records included. -/
  keep : ProtectionHolds widths bits records pub ws
  /-- The mask covers every byte of every valid row. -/
  code : Run.CodeProtected lowestAddress pub ws
  /-- Every listed instruction has its lowered row. -/
  rows : ProgramRows cfg prog lowestAddress pub

end BinaryJoltQed.Constraints.Run
