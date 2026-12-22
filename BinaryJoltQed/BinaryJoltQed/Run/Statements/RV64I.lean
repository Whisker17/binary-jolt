import BinaryJoltQed.Run.Extract
import BinaryJoltQed.Run.Statements.Common
import BinaryJoltQed.Protocol.Catalogue.Semantics
import BinaryJoltQed.Refinement.Relation
import BinaryJoltQed.Refinement.Store
import BinaryJoltQed.Protocol.Constraints.Protection
import BinaryJoltQed.Hart.Run

/-!
# Whole runs: the RV64I statements

`ExtractSound` starts from ideal table constraints, program and row premises, and an aligned
RAM window that does not wrap. `HonestComplete` starts from a machine run. Neither statement
mentions verifier acceptance. The protected variants add a separate table property for stores.

The machine supports M. The RV64I codec's completeness and readback statements require
`Instr.inM i = false`. Both `SoundPremises.admits` and `HonestPremises.admits` require
`prog.Admits false`, even at unreachable PCs. `RunOfTraceRuns` works for any `TraceRuns`
witness, including one for a program with M instructions.

* Bridge: `DecodeRowSound`, `DecodeRowComplete`, `StoredRowOf` and `ProgramOfEncodes` say that
  `programOf` decodes the public rows, and `ProgramOfAligned` that it is an aligned program.
* Under `SoundPremises` and the RAM window hypotheses, `ExtractSound` gives `TraceRuns`.
  The final state fetches the selected halt and agrees with `pub.valIo` wherever `pub.ioMask`
  selects a word. An empty mask makes this condition vacuous.
  `RunOfTraceRuns` turns such a trace into a `run`.
* Under `HonestPremises`, `HonestComplete` gives the constraints on `honestBits` with claimed
  row `columnRow`, and `ExtractHonest` says that `extract` recovers the run.
* `SailExtractSound` adds `Represents` and `StoresRefine` to the extraction hypotheses
  and lifts the trace to Sail up to its first halt.
* RAM protection: `StepRefinesStore` refines a store that keeps the code words,
  `StoresRefineOfProtection` discharges `StoresRefine` from the protection entry under
  `ProtectionPremises`, and `SailExtractSoundProtected` and `HonestCompleteProtected` are the Sail
  lift and completeness with the protection entry.

The field is a `Type` of characteristic two: Rust's `ConcreteBF128Ghash` and the test field
`ZMod 2` are both in `Type`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol (ConstraintEquations ExponentRange ProtectedStoresKeep ProtectedWord
  RowsEncoded StoresRow)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## The bridge -/

/-- `decodeRow` returns only preimages: a decoded instruction has an even offset and lowers to
the row it was decoded from. -/
def DecodeRowSound : Prop :=
  ∀ (lowestAddress pc : Word) (row : Bytecode.BytecodeRow) (i : Instr),
    decodeRow lowestAddress pc row = some i → evenOffset i = true ∧ rowOf lowestAddress pc i = row

/-- `decodeRow` succeeds on the row of every RV64I instruction with an even offset: the round
trip of `rowOf` through `decodeRow`. With `DecodeRowSound` it returns an instruction with the same
row, which need not be `i` because `rowOf` is not injective. The source restriction excludes M. An active M
instruction has an `ADVICE` row outside the RV64I catalogue. An M instruction writing `x0`
can share an RV64I `NOOP` row, which loses the source opcode. -/
def DecodeRowComplete : Prop :=
  ∀ (lowestAddress pc : Word) (i : Instr), i.inM = false → evenOffset i = true →
    (decodeRow lowestAddress pc (rowOf lowestAddress pc i)).isSome = true

/-- A public row that stores the row of an RV64I source instruction reads back as that row:
`storedRow` inverts the encoding that `StoresRow` describes
(`crates/binary-jolt-arith/src/codec.rs::Codec::encode`). An M instruction is excluded. Rust's
active M row is an `ADVICE` row that carries a `Mul` mode, which `storedRow` does not read, and
an M row with destination `x0` becomes a `NOOP` row that has lost the opcode
(`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row`). `rowOf` gives only the public
fields of these rows, so it is not a configured Rust codec input. -/
def StoredRowOf : Prop :=
  ∀ (a b : ℕ) (pub : PublicRows a b) (lowestAddress : Word) (k : Fin (2 ^ b)) (i : Instr),
    i.inM = false → StoresRow pub k (rowOf lowestAddress (pub.pc k) i) →
      storedRow pub k = rowOf lowestAddress (pub.pc k) i

/-- `programOf` is an aligned program (`Program.Aligned`) for all public rows: it lists only
4-aligned PCs (`rowIndex`) and instructions with even offsets (`decodeRow`). -/
def ProgramOfAligned : Prop :=
  ∀ (a b : ℕ) (pub : PublicRows a b) (lowestAddress : Word), (programOf pub lowestAddress).Aligned

/-- **`programOf` decodes the public rows.** When the PC range fits (`PcRangeFits`, the alignment
and no-wrap checks in
`crates/binary-jolt-arith/src/bytecode/table.rs::Bytecode::check_aperture`) and every valid row
is a source row (`SourceRows`, as in Rust's lowering of RV64I source instructions), the public
rows and `programOf` agree in both directions: `ListsProgram` and `ProgramRows`. The PC range is needed
so that row `k` is the only row with PC $\mathrm{pc}_k$, which `rowIndex` finds. -/
def ProgramOfEncodes : Prop :=
  ∀ (a b : ℕ) (pub : PublicRows a b) (lowestAddress : Word), pub.PcRangeFits →
    SourceRows lowestAddress pub →
      ListsProgram (programOf pub lowestAddress) lowestAddress pub ∧
        ProgramRows (programOf pub lowestAddress) lowestAddress pub

/-! ## Soundness -/

/-- `ExtractSound` assumes these six facts. Lean proves a deterministic implication from
them and the RAM window hypotheses to a machine run. It does not derive them from an
accepting proof.

* `dims` is a deterministic admission bound. `ExponentRange` requires
  `1 ≤ logT ≤ 32`, `5 ≤ logKRam widths ≤ 32` and `1 ≤ logKBytecode widths ≤ 28`.
  `Verifier/Admit.lean::Admitted` carries it. By inspection Rust caps `logT` at 31 and
  rejects zero (`crates/binary-jolt-arith/src/trace_exponent.rs::TraceExponent::try_from`,
  `crates/binary-jolt-verifier/src/statement.rs::check_cycles`). Rust checks the other bounds in
  `crates/binary-jolt-arith/src/layout.rs::Layout::check_domain` and
  `crates/binary-jolt-verifier/src/statement.rs::check_layout`. Both the Rust layout and
  Lean's `TrustedProgram.ofRows` cap the bytecode exponent at 28
  (`crates/binary-jolt-arith/src/configuration.rs::Configuration::max_log_bytecode`).
* `encoded` assumes the packed-row identities `RowsEncoded`. Trusted preprocessing supplies
  the bytecode rows. `Admitted.pubAt` combines them with data from the statement and header.
  The identities relate the public fields to the packed sheet that Rust reads
  (`crates/binary-jolt-arith/src/codec.rs::Codec::encode`). Lean proves its check equivalent to
  the predicate (`rowsEncodedCheck_iff`) and gives `Admitted.encoded`. Generated kernel proofs
  check concrete examples (`Tests/Protocol/Bytecode.lean::tableA_encoded`).
* `aligned` assumes PC and offset alignment of the supplied program (`Program.Aligned`).
  Lean proves `programOf_aligned` for the program decoded from any public rows.
* `admits` assumes that the program lists no M instruction. By inspection Rust's RV64I
  lowering rejects M even for destination `x0`
  (`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row`,
  `crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::admit`).
  Lean proves `programOf_admits` for the decoded program. A `NOOP` row alone cannot identify
  the original source instruction. `Rv64i.cycle_sound_all` needs the restriction because
  the lane relation does not constrain M results.
* `lists` assumes that every valid row represents an instruction of `prog` (`ListsProgram`).
  For `prog := programOf pub lowestAddress`, `programOf_encodes` proves this and the converse
  (`ProgramRows`) given `PcRangeFits` and `SourceRows`. Lean supplies these from the checked
  program (`Admitted.pcRange` and `Admitted.sourceRows`, with `Verifier/SourceRows.lean::sourceRowsCheck_iff`).
  The connection to Rust's lowering rests on reading
  (`crates/binary-jolt-verifier/src/program.rs::PublicProgram::lower`). A separately supplied
  source program still needs the alignment, instruction-set and row premises.
* `constraints` assumes `ConstraintEquations` on `bits` for some `r₆` and `claimedRow`.
  Only `ColumnClaimsCorrect` uses these witnesses, and `columnRow bits r₆` supplies the row.
  `LaneRowsHold`, `RoutedWitnessMatches` and `ChunksOneHot` are ideal table properties.
  The verifier checks sampled sum-check claims. Lean has no probabilistic argument from
  acceptance to those properties. The soundness proof (`docs/book/src/security/proofs.md`) bounds
  acceptance of false execution statements on paper under premise [A] and other assumptions. Failure
  of the equations on a particular table is a different event.

  Some entries have simpler evidence. `Verifier/Stages/Memory/Bytecode.lean::run_halts`
  derives the public check `FinalRowHalts` from an accepting replay of Lean's bytecode stage.
  `InitialMemory` and `PcSuccessor` hold on every table (`Protocol/Constraints/Lemmas.lean`,
  `initialMemory_holds` and `pcSuccessor_holds`). `BitsBoolean` is a commitment premise
  that no batch checks. `ProtectionPremises.keep` is separate from `ConstraintEquations`.

The PC range (`PublicRows.PcRangeFits`) is not a separate premise: `FinalRowHalts`, part of
`ConstraintEquations`, includes it. The layout's fit in one sheet (`Layout.Admissible`) is not a
premise: a column at or past 256 reads as zero on every table (`Tables.column`,
`Layout.readColumn`), both in the constraints and in `extract`. -/
structure SoundPremises {F : Type} [Field F] [CharP F 2] {logT : ℕ} (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Word) (panic : Bool) (prog : Program) : Prop where
  /-- The exponents satisfy `ExponentRange`, which permits `logT = 32`. Rust admits `logT` from
  1 through 31. -/
  dims : ExponentRange logT widths
  /-- The public rows satisfy the packed-row identities. -/
  encoded : RowsEncoded lowestAddress pub
  /-- The program is aligned. -/
  aligned : prog.Aligned
  /-- The program lists no M instruction. -/
  admits : prog.Admits false
  /-- Every valid row is an instruction of the program. -/
  lists : ListsProgram prog lowestAddress pub
  /-- The constraint entries hold at some terminal point and claimed row. -/
  constraints : ∃ (r₆ : Fin logT → F) (claimedRow : Fin Protocol.Layout.width → F),
    ConstraintEquations widths bits pub lowestAddress panic r₆ claimedRow

/-- A trace `σ` of `T` cycles is a run of `prog` in the window `w` that the public data
accepts: it starts at `initialState pub`, each cycle is one machine step, the final PC fetches
the halt that `panic` selects, and the final RAM matches the public outputs (`OutputsMatch`).
Rust checks the final PC's alignment and bounds
(`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`). For public programs in the
`Single` and `Last` roles, Rust also checks that the row at the final PC matches the declared halt
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`). -/
structure TraceRuns {a b T : ℕ} (prog : Program) (w : Window (2 ^ a)) (pub : PublicRows a b)
    (panic : Bool) (σ : Fin (T + 1) → State (2 ^ a)) : Prop where
  /-- The trace starts at the initial state of the public data. -/
  initial : σ 0 = initialState pub
  /-- Each cycle is one machine step. -/
  steps : ∀ j : Fin T, step prog w (σ j.castSucc) = some (σ j.succ)
  /-- The final PC fetches the selected halt. -/
  halts : prog (σ (Fin.last T)).pc = some (haltInstr panic)
  /-- The final RAM matches the public outputs. -/
  outputs : OutputsMatch pub (σ (Fin.last T))

/-- **Soundness of the extractor.** For every committed table `bits` over $T=2^{\mathit{logT}}$
cycles, public rows `pub`, lowest RAM address and panic bit, and every program `prog`: if the
premises hold (`SoundPremises`), the extracted trace `extract widths bits pub` is a run of `prog`
that the public data accepts (`TraceRuns`), in the window `windowOf` of the lowest address. The
window's two hypotheses are Rust's `LowestAddressNotAligned` and `RamRangeOverflow` checks
(`crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`, reached through `Layout::new`).
The field needs decidable equality only so that `extract` can read entries; on a table
of 0s and 1s (`BitsBoolean`) the reading is
exact. The proof reduces cycle by cycle to `Rv64i.cycle_sound_all`. -/
def ExtractSound : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (logT : ℕ) (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (panic : Bool) (prog : Program) (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64),
    SoundPremises widths bits pub lowestAddress panic prog →
      TraceRuns prog (windowOf _ lowestAddress haligned hfits) pub panic (extract widths bits pub)

/-- A run-accepting trace is a `run`: `run prog w T (σ 0) = some (σ (Fin.last T))`. With
`ExtractSound` this gives the run form of soundness,
`run prog w (2 ^ logT) (initialState pub) = some (extract widths bits pub (Fin.last _))`. -/
def RunOfTraceRuns : Prop :=
  ∀ (a b T : ℕ) (prog : Program) (w : Window (2 ^ a)) (pub : PublicRows a b) (panic : Bool)
    (σ : Fin (T + 1) → State (2 ^ a)),
    TraceRuns prog w pub panic σ → run prog w T (σ 0) = some (σ (Fin.last T))

/-! ## Completeness -/

/-- The premises of completeness on the public rows `pub`, a program `prog`, a window `w`, the
panic bit and the trace exponent, with final state `σ`.

* `requiresAlignment`: the window requires aligned data accesses (`w.zicclsm = false`), as the
  RV64I access lines do.
* `admissible`: the layout fits in one sheet (`Layout.Admissible`), so that every chunk column
  of `committedRow` exists. Rust's native constructor chooses only one-sheet chunk counts
  (`crates/binary-jolt-arith/src/layout.rs::chunk_count_candidates`) and returns
  `NoChunkLayout` when none fits (`crates/binary-jolt-arith/src/layout.rs::Layout::new_with_configuration`).
* `pcRange`: the PC range fits (`PublicRows.PcRangeFits`), which `FinalRowHalts` requires and
  which makes $(\mathrm{pc}-\mathrm{pc}_{\rm base})/4$ the row of each PC.
* `rows`: every instruction of `prog` has its row (`ProgramRows`), so that each fetched PC has a
  row for the bytecode chunks to select.
* `admits`: `prog` lists no M instruction (`Program.Admits` at `false`), as Rust's lowering
  requires of every source instruction. `Rv64i.cycle_complete_all` needs it.
* `runs`: the run of $T=2^{\mathit{logT}}$ cycles from `initialState pub` exists and ends at `σ`.
* `halts`: `σ` fetches the halt that `panic` selects, as the halt check requires.
* `final`: the declared final PC is `σ`'s PC, as `PcSuccessor` requires at the last cycle.
* `outputs`: the final RAM matches the public outputs (`OutputsMatch`), as `OutputsAgree`
  requires. -/
structure HonestPremises {logT : ℕ} (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths)) : Prop where
  /-- The window's `zicclsm` flag is false, so the machine requires every data access of $n$
  bytes to start at a multiple of $n$. Completeness needs this because the RV64I access lines
  check alignment: they reject a misaligned access, which a window with `zicclsm` true allows. -/
  requiresAlignment : w.zicclsm = false
  /-- The layout fits in one sheet. -/
  admissible : Protocol.Layout.Admissible widths
  /-- The PC range fits. -/
  pcRange : pub.PcRangeFits
  /-- Every instruction of the program has its row. -/
  rows : ProgramRows prog w.lowestAddress pub
  /-- The program lists no M instruction. -/
  admits : prog.Admits false
  /-- The run of $2^{\mathit{logT}}$ cycles from the initial state ends at `σ`. -/
  runs : run prog w (2 ^ logT) (initialState pub) = some σ
  /-- The final state fetches the selected halt. -/
  halts : prog σ.pc = some (haltInstr panic)
  /-- The declared final PC is the final state's PC. -/
  final : pub.final = σ.pc
  /-- The final RAM matches the public outputs. -/
  outputs : OutputsMatch pub σ

/-- **Completeness of the honest table.** If a run of `prog` from `initialState pub` halts after
$T=2^{\mathit{logT}}$ cycles at the selected halt with the public outputs (`HonestPremises`), then
every constraint entry holds on its honest table `honestBits` at every terminal point `r₆`, with the
true column evaluation `columnRow` as the claimed row. The proof reduces cycle by cycle to
`Rv64i.cycle_complete_all`, whose witness `honestCycle` records. -/
def HonestComplete : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] (logT : ℕ) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths)),
    HonestPremises (logT := logT) widths pub prog w panic σ →
      let bits := honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)
      ∀ r₆ : Fin logT → F,
        ConstraintEquations widths bits pub w.lowestAddress panic r₆ (columnRow bits r₆)

/-- **The extractor recovers the honest run.** Under the premises of completeness, `extract`
applied to the honest table of the run returns the run's state at every cycle `j`:
`run prog w j (initialState pub) = some (extract … j)`. -/
def ExtractHonest : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (logT : ℕ) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths)),
    HonestPremises (logT := logT) widths pub prog w panic σ →
      ∀ j : Fin (2 ^ logT + 1), run prog w j.val (initialState pub) =
        some (extract widths (honestBits F (logT := logT) widths pub.pcBase prog w
          (initialState pub)) pub j)

/-! ## The Sail lift -/

/-- Every store that the run of `prog` from `σ₀` executes refines to one Sail step: for each
reachable state `σ` that fetches a store and steps to `σ'`, every Sail state representing `σ`
takes one `try_step` to a Sail state representing `σ'`. Only the stores of this run are
covered.

`sailExtractSound` assumes this property. `storesRefineOfProtection` proves it from
`SoundPremises`, the window hypotheses and `ProtectionPremises`. `Window.locate` keeps a successful
machine store inside the tracked RAM, but a store can still change a byte that `Represents.intact`
(`CodeIntact`) requires to keep its image value. The verifier calls `RamProtection::draw` on
every proof (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`),
and `memory.value` adds the protection term to its RAM member on every proof
(`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`).
The mask includes RAM words that overlap the code range
(`upstream/common/src/protected_words.rs::ProtectedWords::new`). `ConstraintEquations` omits
that protection. `step_refines_load` and `step_refines_of_not_access` cover the other
instructions before the first halt without a store premise. No cycle
before the first halt fetches `ECALL`, because a run that fetches `ECALL` never halts
(`run_ecall_not_halted`). -/
def StoresRefine {K : ℕ} (prog : Program) (image : ℕ → Option (BitVec 8)) (w : Window K)
    (σ₀ : State K) : Prop :=
  ∀ (n : ℕ) (σ σ' : State K) (i : Instr), run prog w n σ₀ = some σ → prog σ.pc = some i →
    i.isStore = true → step prog w σ = some σ' →
      ∀ s, Represents prog image w σ s →
        ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s'

/-- **The Sail lift of soundness.** Under the premises of soundness, for every Sail state `s₀`
that represents the extracted initial state (`Represents`, for a code image `image`) and every
run whose stores refine (`StoresRefine`), there is a first halt `n` of the extracted trace: the
states before `n` do not halt, state `n` fetches the selected halt and matches the public
outputs, and for every `m ≤ n`, `WholeRun.sailRun` (up to `m` calls of Sail's `try_step 0 false`,
stopping on error) reaches from `s₀` a state representing extracted state `m`.

The Sail initial state is a hypothesis, not a construction. `Represents` fixes the PC,
registers, RAM, code bytes and the platform facts (`misa`, HTIF, PMA, the window and `mprv`)
that the public data does not determine. A builder of a Sail state from public data, as
jolt-qed's `JoltInstance.sail_soundness` uses, instantiates this statement once it is shown to
represent `initialState pub`. Cycles after the first halt are not lifted: the machine repeats
the halt, while Sail traps or stops there. No cycle before it fetches `ECALL`, because a run
that fetches `ECALL` never halts (`run_ecall_not_halted`). -/
def SailExtractSound : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (logT : ℕ) (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (panic : Bool) (prog : Program) (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
    (image : ℕ → Option (BitVec 8)) (s₀ : SailState),
    SoundPremises widths bits pub lowestAddress panic prog →
      let w := windowOf _ lowestAddress haligned hfits
      let σ := extract widths bits pub
      Represents prog image w (σ 0) s₀ → StoresRefine prog image w (σ 0) →
        ∃ n : Fin (2 ^ logT + 1), (∀ m < n, ¬ Halted prog (σ m)) ∧
          prog (σ n).pc = some (haltInstr panic) ∧ OutputsMatch pub (σ n) ∧
          ∀ m ≤ n, ∃ s, WholeRun.sailRun m.val s₀ = .ok () s ∧ Represents prog image w (σ m) s

/-! ## Stores under RAM protection -/

/-- **A store that keeps the code words refines Sail.** If the machine steps from a state that
`Represents` a Sail state by a store that leaves every word holding a listed instruction byte
unchanged (`KeepsWords (CodeWord prog w)`), Sail's `try_step` retires the store, keeps the hart
active and lands in a state that represents the successor. The hypothesis is what
`Represents.intact` needs. A code byte inside the window keeps its value, hence its image value.
A code byte outside the window keeps its value because Sail's write changes only the bytes it
stores, and `Window.locate` puts every byte of a machine store inside the window.
`Represents.code` does not place the code inside the window, so the proof needs both cases. -/
def StepRefinesStore : Prop :=
  ∀ (K : ℕ) (prog : Program) (image : ℕ → Option (BitVec 8)) (w : Window K) (σ σ' : State K)
    (s : SailState) (i : Instr),
    Represents prog image w σ s → prog σ.pc = some i → i.isStore = true →
      step prog w σ = some σ' → KeepsWords (CodeWord prog w) σ σ' →
        ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s'

/-- Every RAM word that holds a byte of a valid public row is protected: for a valid row `k`, a
byte offset below 4 and a word of the $2^a$-word window above `lowestAddress` that holds the byte
at $\mathrm{pc}_k$ plus that offset, `ProtectedWord ws` holds at the word. This is a fact about
public data. Rust's mask covers the code hull
$[\mathrm{pc}_{\rm base},\mathrm{pc}_{\rm base}+4\cdot\mathrm{extent})$, clipped to the window
(`common/src/protected_words.rs::ProtectedWords::new`), and every valid row lies in the hull. -/
def CodeProtected {a b : ℕ} (lowestAddress : Word) (pub : PublicRows a b) (ws : List (ℕ × ℕ)) :
    Prop :=
  ∀ (k : Fin (2 ^ b)) (byte : ℕ) (word : Fin (2 ^ a)), pub.valid k = true → byte < 4 →
    wordHolds lowestAddress word.val ((pub.pc k).toNat + byte) → ProtectedWord ws word

/-- The premises that RAM protection adds to `SoundPremises`, for the protected word intervals
`ws` of `ProtectedWords::ranges`.

* `keep` assumes the ideal protection entry `ProtectedStoresKeep` on `bits`.
  Rust samples protection claims in `memory.read` and `memory.value`
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`).
  Lean proves the entry for honest runs under `RunKeeps` (`honestCompleteProtected`).
  Deriving it from verifier acceptance remains open.
* `code`: the mask covers every byte of every valid row (`CodeProtected`).
* `rows`: every instruction of `prog` has its row (`ProgramRows`). `Represents.intact` constrains
  every instruction `prog` lists, while the mask covers only the public rows; without this
  premise `prog` could list an instruction in an unprotected word that a store overwrites. The
  public program `programOf pub lowestAddress` satisfies it under the hypotheses of
  `ProgramOfEncodes`. For the source program decoded from the image, supplying it is open work.

`Verifier.admitCoversCode` proves `code` when `admit s h = .ok adm`. It requires successful
admission, since an arbitrary `Admitted` record need not carry the lowest-address equality. -/
structure ProtectionPremises {F : Type} [Field F] [CharP F 2] {logT : ℕ} (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Word) (prog : Program) (ws : List (ℕ × ℕ)) : Prop where
  /-- The protection entry holds. -/
  keep : ProtectedStoresKeep widths bits pub ws
  /-- The mask covers every byte of every valid row. -/
  code : CodeProtected lowestAddress pub ws
  /-- Every instruction of the program has its row. -/
  rows : ProgramRows prog lowestAddress pub

/-- **Protection makes the stores refine.** Under the premises of soundness and of protection,
every store of the run from the extracted initial state refines Sail (`StoresRefine`). The
proof shows that each cycle keeps every protected word (`ProtectedStoresKeep` with one-hot RAM
chunks), that every word holding a listed instruction byte is protected (`ProgramRows` and
`CodeProtected`), and that every state of the run is a state of the extracted trace, since the
final state halts and a halt steps to itself; then it applies `StepRefinesStore`. -/
def StoresRefineOfProtection : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (logT : ℕ) (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (panic : Bool) (prog : Program) (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
    (ws : List (ℕ × ℕ)) (image : ℕ → Option (BitVec 8)),
    SoundPremises widths bits pub lowestAddress panic prog →
      ProtectionPremises widths bits pub lowestAddress prog ws →
        StoresRefine prog image (windowOf _ lowestAddress haligned hfits) (extract widths bits pub 0)

/-- **The Sail lift of soundness under RAM protection.** `SailExtractSound` with the premises
of protection (`ProtectionPremises`) in place of `StoresRefine`. It follows from
`SailExtractSound` and `StoresRefineOfProtection`. -/
def SailExtractSoundProtected : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (logT : ℕ) (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (panic : Bool) (prog : Program) (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
    (ws : List (ℕ × ℕ)) (image : ℕ → Option (BitVec 8)) (s₀ : SailState),
    SoundPremises widths bits pub lowestAddress panic prog →
      ProtectionPremises widths bits pub lowestAddress prog ws →
        let w := windowOf _ lowestAddress haligned hfits
        let σ := extract widths bits pub
        Represents prog image w (σ 0) s₀ →
          ∃ n : Fin (2 ^ logT + 1), (∀ m < n, ¬ Halted prog (σ m)) ∧
            prog (σ n).pc = some (haltInstr panic) ∧ OutputsMatch pub (σ n) ∧
            ∀ m ≤ n, ∃ s, WholeRun.sailRun m.val s₀ = .ok () s ∧ Represents prog image w (σ m) s

/-- **Completeness under RAM protection.** `HonestComplete` with the protection entry added to
the conclusion, for a run whose $2^{\mathit{logT}}$ steps each keep every protected word
(`RunKeeps … (ProtectedWord ws)`). This is the protocol's restriction: a store may write a
protected word only with its existing value (`docs/book/src/03-execution.md`). For an access the
tracer observes under the installed mask, it agrees with
the tracer's check, which rejects a store whose old and new words differ at a protected word
and accepts one that writes the existing value
(`crates/binary-jolt-tracer/src/source_trace/memory.rs::check_store_word`). Without the
premise the statement fails: `exec` lets a store overwrite a listed instruction and the run can
still halt with the public outputs, while its honest table violates `ProtectedStoresKeep`. -/
def HonestCompleteProtected : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] (logT : ℕ) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths))
    (ws : List (ℕ × ℕ)),
    HonestPremises (logT := logT) widths pub prog w panic σ →
      RunKeeps prog w (2 ^ logT) (initialState pub) (ProtectedWord ws) →
        let bits := honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)
        (∀ r₆ : Fin logT → F,
          ConstraintEquations widths bits pub w.lowestAddress panic r₆ (columnRow bits r₆)) ∧
        ProtectedStoresKeep widths bits pub ws

end BinaryJoltQed.Run
