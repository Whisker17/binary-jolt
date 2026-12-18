import BinaryJoltQed.Constraints.Run.Defs.Honest
import BinaryJoltQed.Machine.Run.Defs

/-!
# Whole runs of a configured proof: the statements

Two groups of statements, for the configuration of mask 3 (RV64I with M and Zicclsm).

From Sail to the machine: one machine step that keeps the code words is one successfully
retiring Sail step (`SailStepOfExec`); a successfully retiring Sail step lands at the PC of the
machine step (`SailNextPc`), which therefore stays inside the program when the next PC is listed
(`StaysInsideOfSailRetires`); an admissible Sail run is a machine run (`MachineRunOfSailRun`); and
padding an admissible Sail run gives the completeness premises (`HonestPremisesOfSailRun`).

Whole runs: the configured extractor gives a run of the program that ends at the declared final
PC (`ConfiguredExtractSound`) and keeps every protected word (`ConfiguredRunKeepsOfProtection`),
the honest witness exists and satisfies every configured entry (`ConfiguredHonestComplete`), and
the extracted run lifts to an admissible Sail run under RAM protection
(`ConfiguredStoresRefineOfProtection`, `ConfiguredSailExtractSound`).

These are statements about the ideal entries, not about the protocol. No challenge is sampled,
so completeness has no error term; the sampler error of the protocol's completeness belongs to
the statement over verifier acceptance.

## Main statements

* `SailStepOfExec`: a machine step that keeps the code words is one retiring Sail step.
* `SailNextPc`: a retiring Sail step lands at the PC of the machine step.
* `StaysInsideOfSailRetires`: a retiring Sail step to a listed PC stays inside the program.
* `MachineRunOfSailRun`: an admissible Sail run is a machine run that keeps its protected words.
* `HonestPremisesOfSailRun`: an admissible Sail run within the trace bound gives `HonestPremises`.
* `ConfiguredExtractSound`: configured extraction soundness, with the declared final PC.
* `ConfiguredRunKeepsOfProtection`: protection makes the extracted run keep the protected words.
* `ConfiguredHonestComplete`: configured completeness, with extraction and protection.
* `ConfiguredStoresRefineOfProtection`: protection makes the stores of the extracted run refine.
* `ConfiguredSailExtractSound`: the extracted run lifts to an admissible Sail run up to its first
  halt.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol (ProtectedWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## From Sail to the machine -/

/-- **One machine step is one retiring Sail step.** If `σ` is represented by Sail state `s`, the
program is aligned and lists at the aligned PC an instruction `i` other than `ECALL` and the
halts, `exec` gives `τ` at an aligned PC, and the step keeps every word holding a listed
instruction byte (`KeepsWords (CodeWord prog w)`), then Sail's `try_step` retires `i`
successfully (`SailRetires`) and lands in a state that represents `τ`. This generalizes
`Run.StepRefinesStore` to every instruction and to windows that allow misaligned accesses, which
the Sail platform performs byte by byte
(`third-party/sail-riscv-lean/LeanRV64D/PlatformConfig.lean::plat_enable_misaligned_access`,
`third-party/sail-riscv-lean/LeanRV64D/VmemUtils.lean::sys_misaligned_byte_by_byte`). -/
def SailStepOfExec : Prop :=
  ∀ (K : ℕ) (prog : Program) (image : ℕ → Option (BitVec 8)) (w : Window K) (σ τ : State K)
    (s : SailState) (i : Instr),
    prog.Aligned → Represents prog image w σ s → σ.pc.toNat % 4 = 0 → prog σ.pc = some i →
    i ≠ .ecall → i.isHalt = false → exec w i σ = some τ → τ.pc.toNat % 4 = 0 →
    KeepsWords (CodeWord prog w) σ τ →
      ∃ s', SailRetires s s' ∧ Represents prog image w τ s'

/-- **A retiring Sail step lands at the machine successor's PC.** If `σ` is represented by Sail
state `s`, the PC is aligned and lists an instruction `i` other than `ECALL` and the halts whose
data access stays inside the window (`AccessInWindow`), and Sail retires `i` successfully from `s`
to `s'` (`SailRetires`), then `exec` succeeds with some `τ` and the PC of `s'` is `τ.pc`. This
covers loads and stores, misaligned ones included, and the M instructions. -/
def SailNextPc : Prop :=
  ∀ (K : ℕ) (prog : Program) (image : ℕ → Option (BitVec 8)) (w : Window K) (σ : State K)
    (s s' : SailState) (i : Instr),
    Represents prog image w σ s → σ.pc.toNat % 4 = 0 → prog σ.pc = some i →
    i ≠ .ecall → i.isHalt = false → AccessInWindow w s i → SailRetires s s' →
      ∃ τ, exec w i σ = some τ ∧ SailPcIs s' τ.pc

/-- **A retiring Sail step to a listed PC stays inside the program.** Under the premises of
`SailNextPc`, if the PC of `s'` is listed (the next fetch of an admissible run, or its terminal
halt), then the machine step of `i` stays inside the program (`StaysInside`), the premise of
`Rv64i.step_of_sail`. -/
def StaysInsideOfSailRetires : Prop :=
  ∀ (K : ℕ) (prog : Program) (image : ℕ → Option (BitVec 8)) (w : Window K) (σ : State K)
    (s s' : SailState) (i : Instr) (pc : Word),
    Represents prog image w σ s → σ.pc.toNat % 4 = 0 → prog σ.pc = some i →
    i ≠ .ecall → i.isHalt = false → AccessInWindow w s i → SailRetires s s' →
    SailPcIs s' pc → (prog pc).isSome →
      StaysInside prog w σ i

/-- **An admissible Sail run is a machine run.** For an aligned program whose code words are
protected, an admissible Sail run of `n` steps (`AdmissibleSailRun`) is represented by a machine
trace `σ` of `n` steps: `σ 0` is `Run.initialState pub`, each step is a machine step, each Sail
state represents the machine state of the same index, the last machine state fetches the selected
halt with the public outputs, and the run keeps every protected word (`RunKeeps`). -/
def MachineRunOfSailRun : Prop :=
  ∀ (a b : ℕ) (prog : Program) (image : ℕ → Option (BitVec 8)) (w : Window (2 ^ a))
    (pub : PublicRows a b) (panic : Bool) (isProtected : Fin (2 ^ a) → Prop) (n : ℕ)
    (s : Fin (n + 1) → SailState),
    prog.Aligned → (∀ k, CodeWord prog w k → isProtected k) →
    AdmissibleSailRun prog image w pub panic isProtected n s →
      ∃ σ : Fin (n + 1) → State (2 ^ a), σ 0 = BinaryJoltQed.Run.initialState pub ∧
        (∀ m : Fin n, step prog w (σ m.castSucc) = some (σ m.succ)) ∧
        (∀ m, Represents prog image w (σ m) (s m)) ∧
        prog (σ (Fin.last n)).pc = some (BinaryJoltQed.Run.haltInstr panic) ∧
        BinaryJoltQed.Run.OutputsMatch pub (σ (Fin.last n)) ∧
        RunKeeps prog w n (BinaryJoltQed.Run.initialState pub) isProtected

/-- **Padding an admissible Sail run gives the completeness premises.** For a valid public
instance of `cfg` (`Constraints.Run.ValidInstance`) whose mask covers every byte of every valid
row (`Run.CodeProtected`), an admissible Sail run of `n ≤ 2^logT` steps in the window
`Constraints.Run.windowOf cfg` that keeps the protected words of `ws` gives a final state `σ` with
`Constraints.Run.HonestPremises`: the machine run of `n` steps, padded by repeating the halt up to
$2^{\mathit{logT}}$ steps, ends at `σ`. The padded run also keeps the protected words, which
`ConfiguredHonestComplete` needs for the protection entry. -/
def HonestPremisesOfSailRun : Prop :=
  ∀ (cfg : Configuration) (logT : ℕ) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (prog : Program) (h : Constraints.Run.ValidInstance cfg logT widths pub lowestAddress prog)
    (image : ℕ → Option (BitVec 8)) (panic : Bool) (ws : List (ℕ × ℕ)) (n : ℕ)
    (s : Fin (n + 1) → SailState),
    let w := Constraints.Run.windowOf cfg (logKRam widths) lowestAddress h.windowAligned
      h.windowFits
    n ≤ 2 ^ logT → BinaryJoltQed.Run.CodeProtected lowestAddress pub ws →
    AdmissibleSailRun prog image w pub panic (ProtectedWord ws) n s →
      ∃ σ : State (2 ^ logKRam widths),
        Constraints.Run.HonestPremises (logT := logT) cfg widths pub prog w panic σ ∧
        RunKeeps prog w (2 ^ logT) (BinaryJoltQed.Run.initialState pub) (ProtectedWord ws)

/-! ## Whole runs of mask 3 -/

/-- **Configured extraction soundness for mask 3.** For the configuration of mask 3, every
committed table `bits` over $T=2^{\mathit{logT}}$ cycles, straddle records `records`, configured
routes, public rows, lowest RAM address, panic bit and program: if the configured premises hold
(`Constraints.Run.SoundPremises`), the configured extracted trace (`Constraints.Run.extract`) is a
run of the program that the public data accepts (`Run.TraceRuns`), in the window
`Constraints.Run.windowOf cfg`, which allows misaligned accesses, and its last state is at the
declared final PC `pub.final`. The proof reduces cycle by cycle to
`Rv64i.Configured.CycleSoundZicclsm` through `Constraints.Run.ExtractionStepEq`; the final PC
comes from the final-row entry. -/
def ConfiguredExtractSound : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration), cfg.mask = 3 →
    ∀ (logT : ℕ) (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
      (records : List StraddleRecord)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
      (routes : Constraints.Run.ConfiguredRoutes cfg) (panic : Bool) (prog : Program)
      (haligned : lowestAddress.toNat % 8 = 0)
      (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64),
      Constraints.Run.SoundPremises cfg widths bits records pub lowestAddress routes panic prog →
        BinaryJoltQed.Run.TraceRuns prog
          (Constraints.Run.windowOf cfg _ lowestAddress haligned hfits) pub panic
          (Constraints.Run.extract cfg widths bits records pub) ∧
        (Constraints.Run.extract cfg widths bits records pub (Fin.last _)).pc = pub.final

/-- **Protection makes the extracted run keep the protected words, for mask 3.** Under the
configured premises of soundness and of protection (`Constraints.Run.ProtectionPremises`), the
run of $2^{\mathit{logT}}$ steps from `Run.initialState pub` keeps every word of the protected
intervals `ws` (`RunKeeps`). A store that writes two words keeps both: the native half of
`Constraints.Run.ProtectionHolds` covers the native store and its record half covers both words a
straddle record writes. -/
def ConfiguredRunKeepsOfProtection : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration), cfg.mask = 3 →
    ∀ (logT : ℕ) (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
      (records : List StraddleRecord)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
      (routes : Constraints.Run.ConfiguredRoutes cfg) (panic : Bool) (prog : Program)
      (haligned : lowestAddress.toNat % 8 = 0)
      (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64) (ws : List (ℕ × ℕ)),
      Constraints.Run.SoundPremises cfg widths bits records pub lowestAddress routes panic prog →
      Constraints.Run.ProtectionPremises cfg widths bits records pub lowestAddress prog ws →
        RunKeeps prog (Constraints.Run.windowOf cfg _ lowestAddress haligned hfits) (2 ^ logT)
          (BinaryJoltQed.Run.initialState pub) (ProtectedWord ws)

/-- **Configured completeness for mask 3.** For the configuration of mask 3, a run that halts
after $T=2^{\mathit{logT}}$ cycles at the selected halt with the public outputs
(`Constraints.Run.HonestPremises`), every integer argument `arg`, and configured routes that
realize the lane witness (`Constraints.Run.RoutesRealize`) and have the `StraddleLoad` family
whenever the run has a crossing load:

* an honest witness exists: a Boolean table, straddle records and M records that encode the run
  (`Constraints.Run.HonestEncoding`) with the encoder `arg.encode`;
* for every honest witness, with the 0/1 embedding of its table as `bits` and its straddle records:
  every configured entry holds at every terminal point `r₆`, with the true column evaluation
  `Run.columnRow` as the claimed row; every M record satisfies the BitZ equations `arg.Holds`; the
  configured extractor recovers the run at every cycle; and for every protected word intervals
  `ws` whose words the run keeps (`RunKeeps`), the protection entry holds, record increments
  included (`Constraints.Run.ProtectionHolds`).

For `Constraints.Run.laneRoute`, `Constraints.Run.CanonicalLaneRoutesCorrect` supplies
`RoutesRealize` from the layout bound in `HonestPremises`. `Constraints.Run.HonestWitnessProjects`
places the native table in the committed witness. `Constraints.Run.ConstraintEquationsOfNativeAgree`
transfers the entries, extraction and protection to sheet 0, and `Constraints.Run.HonestPlacedMRecords`
gives the BitZ checks on the records reconstructed from that sheet. -/
def ConfiguredHonestComplete : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration), cfg.mask = 3 →
    ∀ (logT : ℕ) (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
      (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths))
      (arg : Constraints.Run.IntegerArgument) (routes : Constraints.Run.ConfiguredRoutes cfg),
      Constraints.Run.HonestPremises (logT := logT) cfg widths pub prog w panic σ →
      Constraints.Run.RoutesRealize cfg widths pub w.lowestAddress routes →
      (routes.straddleLoad = false →
        Constraints.Run.crossingCount prog w (BinaryJoltQed.Run.initialState pub) (2 ^ logT)
          .load = 0) →
        (∃ (table : Fin (2 ^ logT) → Fin 256 → Bool) (straddle : List StraddleRecord)
            (integer : List Constraints.Run.MRecord),
          Constraints.Run.HonestEncoding cfg arg.encode widths pub prog w
            (BinaryJoltQed.Run.initialState pub) (2 ^ logT) table straddle integer) ∧
        ∀ (table : Fin (2 ^ logT) → Fin 256 → Bool) (straddle : List StraddleRecord)
          (integer : List Constraints.Run.MRecord),
          Constraints.Run.HonestEncoding cfg arg.encode widths pub prog w
            (BinaryJoltQed.Run.initialState pub) (2 ^ logT) table straddle integer →
          let bits : Fin (2 ^ logT) → Fin 256 → F :=
            fun j c => Protocol.Tables.ofBool (table j c)
          (∀ r₆ : Fin logT → F,
            Constraints.Run.ConstraintEquations cfg widths bits straddle pub w.lowestAddress
              routes panic r₆ (BinaryJoltQed.Run.columnRow bits r₆)) ∧
          (∀ record ∈ integer, arg.Holds record) ∧
          (∀ j : Fin (2 ^ logT + 1),
            run prog w j.val (BinaryJoltQed.Run.initialState pub) =
              some (Constraints.Run.extract cfg widths bits straddle pub j)) ∧
          ∀ ws : List (ℕ × ℕ),
            RunKeeps prog w (2 ^ logT) (BinaryJoltQed.Run.initialState pub) (ProtectedWord ws) →
              Constraints.Run.ProtectionHolds widths bits straddle pub ws

/-- **Protection makes the stores of the extracted run refine, for mask 3.** Under the configured
premises of soundness and of protection (`Constraints.Run.ProtectionPremises`), every store of
the run from the configured extracted initial state refines Sail (`Run.StoresRefine`). A straddling
store keeps a protected word through the record half of `Constraints.Run.ProtectionHolds`. -/
def ConfiguredStoresRefineOfProtection : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration), cfg.mask = 3 →
    ∀ (logT : ℕ) (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
      (records : List StraddleRecord)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
      (routes : Constraints.Run.ConfiguredRoutes cfg) (panic : Bool) (prog : Program)
      (haligned : lowestAddress.toNat % 8 = 0)
      (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
      (ws : List (ℕ × ℕ)) (image : ℕ → Option (BitVec 8)),
      Constraints.Run.SoundPremises cfg widths bits records pub lowestAddress routes panic prog →
      Constraints.Run.ProtectionPremises cfg widths bits records pub lowestAddress prog ws →
        BinaryJoltQed.Run.StoresRefine prog image
          (Constraints.Run.windowOf cfg _ lowestAddress haligned hfits)
          (Constraints.Run.extract cfg widths bits records pub 0)

/-- **The Sail lift of configured soundness for mask 3.** Under the configured premises of
soundness and of protection, for every Sail state `s₀` that represents the configured extracted
initial state, there are a first halt `n` of the extracted trace and Sail states `s 0 = s₀` to
`s n` that form an admissible Sail run (`AdmissibleSailRun`): each step retires successfully,
fetches a listed non-halting instruction whose access stays inside the window and keeps the
protected words, and the last state is at the declared final PC `pub.final` with the public
outputs. Each `s m` represents extracted state `m`, and the extracted states before `n` do not
halt. This is `Run.SailExtractSoundProtected` for the configured extractor and window, with the
Sail states returned. -/
def ConfiguredSailExtractSound : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration), cfg.mask = 3 →
    ∀ (logT : ℕ) (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
      (records : List StraddleRecord)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
      (routes : Constraints.Run.ConfiguredRoutes cfg) (panic : Bool) (prog : Program)
      (haligned : lowestAddress.toNat % 8 = 0)
      (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
      (ws : List (ℕ × ℕ)) (image : ℕ → Option (BitVec 8)) (s₀ : SailState),
      Constraints.Run.SoundPremises cfg widths bits records pub lowestAddress routes panic prog →
      Constraints.Run.ProtectionPremises cfg widths bits records pub lowestAddress prog ws →
        let w := Constraints.Run.windowOf cfg _ lowestAddress haligned hfits
        let σ := Constraints.Run.extract cfg widths bits records pub
        Represents prog image w (σ 0) s₀ →
          ∃ (n : ℕ) (hn : n ≤ 2 ^ logT) (s : Fin (n + 1) → SailState), s 0 = s₀ ∧
            AdmissibleSailRun prog image w pub panic (ProtectedWord ws) n s ∧
            (∀ m : Fin (n + 1),
              Represents prog image w (σ (Fin.castLE (Nat.succ_le_succ hn) m)) (s m)) ∧
            ∀ m : Fin (n + 1), m.val < n →
              ¬ Halted prog (σ (Fin.castLE (Nat.succ_le_succ hn) m))

end BinaryJoltQed.Machine.Run
