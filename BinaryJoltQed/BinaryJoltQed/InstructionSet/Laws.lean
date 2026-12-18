import BinaryJoltQed.InstructionSet.Defs

/-!
# The laws of an instruction set

`InstructionSet.Lawful` relates the decoder, the bytecode row and the machine step of an instruction
set to the configuration and to Sail. `Lawful.union` gives the laws of a union from those of its
members, if no word encodes instructions of two members.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open BinaryJoltQed.Rv64i BinaryJoltQed.Spec
open BinaryJoltQed.Bytecode (Configuration)

noncomputable section

namespace BinaryJoltQed.Full.InstructionSet

variable {K : ℕ}

/-- The laws of an instruction set. They are proved separately for each extension.
`sound` produces a successful `exec`. An instruction set whose `exec` fails where Sail retires an
enabled ordinary instruction with `AccessesInWindow` cannot satisfy it. `AccessesInWindow` is a
field of the set, so the whole-run statement must define its window condition through the
concrete access predicates. -/
structure Lawful (I : InstructionSet) : Prop where
  /-- A word encodes at most one instruction. -/
  unique : ∀ {bits i j}, I.Decodes bits i → I.Decodes bits j → i = j
  /-- Lowering accepts exactly the enabled instructions. -/
  lower_isSome : ∀ cfg lowestAddress pc i,
    (I.lower cfg lowestAddress pc i).isSome ↔ I.Enabled cfg i
  /-- No instruction lowers to a row with `Exit` set. -/
  lower_exit : ∀ {cfg lowestAddress pc i row},
    I.lower cfg lowestAddress pc i = some row → row.exit = false
  /-- If Sail retires an ordinary instruction whose accesses lie in the window, the machine takes a
  step that agrees with Sail's next state. -/
  sound : ∀ {K : ℕ} {cfg : Configuration} {w : Window K} {σ : State K} {s s' : SailState}
    {bits : BitVec 32} {i : I.Instr}, StateAgrees w σ s → FetchesWord s σ.pc bits →
    I.Decodes bits i → I.Enabled cfg i → w.zicclsm = cfg.zicclsm → I.role i = .ordinary →
    I.AccessesInWindow w s i → RetiresBy bits s s' (I.sail i) →
    ∃ τ, I.exec w i σ = some τ ∧ StateAgrees w τ s'
  /-- If the machine takes an ordinary step to an aligned PC, the accesses lie in the window and Sail
  retires the instruction. -/
  complete : ∀ {K : ℕ} {cfg : Configuration} {w : Window K} {σ τ : State K} {s : SailState}
    {bits : BitVec 32} {i : I.Instr}, StateAgrees w σ s → FetchesWord s σ.pc bits →
    I.Decodes bits i → I.Enabled cfg i → w.zicclsm = cfg.zicclsm → I.role i = .ordinary →
    I.exec w i σ = some τ → σ.pc.toNat % 4 = 0 → τ.pc.toNat % 4 = 0 →
    I.AccessesInWindow w s i ∧ ∃ s', RetiresBy bits s s' (I.sail i)

/-- The laws of the members give the laws of the union. The only condition across members is that no
word encodes instructions of two of them. -/
theorem Lawful.union {Id : Type} {sets : Id → InstructionSet} (each : ∀ id, (sets id).Lawful)
    (apart : ∀ {bits id id' i j}, (sets id).Decodes bits i → (sets id').Decodes bits j → id = id') :
    (InstructionSet.union sets).Lawful where
  unique := by
    rintro bits ⟨id, i⟩ ⟨id', j⟩ first second
    obtain rfl := apart first second
    exact congrArg _ ((each id).unique first second)
  lower_isSome cfg lowestAddress pc i := (each i.1).lower_isSome cfg lowestAddress pc i.2
  lower_exit {_ _ _ i _} := (each i.1).lower_exit
  sound {_ _ _ _ _ _ _ i} := (each i.1).sound
  complete {_ _ _ _ _ _ _ i} := (each i.1).complete

/-- A program of one member takes the same steps in the union. -/
theorem step_lift {Id : Type} {sets : Id → InstructionSet} (id : Id) (prog : (sets id).Program)
    (w : Window K) (σ : State K) :
    step (Program.lift (sets := sets) id prog) w σ = step prog w σ := by
  cases listed : prog σ.pc <;> simp [step, Program.lift, listed]

end BinaryJoltQed.Full.InstructionSet
