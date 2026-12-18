import BinaryJoltQed.Constraints.Run.Defs.Premises

/-!
# Sail runs that a configured proof can describe

An admissible Sail run is a sequence of Sail states, each one Sail step after the last, that
starts at a state representing the machine's initial state and that a configured proof can
describe: it fetches only listed, aligned instructions other than `ECALL` and the halts until its
last state, every data access stays inside the RAM window, every step keeps the bytes of every
protected word, and the last state sits at the declared final PC, which holds the halt the panic
bit selects, with the public outputs in RAM. Every condition after the initial state reads only
Sail states.

## Main definitions

* `SailPcIs`: the Sail PC.
* `SailRetires`: one Sail step that retires its instruction successfully.
* `AccessInWindow`: a load or store reads its address from Sail and `Window.locate` accepts it.
* `SailKeepsWords`: a Sail step keeps every byte of a set of RAM words.
* `SailOutputsMatch`: Sail memory holds the public I/O words on the I/O mask.
* `AdmissibleSailRun`: the conditions above on a sequence of Sail states.

## Main statements

None. `Machine/Run/Statements.lean` states that an admissible Sail run is a machine run
(`MachineRunOfSailRun`) and that padding it gives `HonestPremises` (`HonestPremisesOfSailRun`).
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Tables (PublicRows)

variable {K : ℕ}

/-- The Sail state `s` has PC `pc`. -/
def SailPcIs (s : SailState) (pc : Word) : Prop := s.regs.get? Register.PC = some pc

/-- Sail state `s` steps to `s'` by retiring one instruction successfully: `try_step 0 false`
returns `false` (the hart stays active) and lands in `s'`, and inside it `run_hart_active`
returns `Step_Execute (Retire_Success (), bits)` on the prelude state of `try_step`, which is `s`
with `minstret_increment` set from `should_inc_minstret` at the current privilege. The hart is
active, so `try_step` calls `run_hart_active`. The postlude of `try_step` also returns `false`
after a trap, so the first conjunct alone does not rule out traps.

Sail: `LeanRV64D/Step.lean::try_step`, `LeanRV64D/Step.lean::run_hart_active`;
`Hart/Step.lean::Step.try_step_base` reaches the same prelude state. -/
def SailRetires (s s' : SailState) : Prop :=
  try_step 0 false s = .ok false s' ∧
    ∃ (priv : Privilege) (inc : Bool) (bits : BitVec 32) (s₁ : SailState),
      s.regs.get? Register.cur_privilege = some priv ∧
      s.regs.get? Register.hart_state = some (.HART_ACTIVE ()) ∧
      should_inc_minstret priv s = .ok inc s ∧
      run_hart_active 0 (Step.setReg s Register.minstret_increment inc) =
        .ok (.Step_Execute (.Retire_Success (), bits)) s₁

/-- The data access of instruction `i` in Sail state `s` stays inside the window `w`: for a load
or store, the base register read from `s` plus the immediate is an address that `Window.locate`
accepts at the access width. `Window.locate` also requires alignment when `w.zicclsm` is
false. Other instructions access no data. On a state representing a machine state this is the
condition under which `exec` succeeds. -/
def AccessInWindow (w : Window K) (s : SailState) : Instr → Prop
  | .load op _ rs1 imm =>
    ∃ v, rX_bits (.Regidx rs1) s = .ok v s ∧ (w.locate (v + sext imm) op.width).isSome
  | .store op _ rs1 imm =>
    ∃ v, rX_bits (.Regidx rs1) s = .ok v s ∧ (w.locate (v + sext imm) op.width).isSome
  | _ => True

/-- From Sail state `s` to `s'`, every byte of every RAM word of the window `w` in `keep` keeps
its value. A store that writes two words is checked at each word separately. -/
def SailKeepsWords (w : Window K) (keep : Fin K → Prop) (s s' : SailState) : Prop :=
  ∀ k, keep k → ∀ b < 8,
    s'.mem.get? (w.lowestAddress.toNat + 8 * k.val + b) =
      s.mem.get? (w.lowestAddress.toNat + 8 * k.val + b)

/-- Sail memory holds the public I/O words on the I/O mask: for every word `k` with
`pub.ioMask k`, the eight bytes of word `k` of the window are those of `pub.valIo k`. On a state
representing a machine state this is `Run.OutputsMatch`. -/
def SailOutputsMatch {a b : ℕ} (w : Window (2 ^ a)) (pub : PublicRows a b) (s : SailState) :
    Prop :=
  ∀ k, pub.ioMask k = true → ∀ byte < 8,
    s.mem.get? (w.lowestAddress.toNat + 8 * k.val + byte) =
      some (((pub.valIo k) >>> (8 * byte)).setWidth 8)

/-- An admissible Sail run of `n` steps for program `prog`, code image `image`, window `w`,
public rows `pub`, panic bit `panic` and protected words `isProtected`: Sail states `s 0` to
`s n` with

* `initial`: `s 0` represents the machine's initial state `Run.initialState pub`;
* `steps`: each state is one Sail step after the last that retires its instruction successfully
  (`SailRetires`);
* `fetches`: each state before the last is at an aligned listed PC whose instruction is neither
  `ECALL` nor a halt, and whose data access stays inside the window (`AccessInWindow`);
* `keeps`: each step keeps every byte of every protected word (`SailKeepsWords`);
* `halts`: the last state is at the declared final PC `pub.final`, which is aligned and holds the
  halt `panic` selects;
* `outputs`: the last state holds the public outputs (`SailOutputsMatch`).

The trace bound $n\le T$ is a premise of the statements that use it. -/
structure AdmissibleSailRun {a b : ℕ} (prog : Program) (image : ℕ → Option (BitVec 8))
    (w : Window (2 ^ a)) (pub : PublicRows a b) (panic : Bool) (isProtected : Fin (2 ^ a) → Prop)
    (n : ℕ) (s : Fin (n + 1) → SailState) : Prop where
  /-- The first state represents the initial machine state. -/
  initial : Represents prog image w (BinaryJoltQed.Run.initialState pub) (s 0)
  /-- Each state is one successfully retiring Sail step after the last. -/
  steps : ∀ m : Fin n, SailRetires (s m.castSucc) (s m.succ)
  /-- Each state before the last fetches a listed, aligned, non-halting, non-`ECALL`
  instruction whose access stays inside the window. -/
  fetches : ∀ m : Fin n, ∃ pc i, SailPcIs (s m.castSucc) pc ∧ pc.toNat % 4 = 0 ∧
    prog pc = some i ∧ i ≠ .ecall ∧ i.isHalt = false ∧ AccessInWindow w (s m.castSucc) i
  /-- Each step keeps every protected word. -/
  keeps : ∀ m : Fin n, SailKeepsWords w isProtected (s m.castSucc) (s m.succ)
  /-- The last state is at the declared final PC, which holds the selected halt. -/
  halts : SailPcIs (s (Fin.last n)) pub.final ∧ pub.final.toNat % 4 = 0 ∧
    prog pub.final = some (BinaryJoltQed.Run.haltInstr panic)
  /-- The last state holds the public outputs. -/
  outputs : SailOutputsMatch w pub (s (Fin.last n))

end BinaryJoltQed.Machine.Run
