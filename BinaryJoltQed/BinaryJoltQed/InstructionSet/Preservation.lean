import BinaryJoltQed.InstructionSet.Laws
import BinaryJoltQed.Machine.Run.Defs

/-!
# A retired Sail step preserves the representation

`Represents.of_retires` turns a retired Sail step of any lawful instruction set into a successful
`exec` and carries `Represents` across it. The successor check of `step` (an aligned, listed PC)
comes from the next fetch or the final halt of the run. `Represents.retires` is the converse for the honest prover. A
store can overwrite the code bytes. Both theorems therefore assume that the listed code lies in
protected words. The first assumes that Sail keeps the bytes of those words, as
`Spec.AdmissibleRun.keepsProtected` does, and the second that the machine keeps the words.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open BinaryJoltQed.Rv64i BinaryJoltQed.Spec
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Machine.Run (SailKeepsWords)

noncomputable section

namespace BinaryJoltQed.Full.InstructionSet

variable {I : InstructionSet} {K : ℕ} {cfg : Configuration}

/-- If Sail keeps every byte of the protected words, the machine keeps the words. -/
theorem keepsWords_of_sail {w : Window K} {keep : Fin K → Prop} {σ τ : State K}
    {s s' : SailState} (before : StateAgrees w σ s) (after : StateAgrees w τ s')
    (keeps : SailKeepsWords w keep s s') : ∀ k, keep k → τ.ram k = σ.ram k := by
  intro k kept
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro n inside
  have same := Option.some.inj
    (((after.ram k (n / 8) (by omega)).symm.trans (keeps k kept (n / 8) (by omega))).trans
      (before.ram k (n / 8) (by omega)))
  have bit := congrArg (fun z : BitVec 8 => z.getLsbD (n % 8)) same
  simp only [BitVec.getLsbD_setWidth, Nat.mod_lt _ (by decide : 0 < 8), decide_true,
    Bool.true_and, BitVec.getLsbD_ushiftRight] at bit
  convert bit using 2 <;> omega

/-- If the machine keeps the protected words, Sail keeps every byte of them. -/
theorem sailKeeps_of_words {w : Window K} {keep : Fin K → Prop} {σ τ : State K}
    {s s' : SailState} (before : StateAgrees w σ s) (after : StateAgrees w τ s')
    (kept : ∀ k, keep k → τ.ram k = σ.ram k) : SailKeepsWords w keep s s' := by
  intro k isKept b inside
  rw [after.ram k b inside, before.ram k b inside, kept k isKept]

/-- At an aligned listed PC, Sail fetches a word that encodes the listed instruction. -/
theorem Represents.fetches {prog : I.Program} {image : Bytes} {w : Window K} {σ : State K}
    {s : SailState} {i : I.Instr} (represented : Represents prog image w σ s)
    (listed : prog σ.pc = some i) (aligned : σ.pc.toNat % 4 = 0) :
    ∃ bits, FetchesWord s σ.pc bits ∧ I.Decodes bits i := by
  obtain ⟨b0, b1, b2, b3, h0, h1, h2, h3, base, decodes, low, high⟩ := represented.code _ i listed
  have held := represented.intact _ i listed
  exact ⟨_, represented.state.fetchesWord aligned (held 0 (by decide) _ h0)
    (held 1 (by decide) _ h1) (held 2 (by decide) _ h2) (held 3 (by decide) _ h3) base low high,
    decodes⟩

/-- A step in which Sail keeps the protected words also keeps the code bytes. -/
theorem Represents.of_keeps {prog : I.Program} {image : Bytes} {w : Window K}
    {keep : Fin K → Prop} {σ τ : State K} {s s' : SailState}
    (represented : Represents prog image w σ s) (covered : CodeProtected prog w keep)
    (keeps : SailKeepsWords w keep s s') (agrees : StateAgrees w τ s') :
    Represents prog image w τ s' where
  state := agrees
  code := represented.code
  intact := by
    intro pc i listed b inside v byte
    obtain ⟨k, isKept, lower, upper⟩ := covered pc i listed b inside
    have split : pc.toNat + b = w.lowestAddress.toNat + 8 * k.val +
        (pc.toNat + b - (w.lowestAddress.toNat + 8 * k.val)) := by omega
    rw [split, keeps k isKept _ (by omega), ← split]
    exact represented.intact pc i listed b inside v byte

/-- A retired Sail step of an ordinary listed instruction whose accesses lie in the window is a
successful `exec`, and it preserves the representation. -/
theorem Represents.of_retires (lawful : I.Lawful) {prog : I.Program} {image : Bytes}
    {w : Window K} {keep : Fin K → Prop} {σ : State K} {s s' : SailState} {i : I.Instr}
    (represented : Represents prog image w σ s) (listed : prog σ.pc = some i)
    (aligned : σ.pc.toNat % 4 = 0) (enabled : I.Enabled cfg i)
    (policy : w.zicclsm = cfg.zicclsm) (ordinary : I.role i = .ordinary)
    (access : I.AccessesInWindow w s i) (covered : CodeProtected prog w keep)
    (keeps : SailKeepsWords w keep s s') (retires : I.Retires s s') :
    ∃ τ, I.exec w i σ = some τ ∧ Represents prog image w τ s' ∧ ∀ k, keep k → τ.ram k = σ.ram k := by
  obtain ⟨pc, bits, fetched, path⟩ := retires
  obtain rfl : σ.pc = pc := Option.some.inj (represented.state.pc.symm.trans fetched.1)
  obtain ⟨bits', fetched', decodes⟩ := represented.fetches listed aligned
  obtain rfl := fetched'.unique fetched
  rcases path with ⟨j, other, step⟩ | ⟨undecoded, _⟩
  · obtain rfl := lawful.unique decodes other
    obtain ⟨τ, executes, agrees⟩ :=
      lawful.sound represented.state fetched decodes enabled policy ordinary access step
    exact ⟨τ, executes, represented.of_keeps covered keeps agrees,
      keepsWords_of_sail represented.state agrees keeps⟩
  · exact (undecoded i decodes).elim

/-- The converse, for the honest prover: an ordinary machine step is a retired Sail step whose
accesses lie in the window. -/
theorem Represents.retires (lawful : I.Lawful) {prog : I.Program} {image : Bytes} {w : Window K}
    {keep : Fin K → Prop} {σ τ : State K} {s : SailState} {i : I.Instr}
    (represented : Represents prog image w σ s) (listed : prog σ.pc = some i)
    (enabled : I.Enabled cfg i) (policy : w.zicclsm = cfg.zicclsm)
    (ordinary : I.role i = .ordinary) (moves : step prog w σ = some τ)
    (covered : CodeProtected prog w keep) (kept : ∀ k, keep k → τ.ram k = σ.ram k) :
    ∃ s', I.AccessesInWindow w s i ∧ I.Retires s s' ∧ SailKeepsWords w keep s s' ∧
      Represents prog image w τ s' := by
  unfold step at moves
  split at moves
  case isFalse => cases moves
  rename_i aligned
  simp only [listed, Option.bind_eq_bind, Option.bind_some, Option.bind_eq_some_iff] at moves
  obtain ⟨τ', executes, successor⟩ := moves
  split at successor
  case isFalse => cases successor
  rename_i lands
  cases successor
  obtain ⟨bits, fetched, decodes⟩ := represented.fetches listed aligned
  obtain ⟨access, s', path⟩ := lawful.complete represented.state fetched decodes enabled policy
    ordinary executes aligned lands.1
  obtain ⟨τ'', executes', agrees⟩ :=
    lawful.sound represented.state fetched decodes enabled policy ordinary access path
  obtain rfl := Option.some.inj (executes.symm.trans executes')
  have keeps := sailKeeps_of_words represented.state agrees kept
  exact ⟨s', access, ⟨σ.pc, bits, fetched, .inl ⟨i, decodes, path⟩⟩, keeps,
    represented.of_keeps covered keeps agrees⟩

end BinaryJoltQed.Full.InstructionSet
