/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltBytecode/InstructionEquivalence/ProofSupport/RegisterAccess.lean
  JoltBytecode/InstructionEquivalence/Instructions/System/Common.lean
  JoltBytecode/InstructionEquivalence/ProofSupport/BitVecMasks.lean
  JoltBytecode/InstructionEquivalence/ProofSupport/BundleLemmas.lean
  JoltBytecode/InstructionEquivalence/ProofSupport/Projection.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; em-dashes in comments are colons; the docstrings of executable
definitions state a cost bound; comments on declarations that were not ported are removed; the
macros `reg_cases` and `register_preserve_xreg` have docstrings with their build-time cost; the
docstring of `System.setNextPCState` no longer describes Jolt's execution; `wX_update_regs` and
`stateAfterWrite` have docstrings with a cost; section banners and comments, a TODO and comments
that summarized lemmas are removed; the module comment names the declarations; the public lemmas
document register updates and address translation; the docstring of the private lemma
`rX_bits_stateAfterWrite_regidx_0` names the lemma it specializes.
-/
import BinaryJoltQed.Hart.State

/-!
# Register access in the Sail model

The tactic `reg_cases`, the command `register_preserve_xreg`, `wX_update_regs`, `stateAfterWrite`,
the lemmas `rX_bits_regidx_zero`, `wX_shape`, `wX_regs_spec`, `rX_after_wX`,
`rX_bits_stateAfterWrite_of_ne`, `wX_bits_stateAfterWrite` and `readReg_eq_of_get?`,
`System.setNextPCState`, `BitVec.and_not_eq_self_of_and_eq_zero`,
`translateAddr_load_data_of_machine_mprv_zero` and `Projection.jump_to_of_aligned`.

Register reads and writes use the same key for each nonzero index. Sail's x0 has no map entry.
-/

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/RegisterAccess.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false
set_option match.ignoreUnusedAlts true

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace JoltISA

end JoltISA

/-- `reg_cases r` splits a goal about the register index `r` into 32 goals, one for each value
of `r.toNat`, each with the hypothesis `h : i.toNat = k`.
Build-time cost: one `omega` call on a 32-way disjunction and one `rcases` producing 32 goals. -/
syntax "reg_cases" term : tactic
macro_rules
  | `(tactic| reg_cases $r:term) => `(tactic| (
      obtain ⟨i⟩ := $r
      have hi : i.toNat < 32 := i.isLt
      have hcases : i.toNat = 0 ∨ i.toNat = 1 ∨ i.toNat = 2 ∨ i.toNat = 3 ∨
        i.toNat = 4 ∨ i.toNat = 5 ∨ i.toNat = 6 ∨ i.toNat = 7 ∨
        i.toNat = 8 ∨ i.toNat = 9 ∨ i.toNat = 10 ∨ i.toNat = 11 ∨
        i.toNat = 12 ∨ i.toNat = 13 ∨ i.toNat = 14 ∨ i.toNat = 15 ∨
        i.toNat = 16 ∨ i.toNat = 17 ∨ i.toNat = 18 ∨ i.toNat = 19 ∨
        i.toNat = 20 ∨ i.toNat = 21 ∨ i.toNat = 22 ∨ i.toNat = 23 ∨
        i.toNat = 24 ∨ i.toNat = 25 ∨ i.toNat = 26 ∨ i.toNat = 27 ∨
        i.toNat = 28 ∨ i.toNat = 29 ∨ i.toNat = 30 ∨ i.toNat = 31 := by omega
      rcases hcases with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h |
                         h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h))

/-- Reading `x0` always yields zero and leaves the state unchanged. -/
theorem rX_bits_regidx_zero (s : SailState) :
    rX_bits (regidx.Regidx 0) s = .ok 0#64 s := by
  unfold rX_bits rX regval_from_reg zero_reg zeros
  simp [Sail.BitVec.toNatInt, bind, EStateM.bind, pure, EStateM.pure]

private theorem bitvec5_eq_ofNat_toNat (i : BitVec 5) :
    i = BitVec.ofNat 5 i.toNat := by
  apply BitVec.eq_of_toNat_eq
  simp

/-- `regs` with the general-purpose register of index `r` set to `regval_into_reg v`, and
unchanged for `x0`.
Cost: one match on the index and at most one hash-map insert. -/
noncomputable def wX_update_regs (r : regidx) (v : BitVec 64)
    (regs : Std.ExtDHashMap Register RegisterType) :
    Std.ExtDHashMap Register RegisterType :=
  match r with
  | ⟨i⟩ =>
    let w := regval_into_reg v
    match i.toNat with
    | 0 => regs
    | 1 => regs.insert Register.x1 w  | 2 => regs.insert Register.x2 w
    | 3 => regs.insert Register.x3 w  | 4 => regs.insert Register.x4 w
    | 5 => regs.insert Register.x5 w  | 6 => regs.insert Register.x6 w
    | 7 => regs.insert Register.x7 w  | 8 => regs.insert Register.x8 w
    | 9 => regs.insert Register.x9 w  | 10 => regs.insert Register.x10 w
    | 11 => regs.insert Register.x11 w | 12 => regs.insert Register.x12 w
    | 13 => regs.insert Register.x13 w | 14 => regs.insert Register.x14 w
    | 15 => regs.insert Register.x15 w | 16 => regs.insert Register.x16 w
    | 17 => regs.insert Register.x17 w | 18 => regs.insert Register.x18 w
    | 19 => regs.insert Register.x19 w | 20 => regs.insert Register.x20 w
    | 21 => regs.insert Register.x21 w | 22 => regs.insert Register.x22 w
    | 23 => regs.insert Register.x23 w | 24 => regs.insert Register.x24 w
    | 25 => regs.insert Register.x25 w | 26 => regs.insert Register.x26 w
    | 27 => regs.insert Register.x27 w | 28 => regs.insert Register.x28 w
    | 29 => regs.insert Register.x29 w | 30 => regs.insert Register.x30 w
    | _ => regs.insert Register.x31 w

/-- `s` with `wX_update_regs rd val` applied to its registers.
Cost: that of `wX_update_regs`, one match and at most one hash-map insert. -/
noncomputable def stateAfterWrite (s : SailState) (rd : regidx) (val : BitVec 64) : SailState :=
  { s with regs := wX_update_regs rd val s.regs }

/-- Sail's write and its callback return the state with just the selected entry updated. -/
theorem wX_bits_stateAfterWrite (rd : regidx) (v : BitVec 64) (s : SailState) :
    wX_bits rd v s = .ok () (stateAfterWrite s rd v) := by
  unfold wX_bits wX
  simp only [to_bits, stateAfterWrite]
  obtain ⟨index⟩ := rd
  have bound : index.toNat < 32 := index.isLt
  interval_cases h : index.toNat <;> rw [bitvec5_eq_ofNat_toNat index, h] <;> rfl

/-- Every integer register write succeeds. -/
theorem wX_shape (r : regidx) (v : BitVec 64) (s : SailState) :
    ∃ s', wX_bits r v s = .ok () s' := by
  exact ⟨_, wX_bits_stateAfterWrite r v s⟩

/-- Two successful runs from the same state return the same result and final state. -/
theorem eStateM_deterministic {σ ε α : Type} {m : EStateM ε σ α} {s : σ}
    {a1 a2 : α} {s1 s2 : σ}
    (h1 : m s = .ok a1 s1) (h2 : m s = .ok a2 s2) :
    a1 = a2 ∧ s1 = s2 := by
  rw [h1] at h2; cases h2; exact ⟨rfl, rfl⟩

/-- An integer register write succeeds and changes at most the register map. -/
theorem wX_shape_modify (r : regidx) (v : BitVec 64) (s : SailState) :
    ∃ s', wX_bits r v s = .ok () s' ∧ s' = { s with regs := s'.regs } := by
  simp [wX_bits_stateAfterWrite, stateAfterWrite]

/-- After a successful integer register write, all fields outside the register map agree. -/
theorem wX_eq_modify_regs (r : regidx) (v : BitVec 64) (s s' : SailState)
    (hw : wX_bits r v s = .ok () s') :
    s' = { s with regs := s'.regs } := by
  have ⟨s'', hs'', hmod⟩ := wX_shape_modify r v s
  have ⟨_, heq⟩ := eStateM_deterministic hw hs''
  subst heq; exact hmod

/-- `wX_update_regs` computes the register map after a Sail integer register write. -/
theorem wX_regs_spec (r : regidx) (v : BitVec 64) (s : SailState) :
    ∃ s', wX_bits r v s = .ok () s' ∧ s'.regs = wX_update_regs r v s.regs := by
  exact ⟨_, wX_bits_stateAfterWrite r v s, rfl⟩

/-- Reading a register immediately after insertion returns its new value. -/
theorem readReg_insert_self (reg : Register) (v : RegisterType reg) (s : SailState) :
    (Sail.ConcurrencyInterfaceV1.PreSail.readReg reg : SailM (RegisterType reg))
      { s with regs := s.regs.insert reg v } =
    .ok v { s with regs := s.regs.insert reg v } := by
  unfold Sail.ConcurrencyInterfaceV1.PreSail.readReg
  simp only [bind, get, getThe, EStateM.bind, EStateM.get, MonadStateOf.get,
             Std.ExtDHashMap.get?_insert_self, pure, EStateM.pure]

namespace System

/-- Inserting a value preserves lookups at all other keys. -/
theorem extDHashMap_get?_insert_of_ne {α : Type} [BEq α] [Hashable α]
    [LawfulBEq α] {β : α → Type} (m : Std.ExtDHashMap α β)
    {written read : α} (v : β written) (h : written ≠ read) :
    (m.insert written v).get? read = m.get? read := by
  rw [Std.ExtDHashMap.get?_insert]
  have hfalse : (written == read) = false := beq_false_of_ne h
  simp only [hfalse, Bool.false_eq_true]
  rw [dite_eq_right (by intro hf; cases hf)]

end System

/-- The nonzero integer registers occur in descending order in Sail's register enumeration.
The zero index reads a constant and does not select a key. -/
private def integerRegister (index : BitVec 5) (_ : index ≠ 0) : Register :=
  Register.ofNat (Register.x1.ctorIdx + 1 - index.toNat)

/-- Both operations on a nonzero index use the same 64-bit entry. The equality transports
its value to and from the dependent type of that entry in Sail's register map. -/
private theorem integer_access (index : BitVec 5) (nonzero : index ≠ 0) :
    let key := integerRegister index nonzero
    key.ctorIdx + index.toNat = Register.x1.ctorIdx + 1 ∧
    ∃ width : RegisterType key = BitVec 64,
      (∀ value registers, wX_update_regs (.Regidx index) value registers =
        registers.insert key (cast width.symm value)) ∧
      rX_bits (.Regidx index) =
        (LeanRV64D.readReg key >>= fun value => pure (cast width value)) := by
  revert nonzero
  have bound : index.toNat < 32 := index.isLt
  interval_cases h : index.toNat <;> rw [bitvec5_eq_ofNat_toNat index, h]
  · exact fun nonzero => (nonzero rfl).elim
  all_goals exact fun _ => ⟨rfl, rfl, fun _ _ => rfl, rfl⟩

/-- Distinct nonzero integer indices select distinct entries in the register map. -/
private theorem integerRegister_ne {written read : BitVec 5}
    (hw : written ≠ 0) (hr : read ≠ 0) (different : written ≠ read) :
    integerRegister written hw ≠ integerRegister read hr := by
  intro same
  have eq := (integer_access written hw).1.trans (integer_access read hr).1.symm
  rw [same] at eq
  exact different (BitVec.eq_of_toNat_eq (Nat.add_left_cancel eq))

/-- After `wX_update_regs`, a read of the same nonzero register returns the written value. -/
theorem rX_after_wX (r : regidx) (v : BitVec 64) (s : SailState)
    (hr : r ≠ regidx.Regidx 0) :
    rX_bits r { s with regs := wX_update_regs r v s.regs } =
    .ok v { s with regs := wX_update_regs r v s.regs } := by
  obtain ⟨index⟩ := r
  obtain ⟨width, write, read⟩ := (integer_access index (fun h => hr (congrArg regidx.Regidx h))).2
  rw [write, read]
  unfold LeanRV64D.readReg
  simp only [bind, EStateM.bind, readReg_insert_self, cast_cast, cast_eq, pure, EStateM.pure]

/-- In `stateAfterWrite`, a nonzero destination register holds the written value. -/
theorem rX_after_stateAfterWrite (rd : regidx) (v : BitVec 64) (s : SailState)
    (hrd : rd ≠ regidx.Regidx 0) :
    rX_bits rd (stateAfterWrite s rd v) = .ok v (stateAfterWrite s rd v) := by
  unfold stateAfterWrite
  exact rX_after_wX rd v s hrd

/-- `rX_bits_stateAfterWrite_of_ne` for `rs = regidx.Regidx 0#5`. -/
private theorem rX_bits_stateAfterWrite_regidx_0
    (rd : regidx) (writeVal readVal : BitVec 64) (s : SailState)
    (_h_ne : rd ≠ regidx.Regidx (0#5))
    (hread : rX_bits (regidx.Regidx (0#5)) s = .ok readVal s) :
    rX_bits (regidx.Regidx (0#5)) (stateAfterWrite s rd writeVal) =
      .ok readVal (stateAfterWrite s rd writeVal) := by
  rw [show rX_bits (regidx.Regidx (0#5)) =
      (fun s => .ok (0#64) s) from rfl] at hread ⊢
  cases hread
  rfl

/-- A write to another index preserves the entry used by a nonzero read.
Writing zero leaves the entire map unchanged. -/
private theorem get_integer_after_write (rd : regidx) (index : BitVec 5) (nonzero : index ≠ 0)
    (value : BitVec 64) (s : SailState) (different : rd ≠ .Regidx index) :
    (stateAfterWrite s rd value).regs.get? (integerRegister index nonzero) =
      s.regs.get? (integerRegister index nonzero) := by
  obtain ⟨written⟩ := rd
  by_cases zero : written = 0
  · subst written
    rfl
  obtain ⟨width, write, _⟩ := (integer_access written zero).2
  unfold stateAfterWrite
  dsimp only
  rw [write]
  exact System.extDHashMap_get?_insert_of_ne _ _
    (integerRegister_ne zero nonzero (fun h => different (congrArg regidx.Regidx h)))

/-- Writing another register preserves a successful integer register read. -/
theorem rX_bits_stateAfterWrite_of_ne
    (rd rs : regidx) (writeVal readVal : BitVec 64) (s : SailState)
    (h_ne : rd ≠ rs)
    (hread : rX_bits rs s = .ok readVal s) :
    rX_bits rs (stateAfterWrite s rd writeVal) =
      .ok readVal (stateAfterWrite s rd writeVal) := by
  obtain ⟨index⟩ := rs
  by_cases zero : index = 0
  · subst index
    exact rX_bits_stateAfterWrite_regidx_0 rd writeVal readVal s h_ne hread
  obtain ⟨width, _, read⟩ := (integer_access index zero).2
  rw [read] at hread ⊢
  unfold LeanRV64D.readReg Sail.ConcurrencyInterfaceV1.PreSail.readReg at hread ⊢
  simp only [bind, EStateM.bind, pure, EStateM.pure, get, EStateM.get,
    MonadStateOf.get, getThe, get_integer_after_write rd index zero writeVal s h_ne] at hread ⊢
  cases found : s.regs.get? (integerRegister index zero) with
  | none => simp [found, throw, throwThe, MonadExceptOf.throw, EStateM.throw] at hread
  | some value =>
    simp [found, EStateM.pure] at hread
    cases hread
    simp [EStateM.pure]

/-- `register_preserve_xreg name, idx, reg` declares `name`: writing an integer register other
than `idx` keeps the value that `rX_bits` reads from `idx`, whose Sail register is `reg`.
Each specialization applies the preservation theorem once. -/
syntax "register_preserve_xreg " ident ", " term ", " term : command
macro_rules
  | `(register_preserve_xreg $thmName:ident, $srcIdx:term, $srcReg:term) => `(
      private theorem $thmName
          (rd : regidx) (writeVal readVal : BitVec 64) (s : SailState)
          (h_ne : rd ≠ regidx.Regidx $srcIdx)
          (hread : rX_bits (regidx.Regidx $srcIdx) s = .ok readVal s) :
          rX_bits (regidx.Regidx $srcIdx) (stateAfterWrite s rd writeVal) =
            .ok readVal (stateAfterWrite s rd writeVal) := by
        exact rX_bits_stateAfterWrite_of_ne rd _ writeVal readVal s h_ne hread)

register_preserve_xreg rX_bits_stateAfterWrite_regidx_1, (1#5), Register.x1
register_preserve_xreg rX_bits_stateAfterWrite_regidx_2, (2#5), Register.x2
register_preserve_xreg rX_bits_stateAfterWrite_regidx_3, (3#5), Register.x3
register_preserve_xreg rX_bits_stateAfterWrite_regidx_4, (4#5), Register.x4
register_preserve_xreg rX_bits_stateAfterWrite_regidx_5, (5#5), Register.x5
register_preserve_xreg rX_bits_stateAfterWrite_regidx_6, (6#5), Register.x6
register_preserve_xreg rX_bits_stateAfterWrite_regidx_7, (7#5), Register.x7
register_preserve_xreg rX_bits_stateAfterWrite_regidx_8, (8#5), Register.x8
register_preserve_xreg rX_bits_stateAfterWrite_regidx_9, (9#5), Register.x9
register_preserve_xreg rX_bits_stateAfterWrite_regidx_10, (10#5), Register.x10
register_preserve_xreg rX_bits_stateAfterWrite_regidx_11, (11#5), Register.x11
register_preserve_xreg rX_bits_stateAfterWrite_regidx_12, (12#5), Register.x12
register_preserve_xreg rX_bits_stateAfterWrite_regidx_13, (13#5), Register.x13
register_preserve_xreg rX_bits_stateAfterWrite_regidx_14, (14#5), Register.x14
register_preserve_xreg rX_bits_stateAfterWrite_regidx_15, (15#5), Register.x15
register_preserve_xreg rX_bits_stateAfterWrite_regidx_16, (16#5), Register.x16
register_preserve_xreg rX_bits_stateAfterWrite_regidx_17, (17#5), Register.x17
register_preserve_xreg rX_bits_stateAfterWrite_regidx_18, (18#5), Register.x18
register_preserve_xreg rX_bits_stateAfterWrite_regidx_19, (19#5), Register.x19
register_preserve_xreg rX_bits_stateAfterWrite_regidx_20, (20#5), Register.x20
register_preserve_xreg rX_bits_stateAfterWrite_regidx_21, (21#5), Register.x21
register_preserve_xreg rX_bits_stateAfterWrite_regidx_22, (22#5), Register.x22
register_preserve_xreg rX_bits_stateAfterWrite_regidx_23, (23#5), Register.x23
register_preserve_xreg rX_bits_stateAfterWrite_regidx_24, (24#5), Register.x24
register_preserve_xreg rX_bits_stateAfterWrite_regidx_25, (25#5), Register.x25
register_preserve_xreg rX_bits_stateAfterWrite_regidx_26, (26#5), Register.x26
register_preserve_xreg rX_bits_stateAfterWrite_regidx_27, (27#5), Register.x27
register_preserve_xreg rX_bits_stateAfterWrite_regidx_28, (28#5), Register.x28
register_preserve_xreg rX_bits_stateAfterWrite_regidx_29, (29#5), Register.x29
register_preserve_xreg rX_bits_stateAfterWrite_regidx_30, (30#5), Register.x30
register_preserve_xreg rX_bits_stateAfterWrite_regidx_31, (31#5), Register.x31

/-- `stateAfterWrite` gives the entire state after a successful integer register write. -/
theorem wX_bits_eq_stateAfterWrite (rd : regidx) (v : BitVec 64) (s s' : SailState)
    (hw : wX_bits rd v s = .ok () s') :
    s' = stateAfterWrite s rd v := by
  unfold stateAfterWrite
  have ⟨s'', h_ok, h_regs⟩ := wX_regs_spec rd v s
  have ⟨_, heq⟩ := eStateM_deterministic hw h_ok; subst heq
  have hmod := wX_eq_modify_regs rd v s s' hw
  rw [hmod, h_regs]

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/Instructions/System/Common.lean`.

section

open LeanRV64D

set_option linter.unusedSimpArgs false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace System

/-- Sail state after writing `nextPC`, as `jump_to` does.
Cost: one hash-map insert. -/
def setNextPCState (s : SailState) (target : BitVec 64) : SailState :=
  { s with regs := s.regs.insert Register.nextPC target }

end System

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/BitVecMasks.lean`.

section

set_option autoImplicit false

section

namespace BitVec

/-- Clearing bits that are already zero leaves the vector unchanged. -/
theorem and_not_eq_self_of_and_eq_zero {w : Nat} (x mask : BitVec w) (h : x &&& mask = 0) :
    x &&& ~~~mask = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hbit := congrArg (fun v : BitVec w => v.getLsbD i) h
  simp only [getLsbD_and] at hbit
  simp only [getLsbD_and, getLsbD_not, hi, decide_true, Bool.true_and]
  cases hx : x.getLsbD i <;> simp_all

end BitVec

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/BundleLemmas.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false
set_option match.ignoreUnusedAlts true

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions
open virtaddr MemoryAccessType mem_payload

set_option autoImplicit true

noncomputable section

/-- A successful map lookup determines the result of Sail's register read. -/
theorem readReg_eq_of_get? (r : Register) (s : SailState) (rval : RegisterType r)
    (h : s.regs.get? r = some rval) :
    (LeanRV64D.readReg r : SailM (RegisterType r)) s = .ok rval s := by
  unfold LeanRV64D.readReg Sail.ConcurrencyInterfaceV1.PreSail.readReg
  simp only [bind, EStateM.bind, pure, EStateM.pure,
             MonadStateOf.get, EStateM.get, getThe, get, h]

/-- In machine mode with MPRV clear, data loads use the virtual address unchanged. -/
theorem translateAddr_load_data_of_machine_mprv_zero
    (addr : BitVec 64) (s : SailState)
    (hpriv : Assumptions.CurPrivilegeMachine s)
    (hmprv : Assumptions.MstatusMprvZero s) :
    translateAddr (Virtaddr addr) (Load Data) s =
      .ok (Ok (physaddr.Physaddr addr, init_ext_ptw)) s := by
  obtain ⟨mval, hmstatus, hmprv_zero⟩ := hmprv.value
  have h_ms_read := readReg_eq_of_get? Register.mstatus s mval hmstatus
  have h_priv := readReg_eq_of_get? Register.cur_privilege s Privilege.Machine
    hpriv.value
  unfold translateAddr SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp (config := { decide := true }) [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
        ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont,
        ExceptT.pure, ExceptT.lift,
        MonadLift.monadLift, liftM, monadLift, Functor.map,
        effectivePrivilege, translationMode, is_shadow_stack_access,
        h_ms_read, h_priv, hmprv_zero,
        bits_of_virtaddr, BEq.beq]
  rfl

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/Projection.lean`.

section

open LeanRV64D

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace Projection

/-- A jump to an aligned target retires successfully and sets the next program counter. -/
theorem jump_to_of_aligned (target : BitVec 64) (s : SailState)
    (haligned : Assumptions.MepcReadAligned target s) :
    jump_to target s = .ok RETIRE_SUCCESS (System.setNextPCState s target) := by
  have ha := haligned.value_eq
  unfold align_pc at ha
  cases hzca : currentlyEnabled extension.Ext_Zca s with
  | error e s' =>
      simp [hzca, bind, EStateM.bind] at ha
  | ok zca s' =>
      have hs : s' = s := by
        cases zca <;> simp [hzca, bind, EStateM.bind, pure, EStateM.pure] at ha <;> exact ha.2
      subst s'
      have hbit0 : (BitVec.access target 0 == 0#1) = true := by
        cases zca <;>
          simp only [hzca, bind, EStateM.bind, pure, EStateM.pure,
            Bool.false_eq_true, ite_false, ite_true,
            EStateM.Result.ok.injEq, and_true] at ha
        all_goals
          rw [← ha]
          simp [Sail.BitVec.access, Sail.BitVec.update, Sail.BitVec.updateSubrange,
            Sail.BitVec.updateSubrange', zeros]
      have hAlignOk :
          (bit_to_bool (BitVec.access target 1) && LeanRV64D.Functions.not zca) = false := by
        cases zca with
        | true => simp [LeanRV64D.Functions.not]
        | false =>
            simp only [hzca, bind, EStateM.bind, pure, EStateM.pure,
              Bool.false_eq_true, ite_false, EStateM.Result.ok.injEq, and_true] at ha
            rw [← ha]
            simp [bit_to_bool, bool_bit_backwards, LeanRV64D.Functions.not,
              Sail.BitVec.access, Sail.BitVec.updateSubrange,
              Sail.BitVec.updateSubrange', zeros]
      unfold jump_to ext_control_check_pc SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
      unfold set_next_pc System.setNextPCState redirect_callback
      unfold LeanRV64D.sail_assert Sail.ConcurrencyInterfaceV1.PreSail.sail_assert LeanRV64D.writeReg Sail.ConcurrencyInterfaceV1.PreSail.writeReg
      cases hbit1 : bit_to_bool (BitVec.access target 1) <;>
        simp only [hbit1, Bool.true_and] at hAlignOk <;>
        simp only [andM, toBool, hbit0, hzca, hAlignOk, Bool.false_eq_true,
          ↓reduceIte, bind, EStateM.bind, pure, EStateM.pure,
          ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont,
          ExceptT.pure, ExceptT.lift, MonadLift.monadLift, monadLift, liftM,
          EStateM.map, Functor.map, modify, modifyGet, MonadStateOf.modifyGet,
          EStateM.modifyGet]

end Projection

end

end
