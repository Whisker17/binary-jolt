/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltBytecode/Step/Frame.lean
  JoltBytecode/Step/TryStep.lean
  JoltBytecode/Step/Lift.lean
  JoltBytecode/Step/Invariant.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; the docstrings of executable definitions state a cost bound; two
empty headings are removed; the macros `overlay_local`, `sail_frame`, `jolt_frame` and
`sail_frame_ok`, which had no uses and named jolt-qed declarations that were not ported, are
removed; the docstring of `mie_zero` no longer says that Jolt never writes `mie`; the section
comments and headings are removed and the module comment names the declarations kept; the docstrings
of the definitions state what they compute. The lemmas document the step invariant.
The docstring of `SailFrame` says it constrains only the register map.
-/
import BinaryJoltQed.Hart.Registers

/-!
# Register invariants and the steps of Sail instruction execution

`Step.JoltWritable`, `Step.StepInvariant`, `Step.setReg`, `Step.invariantReg`,
`Step.executeFull`, `Step.stepFinish`, `Step.preludeState`, `Step.executeAndFinish`,
`Step.Overlaid`, `Step.SailFrame`, and the lemmas `Step.dispatchInterrupt_run`,
`Step.is_landing_pad_expected_run`, `Step.currentlyEnabled_Zca_run`, `Step.try_step_base`,
`Step.systemProject_get?_of_not_overlaid`, `Step.readReg_eq_of_get?_none`,
`Step.StepInvariant.of_agree` and `Step.systemProject_overlaid_present`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltBytecode/Step/Frame.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace Step

variable {ε σ α β : Type}

/-- The Sail registers that jolt-qed's Lean model of a Jolt row may write: the general-purpose
registers x1..x31 and `nextPC`.
For example, `x10` is writable, whereas `PC` and `misa` are not. -/
def JoltWritable (r : Register) : Prop :=
  match r with
  | .x1 | .x2 | .x3 | .x4 | .x5 | .x6 | .x7 | .x8
  | .x9 | .x10 | .x11 | .x12 | .x13 | .x14 | .x15 | .x16
  | .x17 | .x18 | .x19 | .x20 | .x21 | .x22 | .x23 | .x24
  | .x25 | .x26 | .x27 | .x28 | .x29 | .x30 | .x31 | .nextPC => True
  | _ => False

end Step

end

end

-- From jolt-qed, `JoltBytecode/Step/TryStep.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace Step

/-- Every register present, `hart_state` active, `cur_privilege` Machine, `mie` and `mideleg`
zero, `misa` with its C bit set and `elp` at `NO_LP_EXPECTED`. Its fields mention only
`s.regs`. -/
structure StepInvariant (s : SailState) : Prop where
  /-- Every register is present. -/
  present : ∀ r, Assumptions.SailRegReadable r s
  active : s.regs.get? Register.hart_state =
    some (HartState.HART_ACTIVE () : RegisterType Register.hart_state)
  machine : s.regs.get? Register.cur_privilege =
    some (Privilege.Machine : RegisterType Register.cur_privilege)
  /-- `mie` is zero. -/
  mie_zero : s.regs.get? Register.mie = some (0 : RegisterType Register.mie)
  /-- `mideleg` is zero. Without S-mode, Sail's `getPendingSet` asserts this
  (`LeanRV64D/SysControl.lean`). -/
  mideleg_zero : s.regs.get? Register.mideleg = some (0 : RegisterType Register.mideleg)
  /-- `misa` is present with its C bit set. `currentlyEnabled_Zca_run` uses this. -/
  misa_c : ∃ m : RegisterType Register.misa,
    s.regs.get? Register.misa = some m ∧ _get_Misa_C m = 1#1
  /-- `elp` holds the encoding of `NO_LP_EXPECTED`. -/
  elp_none : s.regs.get? Register.elp =
    some (landing_pad_bits_backwards landing_pad_expectation.NO_LP_EXPECTED :
      RegisterType Register.elp)

/-- A register present in the map can be read without changing the state. -/
theorem readReg_present (r : Register) (s : SailState)
    (h : Assumptions.SailRegReadable r s) :
    ∃ v, (LeanRV64D.readReg r : SailM (RegisterType r)) s = .ok v s := by
  obtain ⟨v, hv⟩ := h.exists_value
  exact ⟨v, readReg_eq_of_get? r s v hv⟩

/-- Under the step invariant, Sail dispatches no machine-mode interrupt. -/
theorem dispatchInterrupt_run (s : SailState) (hinv : StepInvariant s) :
    dispatchInterrupt Privilege.Machine s = .ok none s := by
  obtain ⟨mip, hmip⟩ := readReg_present Register.mip s (hinv.present _)
  obtain ⟨ms, hms⟩ := readReg_present Register.mstatus s (hinv.present _)
  have hmie := readReg_eq_of_get? Register.mie s _ hinv.mie_zero
  have hdeleg := readReg_eq_of_get? Register.mideleg s _ hinv.mideleg_zero
  have hMM : (Privilege.Machine == Privilege.Machine) = true := rfl
  have hMS : (Privilege.Machine == Privilege.Supervisor) = false := rfl
  unfold dispatchInterrupt getPendingSet
  simp [hMM, hMS, HartConfig.currentlyEnabled_S_run, orM, andM, toBool, bind, EStateM.bind, pure,
    EStateM.pure, hmip, hms, hmie, hdeleg, LeanRV64D.sail_assert,
    Sail.ConcurrencyInterfaceV1.PreSail.sail_assert, zeros, BitVec.zero]

/-- The step invariant rules out a pending landing pad. -/
theorem is_landing_pad_expected_run (s : SailState) (hinv : StepInvariant s) :
    is_landing_pad_expected () s = .ok false s := by
  have help := readReg_eq_of_get? Register.elp s _ hinv.elp_none
  unfold is_landing_pad_expected
  simp only [bind, EStateM.bind, help, pure, EStateM.pure]
  rfl

/-- Write one register directly. Cost: one hash-map insert. -/
def setReg (s : SailState) (r : Register) (v : RegisterType r) : SailState :=
  { s with regs := s.regs.insert r v }

/-- A Sail register write produces the state computed by `setReg`. -/
theorem writeReg_run (s : SailState) (r : Register) (v : RegisterType r) :
    (LeanRV64D.writeReg r v : SailM Unit) s = .ok () (setReg s r v) := rfl

/-- Updating one register preserves lookups of every other register. -/
theorem setReg_get?_ne (s : SailState) {r r' : Register} (v : RegisterType r) (h : r ≠ r') :
    (setReg s r v).regs.get? r' = s.regs.get? r' :=
  System.extDHashMap_get?_insert_of_ne s.regs v h

/-- Updating one register preserves readability of the entire register map. -/
theorem setReg_present (s : SailState) (r : Register) (v : RegisterType r)
    (h : ∀ r', Assumptions.SailRegReadable r' s) :
    ∀ r', Assumptions.SailRegReadable r' (setReg s r v) := by
  intro r'
  by_cases hr : r = r'
  · subst hr
    exact ⟨⟨v, by simp [setReg, Std.ExtDHashMap.get?_insert_self]⟩⟩
  · rw [show Assumptions.SailRegReadable r' (setReg s r v) ↔ Assumptions.SailRegReadable r' s from
      ⟨fun ⟨h'⟩ => ⟨by rwa [setReg_get?_ne s v hr] at h'⟩,
       fun ⟨h'⟩ => ⟨by rwa [setReg_get?_ne s v hr]⟩⟩]
    exact h r'

/-- The six registers that the fields of `StepInvariant` other than `present` read. -/
def invariantReg (r : Register) : Prop :=
  r = Register.hart_state ∨ r = Register.cur_privilege ∨ r = Register.mie ∨
    r = Register.mideleg ∨ r = Register.misa ∨ r = Register.elp

/-- Writing a register outside `invariantReg` preserves the step invariant. -/
theorem StepInvariant.setReg {s : SailState} (hinv : StepInvariant s)
    (r : Register) (v : RegisterType r) (hr : ¬ invariantReg r) :
    StepInvariant (Step.setReg s r v) := by
  simp only [invariantReg, not_or] at hr
  obtain ⟨h1, h2, h3, h4, h6, h5⟩ := hr
  exact
    { present := setReg_present s r v hinv.present
      active := by rw [setReg_get?_ne s v h1]; exact hinv.active
      machine := by rw [setReg_get?_ne s v h2]; exact hinv.machine
      mie_zero := by rw [setReg_get?_ne s v h3]; exact hinv.mie_zero
      mideleg_zero := by rw [setReg_get?_ne s v h4]; exact hinv.mideleg_zero
      misa_c := by rw [setReg_get?_ne s v h6]; exact hinv.misa_c
      elp_none := by rw [setReg_get?_ne s v h5]; exact hinv.elp_none }

/-- The hart supports the compressed-instruction extension. -/
theorem hartSupports_C : hartSupports extension.Ext_C = true := by
  simp [hartSupports, LeanRV64D.Functions.not]

/-- Under the step invariant, Sail enables Zca. -/
theorem currentlyEnabled_Zca_run (s : SailState) (hinv : StepInvariant s) :
    currentlyEnabled extension.Ext_Zca s = .ok true s := by
  obtain ⟨m, hm, hc⟩ := hinv.misa_c
  have hread := readReg_eq_of_get? Register.misa s m hm
  have hZca : hartSupports extension.Ext_Zca = true := by simp [hartSupports]
  unfold currentlyEnabled
  unfold currentlyEnabled
  simp [hZca, hartSupports_C, andM, toBool, bind, EStateM.bind, pure, EStateM.pure, hread, hc]

section GeneratedNames

open xRET_type
open wxfunct6
open wvxfunct6
open wvvfunct6
open wvfunct6
open write_kind
open wmvxfunct6
open wmvvfunct6
open vxsgfunct6
open vxmsfunct6
open vxmfunct6
open vxmcfunct6
open vxfunct6
open vxcmpfunct6
open vvmsfunct6
open vvmfunct6
open vvmcfunct6
open vvfunct6
open vvcmpfunct6
open vregno
open vregidx
open vmlsop
open vlewidth
open visgfunct6
open virtaddr
open vimsfunct6
open vimfunct6
open vimcfunct6
open vifunct6
open vicmpfunct6
open vfwunary0
open vfunary1
open vfunary0
open vfnunary0
open vextfunct6
open vector_support
open uop
open stateen_bit
open sopw
open sop
open rounding_mode
open ropw
open rop
open rmvvfunct6
open rivvfunct6
open rfwvvfunct6
open rfvvfunct6
open regno
open regidx
open read_kind
open pte_check_failure
open pmpAddrMatch
open physaddr
open option
open nxsfunct6
open nxfunct6
open nvsfunct6
open nvfunct6
open nisfunct6
open nifunct6
open mvxmafunct6
open mvxfunct6
open mvvmafunct6
open mvvfunct6
open mmfunct6
open misaligned_fault
open mem_payload
open maskfunct3
open landing_pad_expectation
open iop
open instruction
open indexed_mop
open fwvvmafunct6
open fwvvfunct6
open fwvfunct6
open fwvfmafunct6
open fwvffunct6
open fwffunct6
open fvvmfunct6
open fvvmafunct6
open fvvfunct6
open fvfmfunct6
open fvfmafunct6
open fvffunct6
open fregno
open fregidx
open float_class
open f_un_x_op_H
open f_un_x_op_D
open f_un_rm_xf_op_S
open f_un_rm_xf_op_H
open f_un_rm_xf_op_D
open f_un_rm_fx_op_S
open f_un_rm_fx_op_H
open f_un_rm_fx_op_D
open f_un_rm_ff_op_S
open f_un_rm_ff_op_H
open f_un_rm_ff_op_D
open f_un_op_x_S
open f_un_op_f_S
open f_un_f_op_H
open f_un_f_op_D
open f_madd_op_S
open f_madd_op_H
open f_madd_op_D
open f_bin_x_op_H
open f_bin_x_op_D
open f_bin_rm_op_S
open f_bin_rm_op_H
open f_bin_rm_op_D
open f_bin_op_x_S
open f_bin_op_f_S
open f_bin_f_op_H
open f_bin_f_op_D
open extop_zbb
open extension
open exception
open ctl_result
open csrop
open cregidx
open cfregidx
open cbop_zicbop
open cbop_zicbom
open cacheop
open bropw_zbb
open brop_zbs
open brop_zbkb
open brop_zbb
open breakpoint_cause
open bop
open biop_zbs
open barrier_kind
open amoop
open agtype
open XtvecModeReservedBehavior
open XenvcfgCbieReservedBehavior
open WaitReason
open VectorHalf
open TrapVectorMode
open TrapCause
open Step
open Software_Check_Code
open Signedness
open SWCheckCodes
open SATPMode
open Reservability
open Register
open RV32ZdinxOddRegisterReservedBehavior
open Privilege
open PmpWriteOnlyReservedBehavior
open PmpAddrMatchType
open PTW_Error
open PTE_Check
open MemoryAccessType
open InterruptType
open ISA_Format
open HartState
open FetchResult
open FeatureEnabledResult
open FcsrRmReservedBehavior
open Ext_DataAddr_Check
open ExtStatus
open ExtContextPolicy
open ExecutionResult
open ExceptionType
open CSRAccessType
open AtomicSupport
open Architecture
open AmocasOddRegisterReservedBehavior

/-- `execute ast`, then `execute other_inst` when that returns `ExecuteAs other_inst`.
Cost: at most two calls of Sail's `execute`. -/
def executeFull (ast : instruction) : SailM ExecutionResult := do
  match (← execute ast) with
  | .ExecuteAs other_inst => execute other_inst
  | result => pure result

/-- The handling of `step_val`, then, when `hart_state` is `HART_ACTIVE`, `tick_pc` and an
increment of `minstret` when `step_val` is `.Step_Execute (.Retire_Success (), _)`, or
`.Step_Execute (.Enter_Wait wr, _)` with `wait_is_nop wr`, and `minstret_increment` is set.
Cost: at most one of Sail's trap or interrupt handlers, plus O(1) register reads and writes. -/
def stepFinish (step_val : Step) : SailM Bool := do
  match step_val with
  | .Step_Pending_Interrupt (intr, priv) =>
    (do
      let _ : Unit :=
        if ((get_config_print_instr ()) : Bool)
        then (print_bits "Handling interrupt: " (interruptType_bits_forwards intr))
        else ()
      (handle_interrupt intr priv))
  | .Step_Ext_Fetch_Failure e => (pure (ext_handle_fetch_check_error e))
  | .Step_Fetch_Failure (vaddr, e) => (handle_exception (bits_of_virtaddr vaddr) e)
  | .Step_Waiting _ =>
    LeanRV64D.sail_assert (hart_is_waiting (← readReg hart_state)) "cannot be Waiting in a non-Wait state"
  | .Step_Execute (.Retire_Success (), _) =>
    LeanRV64D.sail_assert (hart_is_active (← readReg hart_state)) "postlude/step.sail:211.74-211.75"
  | .Step_Execute (.ExecuteAs _, _) => LeanRV64D.sail_assert false "postlude/step.sail:213.49-213.50"
  | .Step_Execute (.Trap (priv, ctl, pc), _) => (set_next_pc (← (exception_handler priv ctl pc)))
  | .Step_Execute (.Memory_Exception (vaddr, e), _) => (handle_exception (bits_of_virtaddr vaddr) e)
  | .Step_Execute (.Illegal_Instruction (), instbits) =>
    (handle_exception (zero_extend (m := 64) instbits) (E_Illegal_Instr ()))
  | .Step_Execute (.Virtual_Instruction (), instbits) =>
    (handle_exception (zero_extend (m := 64) instbits) (E_Virtual_Instr ()))
  | .Step_Execute (.Enter_Wait wr, instbits) =>
    (do
      if ((wait_is_nop wr) : Bool)
      then LeanRV64D.sail_assert (hart_is_active (← readReg hart_state)) "postlude/step.sail:223.41-223.42"
      else
        (do
          if ((get_config_print_instr ()) : Bool)
          then
            (pure (print_endline
                (HAppend.hAppend "entering "
                  (HAppend.hAppend (wait_name_forwards wr)
                    (HAppend.hAppend " state at PC " (BitVec.toFormatted (← readReg PC)))))))
          else (pure ())
          writeReg hart_state (HART_WAITING (wr, instbits))))
  | .Step_Execute (.Ext_CSR_Check_Failure (), _) => (pure (ext_check_CSR_fail ()))
  | .Step_Execute (.Ext_ControlAddr_Check_Failure e, _) => (pure (ext_handle_control_check_error e))
  | .Step_Execute (.Ext_DataAddr_Check_Failure e, _) => (pure (ext_handle_data_check_error e))
  | .Step_Execute (.Ext_XRET_Priv_Failure (), _) => (pure (ext_fail_xret_priv ()))
  match (← readReg hart_state) with
  | .HART_WAITING _ => (pure true)
  | .HART_ACTIVE () =>
    (do
      (tick_pc ())
      let retired : Bool :=
        match step_val with
        | .Step_Execute (.Retire_Success (), _) => true
        | .Step_Execute (.Enter_Wait wr, _) =>
          (if ((wait_is_nop wr) : Bool)
          then true
          else false)
        | _ => false
      if ((←((pure retired) <&&> (do
           readReg minstret_increment))) : Bool)
      then writeReg minstret (BitVec.addInt (← readReg minstret) 1)
      else (pure ())
      if ((get_config_rvfi ()) : Bool)
      then
        writeReg rvfi_pc_data (Sail.BitVec.updateSubrange (← readReg rvfi_pc_data) 127 64
          (zero_extend (m := 64) (← (get_arch_pc ()))))
      else (pure ())
      let _ : Unit := (ext_post_step_hook ())
      (pure false))

end GeneratedNames

/-- `s` with `minstret_increment` set to `inc` and `nextPC` to `BitVec.addInt pc len`.
Cost: two hash-map inserts and one `BitVec.addInt`, which converts the integer `len` to 64 bits
in time linear in its bit length. -/
def preludeState (s : SailState) (inc : Bool) (pc : BitVec 64) (len : Int) : SailState :=
  setReg (setReg s Register.minstret_increment inc) Register.nextPC (BitVec.addInt pc len)

/-- `executeFull ast`, then `stepFinish` of its result with `bits`.
Cost: `executeFull` and then `stepFinish`. -/
def executeAndFinish (ast : instruction) (bits : BitVec 32) : SailM Bool := do
  let r ← executeFull ast
  stepFinish (.Step_Execute (r, bits))

/-- After fetching and decoding a base instruction, `try_step` executes it with the next PC
set four bytes ahead and then finishes the step. -/
theorem try_step_base (n : Nat) (s : SailState) (hinv : StepInvariant s)
    (inc : Bool) (hinc : should_inc_minstret Privilege.Machine s = .ok inc s)
    (pc : BitVec 64) (hpc : s.regs.get? Register.PC = some pc)
    (w : BitVec 32) (ast : instruction)
    (hfetch : fetch () (setReg s Register.minstret_increment inc) =
      .ok (.F_Base w) (setReg s Register.minstret_increment inc))
    (hdec : ext_decode w (setReg s Register.minstret_increment inc) =
      .ok ast (setReg s Register.minstret_increment inc)) :
    try_step n false s =
      executeAndFinish ast (zero_extend (m := 32) w) (preludeState s inc pc 4) := by
  have hinv1 := hinv.setReg Register.minstret_increment inc (by simp [invariantReg])
  have hpriv := readReg_eq_of_get? Register.cur_privilege s _ hinv.machine
  have hhart := readReg_eq_of_get? Register.hart_state _ _ hinv1.active
  have hpriv1 := readReg_eq_of_get? Register.cur_privilege _ _ hinv1.machine
  have hpc1 := readReg_eq_of_get? Register.PC (setReg s Register.minstret_increment inc) pc
    (by rw [setReg_get?_ne _ _ (by decide)]; exact hpc)
  unfold try_step run_hart_active
  unfold SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp only [bind, EStateM.bind, hpriv, hinc, writeReg_run, hhart,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
    liftM, monadLift, MonadLift.monadLift, EStateM.map, Functor.map, pure,
    hpriv1, dispatchInterrupt_run _ hinv1, hfetch, ext_fetch_hook, hdec,
    is_landing_pad_expected_run _ hinv1, get_config_print_instr, hpc1, is_lpad_instruction,
    Bool.false_eq_true, ↓reduceIte, Bool.false_and]
  unfold executeAndFinish executeFull preludeState
  simp only [bind, EStateM.bind]
  cases he : execute ast (setReg (setReg s Register.minstret_increment inc) Register.nextPC
      (BitVec.addInt pc 4)) with
  | error e s1 => rfl
  | ok a s1 =>
    cases a with
    | ExecuteAs other =>
      simp only [EStateM.map]
      cases execute other s1 <;> rfl
    | _ => rfl

end Step

end

end

-- From jolt-qed, `JoltBytecode/Step/Lift.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace Step

/-- The six CSRs and three reservation registers supplied by Jolt's virtual
registers in `System.systemProject`.
For example, Sail reservation_width is derived from v32 and v33. -/
def Overlaid (r : Register) : Prop :=
  r = Register.mtvec ∨ r = Register.mscratch ∨ r = Register.mepc ∨
    r = Register.mcause ∨ r = Register.mtval ∨ r = Register.mstatus ∨
    r = Register.reservation_valid ∨ r = Register.reservation_addr ∨
    r = Register.reservation_width

/-- System projection preserves lookups of registers outside the overlay. -/
theorem systemProject_get?_of_not_overlaid (js : SailJoltState) {r : Register}
    (hr : ¬ Overlaid r) :
    (System.systemProject js).regs.get? r = js.sail.regs.get? r := by
  simp only [Overlaid, not_or] at hr
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := hr
  unfold System.systemProject
  simp only [System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h1),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h2),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h3),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h4),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h5),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h6),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h7),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h8),
    System.extDHashMap_get?_insert_of_ne _ _ (Ne.symm h9)]

/-- Reading an absent register raises Sail's `Unreachable` error. -/
theorem readReg_eq_of_get?_none (r : Register) (s : SailState)
    (h : s.regs.get? r = none) :
    (LeanRV64D.readReg r : SailM (RegisterType r)) s = .error .Unreachable s := by
  unfold LeanRV64D.readReg Sail.ConcurrencyInterfaceV1.PreSail.readReg
  simp only [bind, EStateM.bind, MonadStateOf.get, EStateM.get, getThe, get, h]
  rfl

end Step

end

end

-- From jolt-qed, `JoltBytecode/Step/Invariant.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace Step

variable {α β : Type}

/-- `SailFrame` constrains only the register map. -/
structure SailFrame (W : Register → Prop) (m : SailM α) : Prop where
  run : ∀ s a s', m s = .ok a s' →
    (∀ r, ¬ W r → s'.regs.get? r = s.regs.get? r) ∧
    (∀ r, Assumptions.SailRegReadable r s → Assumptions.SailRegReadable r s')

/-- A pure result preserves all registers, regardless of the allowed write set. -/
theorem SailFrame.pure {W : Register → Prop} (a : α) : SailFrame W (pure a : SailM α) :=
  ⟨fun s a' s' h => by
    cases h
    exact ⟨fun _ _ => rfl, fun _ h => h⟩⟩

/-- A register write respects any frame whose write set contains that register. -/
theorem SailFrame.writeReg {W : Register → Prop} {r : Register} (v : RegisterType r)
    (hr : W r) : SailFrame W (LeanRV64D.writeReg r v : SailM Unit) := by
  constructor
  intro s a s' h
  rw [writeReg_run] at h
  cases h
  refine ⟨fun r' hr' => setReg_get?_ne s v (fun he => hr' (he ▸ hr)), fun r' hp => ?_⟩
  by_cases he : r = r'
  · subst he
    exact ⟨v, by simp [setReg]⟩
  · obtain ⟨v', hv'⟩ := hp.exists_value
    exact ⟨v', by rw [setReg_get?_ne s v he]; exact hv'⟩

/-- The step invariant checks `hart_state` for an active hart. -/
theorem invariantReg_hart_state : invariantReg Register.hart_state := Or.inl rfl
/-- The step invariant checks `cur_privilege` for machine-mode privilege. -/
theorem invariantReg_cur_privilege : invariantReg Register.cur_privilege := Or.inr (Or.inl rfl)
/-- The step invariant checks `mie` for zero enabled interrupts. -/
theorem invariantReg_mie : invariantReg Register.mie := Or.inr (Or.inr (Or.inl rfl))
/-- The step invariant checks `mideleg` for zero delegated interrupts. -/
theorem invariantReg_mideleg : invariantReg Register.mideleg :=
  Or.inr (Or.inr (Or.inr (Or.inl rfl)))
/-- The step invariant checks `misa` for the C bit. -/
theorem invariantReg_misa : invariantReg Register.misa :=
  Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
/-- The step invariant requires `elp` to encode `NO_LP_EXPECTED`. -/
theorem invariantReg_elp : invariantReg Register.elp :=
  Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))

/-- Readability and agreement on the invariant registers transfer the step invariant. -/
theorem StepInvariant.of_agree {s s' : SailState} (hinv : StepInvariant s)
    (hkeep : ∀ r, invariantReg r → s'.regs.get? r = s.regs.get? r)
    (hpres : ∀ r, Assumptions.SailRegReadable r s') : StepInvariant s' where
  present := hpres
  active := by rw [hkeep _ invariantReg_hart_state]; exact hinv.active
  machine := by rw [hkeep _ invariantReg_cur_privilege]; exact hinv.machine
  mie_zero := by rw [hkeep _ invariantReg_mie]; exact hinv.mie_zero
  mideleg_zero := by rw [hkeep _ invariantReg_mideleg]; exact hinv.mideleg_zero
  misa_c := by rw [hkeep _ invariantReg_misa]; exact hinv.misa_c
  elp_none := by rw [hkeep _ invariantReg_elp]; exact hinv.elp_none

/-- Every register in the system overlay is readable after projection. -/
theorem systemProject_overlaid_present (js : SailJoltState) {r : Register} (hr : Overlaid r) :
    Assumptions.SailRegReadable r (System.systemProject js) := by
  constructor
  rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [System.systemProject, Std.ExtDHashMap.get?_insert]

/-- The system overlay excludes the registers constrained by the step invariant. -/
theorem not_overlaid_of_invariantReg {r : Register} (hr : invariantReg r) : ¬ Overlaid r := by
  rcases hr with rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Overlaid]

end Step

end
