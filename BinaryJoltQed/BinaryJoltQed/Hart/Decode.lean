/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltBytecode/Decode/Jolt.lean
  JoltBytecode/Decode/Configuration.lean
  JoltBytecode/Decode/Execute.lean
  JoltBytecode/Decode/ProofSupport.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; `Decode.register_callback_pure` is public; the module heading and
the docstrings of `Decode.joltDecode` and `Decode.resetMisa` state how they differ from Rust and
from Sail's initialization; Rust citations name items at the pinned upstream revision (see
`Hart/README.md`); the docstrings of executable definitions state a cost bound, and those that had
no docstring now have one; the section comment from `Decode/Execute.lean`, which described
declarations that were not ported, is removed; comments about Rust that were not checked at that
revision now describe the Lean definitions or are removed, including the text on
compressed-instruction normalization; the tactics and metaprograms state a build-time cost; the
tactics `decoder_bits_expanded` and `compressed_prepare` and the metaprogram `addSelectorFacts`,
which had no uses, are removed; the module comment names the declarations; the extension lemmas
document the hart configuration; the docstring of `Decode.joltDecode`
names each expander function that returns `ExpansionError::UnsupportedCsr`. -/
import BinaryJoltQed.Hart.Instruction
import BinaryJoltQed.Hart.Step

/-!
# The local instruction decoder and the private success word

`Decode.joltDecode`, its field extractors, `Decode.joltSuccessWord`, `Decode.signBitMask`,
`Decode.resetMisa`, the lemmas `Decode.enabledMA_reset`, `Decode.enabledSub_reset`,
`Decode.enabledAMO_reset`, `Decode.landingPad_disabled`, `Decode.csr_enabled` and
`Decode.register_callback_pure`, `Step.Matches`, and the tactics `decode32_start` and
`decode32_case`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltBytecode/Decode/Jolt.lean`.

section

/-!
Lean's model of Jolt's image decoder at the pinned upstream revision for standard 32-bit words.
The opcode and operand helpers follow
`crates/jolt-program/src/image/decode.rs::decode_instruction`, `decode.rs::operands` and the
field extractors `decode.rs::rd`, `decode.rs::rs1`, `decode.rs::rs2`, `decode.rs::funct3` and
`decode.rs::funct7`. Of the compressed-instruction expansion
(`crates/jolt-riscv/src/uncompress.rs::uncompress_rv64_instruction`), the port keeps only
`signBitMask`.
-/

open LeanRV64D

namespace Decode

/-- Destination register, from `decode.rs::rd`; e.g. ADDI x1 uses 1.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def rd (w : BitVec 32) : regidx := .Regidx (w.extractLsb 11 7)

/-- First source register, from `decode.rs::rs1`; e.g. ADDI x1,x2 uses 2.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def rs1 (w : BitVec 32) : regidx := .Regidx (w.extractLsb 19 15)

/-- Second source register, from `decode.rs::rs2`; e.g. ADD x1,x2,x3 uses 3.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def rs2 (w : BitVec 32) : regidx := .Regidx (w.extractLsb 24 20)

/-- Raw I immediate, as in `decode.rs::format_i_operands` and `decode.rs::format_load_operands`
before sign extension; -1 is 0xfff.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def immI (w : BitVec 32) : BitVec 12 := w.extractLsb 31 20

/-- Raw S immediate, as in `decode.rs::format_s_operands` before sign extension; its two pieces
encode e.g. SD's offset.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def immS (w : BitVec 32) : BitVec 12 := w.extractLsb 31 25 ++ w.extractLsb 11 7

/-- Raw B immediate, as in `decode.rs::format_b_operands` before sign extension, including the
implicit low zero; e.g. offset 2.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def immB (w : BitVec 32) : BitVec 13 :=
  w.extractLsb 31 31 ++ w.extractLsb 7 7 ++ w.extractLsb 30 25 ++ w.extractLsb 11 8 ++ 0#1

/-- Raw U immediate, bits 31:12 of the word, which `decode.rs::format_u_operands` keeps in place;
e.g. LUI's 0x12345.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def immU (w : BitVec 32) : BitVec 20 := w.extractLsb 31 12

/-- Raw J immediate, as in `decode.rs::format_j_operands` before sign extension, including the
implicit low zero; e.g. offset 2.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def immJ (w : BitVec 32) : BitVec 21 :=
  w.extractLsb 31 31 ++ w.extractLsb 19 12 ++ w.extractLsb 20 20 ++ w.extractLsb 30 21 ++ 0#1

/-- The `decode.rs::funct3` selector; ADDI has selector zero.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def funct3 (w : BitVec 32) : Nat := (w.extractLsb 14 12).toNat

/-- The `decode.rs::funct7` selector; SUB has selector 0x20.
Cost: O(1) bit-vector operations on a 32-bit word. -/
def funct7 (w : BitVec 32) : Nat := (w.extractLsb 31 25).toNat

/-- The CSR of a Zicsr word if it is one of the six of `JoltISA.SystemCSR`; 0x300 denotes
mstatus. The expander's map `crates/jolt-program/src/expand/allocator.rs::virtual_register_for_csr`
covers the same six addresses.
Cost: O(1), at most six comparisons of a 12-bit field. -/
def csr (w : BitVec 32) : Option JoltISA.SystemCSR :=
  match (immI w).toNat with
  | 0x300 => some .mstatus
  | 0x305 => some .mtvec
  | 0x340 => some .mscratch
  | 0x341 => some .mepc
  | 0x342 => some .mcause
  | 0x343 => some .mtval
  | _ => none

/-- Lean's model of Jolt's `decode.rs::decode_instruction` followed by its operand formats, for
standard 32-bit encodings. For example, 0x00100093 decodes to ADDI x1,x0,1.
`advice` supplies the division/remainder operand absent from the encoding.

It is not Rust's decoder. Rust's `decode.rs::decode_system` accepts a CSR instruction for every
CSR address, and the expansion rejects the addresses outside `csr`: in
`crates/jolt-program/src/expand/control_flow/`, `csrrw.rs::expand_csrrw`, `csrrs.rs::expand_csrrs`,
`csrrc.rs::expand_csrrc`, `csr_immediate.rs::expand_csrrwi` and
`csr_immediate.rs::expand_bit_update` return `ExpansionError::UnsupportedCsr`. `joltDecode` rejects
them while decoding. For example, under `RV64IMAC_JOLT` Rust's decoder accepts 0x30101073
(CSRRW x0, misa, x0) and `joltDecode` returns `none`. Rust's `decode.rs::decode_instruction`
also takes the instruction address, a compressed flag and a profile: for a profile without RV64C it
rejects compressed rows and addresses that are not 4-byte aligned, and it rejects every kind for
which the profile's `supports_source`
(`crates/jolt-riscv/src/profile.rs::JoltInstructionProfile::supports_source`) is false.
`joltDecode` takes none of these inputs.
Cost: O(1): a bounded number of field extractions and comparisons on a 32-bit word. -/
def joltDecode (w : BitVec 32) (advice : BitVec 64) : Option RiscvInstruction :=
  let d := rd w
  let a := rs1 w
  let b := rs2 w
  match (w.extractLsb 6 0).toNat with
  | 0x37 => some (.LUI d (immU w))
  | 0x17 => some (.AUIPC d (immU w))
  | 0x6f => some (.JAL d (immJ w))
  | 0x67 => if funct3 w = 0 then some (.JALR d a (immI w)) else none
  | 0x63 => match funct3 w with
    | 0 => some (.BEQ a b (immB w))
    | 1 => some (.BNE a b (immB w))
    | 4 => some (.BLT a b (immB w))
    | 5 => some (.BGE a b (immB w))
    | 6 => some (.BLTU a b (immB w))
    | 7 => some (.BGEU a b (immB w))
    | _ => none
  | 0x03 => match funct3 w with
    | 0 => some (.LB d a (immI w))
    | 1 => some (.LH d a (immI w))
    | 2 => some (.LW d a (immI w))
    | 3 => some (.LD d a (immI w))
    | 4 => some (.LBU d a (immI w))
    | 5 => some (.LHU d a (immI w))
    | 6 => some (.LWU d a (immI w))
    | _ => none
  | 0x23 => match funct3 w with
    | 0 => some (.SB b a (immS w))
    | 1 => some (.SH b a (immS w))
    | 2 => some (.SW b a (immS w))
    | 3 => some (.SD b a (immS w))
    | _ => none
  | 0x13 => match funct3 w with
    | 0 => some (.ADDI d a (immI w))
    | 2 => some (.SLTI d a (immI w))
    | 3 => some (.SLTIU d a (immI w))
    | 4 => some (.XORI d a (immI w))
    | 6 => some (.ORI d a (immI w))
    | 7 => some (.ANDI d a (immI w))
    | 1 => if w.extractLsb 31 26 = 0 then some (.SLLI d a (w.extractLsb 25 20)) else none
    | 5 => match (w.extractLsb 31 26).toNat with
      | 0 => some (.SRLI d a (w.extractLsb 25 20))
      | 0x10 => some (.SRAI d a (w.extractLsb 25 20))
      | _ => none
    | _ => none
  | 0x1b => match funct3 w, funct7 w with
    | 0, _ => some (.ADDIW d a (immI w))
    | 1, 0 => some (.SLLIW d a (w.extractLsb 24 20))
    | 5, 0 => some (.SRLIW d a (w.extractLsb 24 20))
    | 5, 0x20 => some (.SRAIW d a (w.extractLsb 24 20))
    | _, _ => none
  | 0x33 => match funct3 w, funct7 w with
    | 0, 0 => some (.ADD d a b)
    | 0, 0x20 => some (.SUB d a b)
    | 1, 0 => some (.SLL d a b)
    | 2, 0 => some (.SLT d a b)
    | 3, 0 => some (.SLTU d a b)
    | 4, 0 => some (.XOR d a b)
    | 5, 0 => some (.SRL d a b)
    | 5, 0x20 => some (.SRA d a b)
    | 6, 0 => some (.OR d a b)
    | 7, 0 => some (.AND d a b)
    | 0, 1 => some (.MUL d a b)
    | 1, 1 => some (.MULH d a b)
    | 2, 1 => some (.MULHSU d a b)
    | 3, 1 => some (.MULHU d a b)
    | 4, 1 => some (.DIV d a b advice)
    | 5, 1 => some (.DIVU d a b advice)
    | 6, 1 => some (.REM d a b advice)
    | 7, 1 => some (.REMU d a b advice)
    | _, _ => none
  | 0x3b => match funct3 w, funct7 w with
    | 0, 0 => some (.ADDW d a b)
    | 0, 0x20 => some (.SUBW d a b)
    | 1, 0 => some (.SLLW d a b)
    | 5, 0 => some (.SRLW d a b)
    | 5, 0x20 => some (.SRAW d a b)
    | 0, 1 => some (.MULW d a b)
    | 4, 1 => some (.DIVW d a b advice)
    | 5, 1 => some (.DIVUW d a b advice)
    | 6, 1 => some (.REMW d a b advice)
    | 7, 1 => some (.REMUW d a b advice)
    | _, _ => none
  | 0x0f => if funct3 w = 0 then some .FENCE else none
  | 0x2f =>
    let aq := w.getLsbD 26
    let rl := w.getLsbD 25
    match funct3 w, (w.extractLsb 31 27).toNat with
    | 2, 2 => if w.extractLsb 24 20 = 0 then some (.LR_W d a aq rl) else none
    | 3, 2 => if w.extractLsb 24 20 = 0 then some (.LR_D d a aq rl) else none
    | 2, 3 => some (.SC_W d a b aq rl)
    | 3, 3 => some (.SC_D d a b aq rl)
    | 2, 1 => some (.AMOSWAP_W d a b aq rl)
    | 3, 1 => some (.AMOSWAP_D d a b aq rl)
    | 2, 0 => some (.AMOADD_W d a b aq rl)
    | 3, 0 => some (.AMOADD_D d a b aq rl)
    | 2, 12 => some (.AMOAND_W d a b aq rl)
    | 3, 12 => some (.AMOAND_D d a b aq rl)
    | 2, 8 => some (.AMOOR_W d a b aq rl)
    | 3, 8 => some (.AMOOR_D d a b aq rl)
    | 2, 4 => some (.AMOXOR_W d a b aq rl)
    | 3, 4 => some (.AMOXOR_D d a b aq rl)
    | 2, 16 => some (.AMOMIN_W d a b aq rl)
    | 3, 16 => some (.AMOMIN_D d a b aq rl)
    | 2, 20 => some (.AMOMAX_W d a b aq rl)
    | 3, 20 => some (.AMOMAX_D d a b aq rl)
    | 2, 24 => some (.AMOMINU_W d a b aq rl)
    | 3, 24 => some (.AMOMINU_D d a b aq rl)
    | 2, 28 => some (.AMOMAXU_W d a b aq rl)
    | 3, 28 => some (.AMOMAXU_D d a b aq rl)
    | _, _ => none
  | 0x73 => match funct3 w with
    | 0 => if w = 0x00000073 then some .ECALL
      else if w = 0x00100073 then some .EBREAK
      else if w = 0x30200073 then some .MRET else none
    | 1 => (csr w).map fun c => .CSRRW d c a
    | 2 => (csr w).map fun c => .CSRRS d c a
    | 3 => (csr w).map fun c => .CSRRC d c a
    | 5 => (csr w).map fun c => .CSRRWI d c (w.extractLsb 19 15)
    | 6 => (csr w).map fun c => .CSRRSI d c (w.extractLsb 19 15)
    | 7 => (csr w).map fun c => .CSRRCI d c (w.extractLsb 19 15)
    | _ => none
  -- The inline, custom (`decode.rs::decode_custom`) and field-inline opcodes are outside
  -- standard RISC-V.
  | _ => none

/-- The `jolt.success` word, `crates/jolt-riscv/src/lib.rs::JOLT_SUCCESS_WORD` at the pinned upstream
revision. `crates/jolt-program/src/image/decode.rs::decode_custom` accepts it and rejects every other
word with its opcode and funct3, for example one with a nonzero rd. Cost: O(1), a literal. -/
def joltSuccessWord : BitVec 32 := 0x0000305B

/-- Jolt's `uncompress.rs::sign_bit_mask`; a set sign bit supplies the mask, e.g. -32.
Cost: O(1) 32-bit operations. -/
def signBitMask (value bit mask : BitVec 32) : BitVec 32 :=
  if value &&& bit = bit then mask else 0

end Decode

end

-- From jolt-qed, `JoltBytecode/Decode/Configuration.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions

namespace Decode

/-- The value of misa that `Hart/` installs directly (`WholeRun.sailRegs`): RV64, I, M, A and C.
It is not obtained by running the translated `sail_model_init`, which fails a Sail assertion on
an omitted extension (see `[modules]` in `sail-import/PROVENANCE.toml`).
It is Hart's chosen value, not the value 0x800000008014312f that Rust's
`tracer/src/emulator/cpu.rs::Cpu::new` writes, which `initialRegisterValue` uses.
No CSR instruction that `joltDecode` returns writes misa, since `JoltISA.SystemCSR` has no misa.
For example, bit 12 enables multiplication and division. Cost: O(1), a literal. -/
def resetMisa : BitVec 64 := 0x8000000000001105

/-- With `misa` at its reset value, Sail enables both M and A. -/
theorem enabledMA_reset (e : extension) (he : e = .Ext_M ∨ e = .Ext_A)
    (s : SailState) (hm : s.regs.get? Register.misa = some resetMisa) :
    currentlyEnabled e s = .ok true s := by
  have hr := readReg_eq_of_get? Register.misa s resetMisa hm
  rcases he with rfl | rfl <;> unfold currentlyEnabled <;>
    simp [hartSupports, andM, toBool, bind, EStateM.bind, pure, EStateM.pure, hr,
      resetMisa, _get_Misa_M, _get_Misa_A, Sail.BitVec.extractLsb]

/-- With `misa` at its reset value, Sail enables both Zmmul and Zalrsc. -/
theorem enabledSub_reset (e : extension) (he : e = .Ext_Zmmul ∨ e = .Ext_Zalrsc)
    (s : SailState) (hm : s.regs.get? Register.misa = some resetMisa) :
    currentlyEnabled e s = .ok true s := by
  have hM := enabledMA_reset .Ext_M (Or.inl rfl) s hm
  have hA := enabledMA_reset .Ext_A (Or.inr rfl) s hm
  rcases he with rfl | rfl <;> unfold currentlyEnabled <;>
    simp [hartSupports, orM, toBool, bind, EStateM.bind, pure, EStateM.pure, hM, hA]

/-- The reset value of `misa` enables Zaamo. -/
theorem enabledAMO_reset (s : SailState)
    (hm : s.regs.get? Register.misa = some resetMisa) :
    currentlyEnabled .Ext_Zaamo s = .ok true s := by
  have hA := enabledMA_reset .Ext_A (Or.inr rfl) s hm
  unfold currentlyEnabled
  simp [hartSupports, orM, toBool, bind, EStateM.bind, pure, EStateM.pure, hA]

/-- The hart never enables Zicfilp landing pads. -/
theorem landingPad_disabled : currentlyEnabled .Ext_Zicfilp = pure false := by
  funext s
  exact HartConfig.currentlyEnabled_Zicfilp_run s

/-- The hart always enables Zicsr. -/
theorem csr_enabled : currentlyEnabled .Ext_Zicsr = pure true := by
  funext s
  exact HartConfig.currentlyEnabled_Zicsr_run s

end Decode

end

-- From jolt-qed, `JoltBytecode/Decode/Execute.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions

open Lean Meta Elab Tactic

namespace Decode

/-- The callback for integer register writes has no effect on the Sail state. -/
theorem register_callback_pure (r : regidx) (v : BitVec 64) :
    xreg_write_callback r v = pure () := by
  cases r
  simp only [xreg_write_callback, reg_name_forwards, encdec_reg_forwards_matches,
    get_config_use_abi_names, Bool.false_eq_true, Bool.not_false, ↓reduceIte,
    Functions.not, pure_bind, xreg_full_write_callback]

end Decode

end

-- From jolt-qed, `JoltBytecode/Decode/ProofSupport.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions
open Lean Meta Elab Tactic

namespace Step

/-- Sail ASTs represented by a Jolt instruction; for example, ADD represents RTYPE ADD.
This is the decoder-facing spelling of `RiscvInstruction.Matches`. -/
abbrev Matches (i : RiscvInstruction) (ast : instruction) : Prop :=
  RiscvInstruction.Matches i ast

end Step

/-- Unfold `ext_decode` to the first test of Sail's 32-bit decoder.
Cost: one `whnf` of the goal's left side, which has no bound in general. -/
elab "decode32_start" : tactic => do
  evalTactic (← `(tactic| conv_lhs => whnf))

/-- Compressed register fields add eight without a carry, as in C.LW's x8–x15 operands. -/
private theorem decoder_creg_add (x : BitVec 32) :
    (x &&& 7#32) + 8#32 = (x &&& 7#32) ||| 8#32 := by
  apply BitVec.add_eq_or_of_and_eq_zero
  simp [BitVec.and_assoc]

/-- Jolt's sign mask on a parcel is its bit twelve gating the mask; for example, C.ADDI's
immediate has bits 31:6 set exactly when the parcel's sign bit is set. -/
private theorem decoder_sign_mask_bit (h : BitVec 16) (bit mask : BitVec 32) (hbit : bit.toNat = 4096) (i : Nat) :
    (Decode.signBitMask (h.setWidth 32) bit mask).getLsbD i = (h.getLsbD 12 && mask.getLsbD i) := by
  obtain rfl : bit = 0x1000#32 := BitVec.eq_of_toNat_eq hbit
  have hc : (h.setWidth 32 &&& 0x1000#32 = 0x1000#32) ↔ h.getLsbD 12 = true := by
    constructor
    · intro he
      have := congrArg (fun x : BitVec 32 => x.getLsbD 12) he
      simpa [-BitVec.getLsbD_eq_getElem] using this
    · intro hb
      apply BitVec.eq_of_getLsbD_eq
      intro j hj
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_setWidth, BitVec.getLsbD_ofNat]
      by_cases hj12 : j = 12
      · subst hj12; simp [-BitVec.getLsbD_eq_getElem, hb]
      · have : ¬ Nat.testBit 0x1000 j := by
          rw [show (0x1000 : Nat) = 2 ^ 12 by norm_num, Nat.testBit_two_pow]
          simpa using Ne.symm hj12
        simp [this]
  unfold Decode.signBitMask
  by_cases hb : h.getLsbD 12 = true
  · simp [-BitVec.getLsbD_eq_getElem, hc.mpr hb, hb]
  · simp [-BitVec.getLsbD_eq_getElem, hb, (not_congr hc).mpr hb]

open Lean Meta Simp in
/-- Read one bit of a concatenation, such as bit 3 of `a +++ b`. Simplification normalizes the
widths in the types of a concatenation but not in its instance, so the plain lemma
`BitVec.getLsbD_append` no longer matches; this simproc instantiates it by hand and leaves the
type check to the kernel. Cost per visited `getLsbD` term: two pattern matches, one `mkAppOptM`
and one `inferType`. -/
simproc decoderAppendBit (BitVec.getLsbD _ _) := fun e => do
  let_expr BitVec.getLsbD _ v i := e | return .continue
  let_expr HAppend.hAppend _ _ _ _ x y := v | return .continue
  let pr ← mkAppOptM ``BitVec.getLsbD_append #[none, none, some i, some x, some y]
  let some (_, _, rhs) := (← inferType pr).eq? | return .continue
  return .visit { expr := rhs, proof? := some pr }

/-- A slice below a left shift is zero; for example, opcode bits ignore an immediate shifted by twenty. -/
private theorem decoder_extract_shift_zero {n : Nat} (x : BitVec n) (start len shift : Nat)
    (h : start + len ≤ shift) : (x <<< shift).extractLsb' start len = 0 := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  have hs : start + i < shift := by omega
  simp [-BitVec.getLsbD_eq_getElem, BitVec.getLsbD_extractLsb',
    BitVec.getLsbD_shiftLeft, hi, hs]

/-- A slice above a left shift reads the original field; for example, bits 19:15 recover a register shifted by fifteen. -/
private theorem decoder_extract_shift_cancel {n : Nat} (x : BitVec n) (start len shift : Nat)
    (hs : shift ≤ start) (hn : start + len ≤ n) :
    (x <<< shift).extractLsb' start len = x.extractLsb' (start - shift) len := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  have hb : start + i < n := by omega
  have hk : ¬ start + i < shift := by omega
  have he : start + i - shift = start - shift + i := by omega
  simp [-BitVec.getLsbD_eq_getElem, BitVec.getLsbD_extractLsb',
    BitVec.getLsbD_shiftLeft, hi, hb, hk, he]

/-- Reduce decoder field arithmetic to natural-number quotients and remainders;
for example, funct3 is the three-bit remainder after shifting by twelve.
Cost: one `simp only` pass over the goal and every hypothesis, then one `omega` call per resulting
goal; neither has a polynomial bound in general. -/
macro "decoder_omega" : tactic => `(tactic|
  ((try simp only [Sail.BitVec.extractLsb, BitVec.toNat_eq, BitVec.toNat_ne, BitVec.extractLsb_toNat,
    BitVec.extractLsb'_toNat, BitVec.toNat_ushiftRight, BitVec.toNat_setWidth,
    BitVec.toNat_and, BitVec.ofNat_eq_ofNat, BitVec.natCast_eq_ofNat,
    BitVec.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.reducePow, Nat.reduceMod,
    Nat.reduceSub, Nat.reduceAdd, Nat.reduceDiv,
    Nat.and_two_pow_sub_one_eq_mod _ 1, Nat.and_two_pow_sub_one_eq_mod _ 2,
    Nat.and_two_pow_sub_one_eq_mod _ 3, Nat.and_two_pow_sub_one_eq_mod _ 5] at *) <;> omega))

/-- Reassociate the remaining field conjunctions, such as two orders of C.ADDI4SPN's zero bits.
Cost: one `whnf` of the goal and one `simp_all`, neither bounded in general. -/
elab "decoder_conjunctions" : tactic => withMainContext do
  if (← whnf (← getMainTarget)).isConstOf ``False then
    throwError "guard reduced to False"
  evalTactic (← `(tactic| solve | simp_all only [and_assoc, and_left_comm, and_comm]))

/-- Check field identities bit by bit, then solve their Boolean consequences.
For example, extracting two low funct3 bits agrees with extracting them from the word.
Only bit positions are expanded; instruction words are never enumerated.
Cost: one `simp` of the goal using every hypothesis, then on each resulting goal `decoder_omega`
(a `simp only` pass over the goal and each of the n hypotheses, then `omega`). If that fails, per
goal: `intros`, two `simp only` passes over the goal and each hypothesis, one `simp_all`, which
re-simplifies every hypothesis with the others until none changes, and then `assumption` (one scan
of the hypotheses) or `decoder_conjunctions`. No bound in general. -/
macro "decoder_bits" : tactic => `(tactic|
  ((try simp [-BitVec.shiftLeft_add_distrib, decoder_creg_add,
    Sail.BitVec.extractLsb, BitVec.extractLsb, BitVec.extractLsb'_or, BitVec.extractLsb'_and,
    decoder_extract_shift_zero, decoder_extract_shift_cancel, *]) <;> first
  | decoder_omega
  | (intros
     (try simp only [Sail.BitVec.extractLsb, BitVec.extractLsb,
       ← BitVec.getLsbD_eq_getElem] at *) <;>
     (try simp only [BitVec.eq_of_getLsbD_eq_iff, Nat.forall_lt_succ_right,
       Nat.not_lt_zero, decoderAppendBit] at *) <;>
     simp_all [-BitVec.getLsbD_eq_getElem, -BitVec.append_eq, -Nat.lt_add_one, -BitVec.shiftLeft_add_distrib, decoder_creg_add, BitVec.eq_of_getLsbD_eq_iff,
       Nat.forall_lt_succ_right, Nat.le_one_iff_eq_zero_or_eq_one, BitVec.getLsbD_signExtend,
       decoderAppendBit, BitVec.getLsbD_ofNat, BitVec.toNat_ofNat, decoder_sign_mask_bit,
       ← BitVec.getLsbD_eq_extractLsb', Nat.testBit_eq_decide_div_mod_eq]
     <;> first | assumption | decoder_conjunctions)))

private theorem decoder_f3_lo (w : BitVec 32) (n : BitVec 3)
    (h : w.extractLsb 14 12 = n) : w.extractLsb 13 12 = n.extractLsb 1 0 := by
  simp only [BitVec.extractLsb] at *
  decoder_omega
private theorem decoder_f3_hi (w : BitVec 32) (n : BitVec 3)
    (h : w.extractLsb 14 12 = n) : w.extractLsb 14 14 = n.extractLsb 2 2 := by
  simp only [BitVec.extractLsb] at *
  decoder_omega

/-- Add the bit-vector form of each `BitVec.toNat` field hypothesis to the goal.
Cost: for each of the n hypotheses, one `whnf` of its type. For each `BitVec.toNat` equation, one
scan of the n hypotheses, one new hypothesis and its proof term; for a funct3 field, one more
`whnf` and two more facts, each built with `mkAppM` and `inferType`. In all, O(n^2) expression
comparisons and O(n) `whnf`, `mkAppM` and `inferType` calls, of which `whnf` has no bound in
general. -/
private def prepareDecoderFields : TacticM Unit := withMainContext do
  let mut g ← getMainGoal
  let decls := (← getLCtx).decls.toArray.filterMap id
  for d in decls do
    unless d.isImplementationDetail do
      if let some (_, l, r) := (← whnf d.type).eq? then
        if l.isAppOfArity ``BitVec.toNat 2 then
          let args := l.getAppArgs
          let n := args[0]!
          let x := args[1]!
          let bv := mkApp2 (mkConst ``BitVec.ofNat) n r
          let ty ← mkEq x bv
          if decls.any (fun existing => existing.type == ty) then continue
          let pr := mkApp4 (mkConst ``BitVec.eq_of_toNat_eq) n x bv d.toExpr
          let name ← mkFreshUserName `decoded_field
          let g' ← g.assert name ty pr
          let (fv, g') ← g'.intro1P
          g := g'
          if x.isAppOfArity ``Sail.BitVec.extractLsb 4 && (← whnf x.getAppArgs[2]!).rawNatLit? == some 14 then
            for name in [``decoder_f3_lo, ``decoder_f3_hi] do
              let p ← g.withContext <| mkAppM name #[x.getAppArgs[1]!, bv, mkFVar fv]
              let g' ← g.assert (← mkFreshUserName `decoded_part) (← g.withContext <| inferType p) p
              let (_, g') ← g'.intro1P
              g := g'
  setGoals [g]

/-- Proofs that Sail's extension checks hold, from `hreset` and `hinv`.
Cost: two lookups in the local context and at most six proof terms. -/
private def decoderRunProofs (s : Expr) : TacticM (Array Expr) := withMainContext do
  let mut proofs := #[]
  if let some d := (← getLCtx).findFromUserName? `hreset then
    for (a, b, theoremName) in [(``extension.Ext_M, ``extension.Ext_A, ``Decode.enabledMA_reset),
        (``extension.Ext_Zmmul, ``extension.Ext_Zalrsc, ``Decode.enabledSub_reset)] do
      for left in [true, false] do
        let x := mkConst (if left then a else b)
        let p ← mkEq x (mkConst a)
        let q ← mkEq x (mkConst b)
        let he := mkApp3 (mkConst (if left then ``Or.inl else ``Or.inr)) p q (← mkEqRefl x)
        proofs := proofs.push (← mkAppM theoremName #[x, he, s, d.toExpr])
    proofs := proofs.push (← mkAppM ``Decode.enabledAMO_reset #[s, d.toExpr])
  if let some d := (← getLCtx).findFromUserName? `hinv then
    proofs := proofs.push (← mkAppM ``_root_.Step.currentlyEnabled_Zca_run #[s, d.toExpr])
  return proofs

private theorem decoder_width_matches (x : BitVec 2) : width_enc_backwards_matches x = true := by
  revert x
  decide

private theorem decoder_bool_matches (x : BitVec 1) : bool_bit_backwards_matches x = true := by
  revert x
  decide

private theorem decoder_bool_value (x : BitVec 1) : bool_bit_backwards x = (x == 1) := by
  unfold bool_bit_backwards
  split <;> simp_all

private theorem decoder_reg_beq (a b : BitVec 5) :
    (regidx.Regidx a == regidx.Regidx b) = (a == b) := by rfl

/-- Reduce the decoder term `x` to a value, with a proof of the equation.
Cost: no bound in general, since it is `partial` and calls `whnf`, `isDefEq` and `simp`. Each
level scans the r entries of `runs`, with one `whnf` and up to two `isDefEq` calls per entry, and
runs `whnf` on `x`. At a Boolean guard that is not a `decide`, it scans `runs` a second time. It
then makes up to four proof attempts (cheap false, cheap true, thorough false, thorough true),
restoring the saved state after each failure. Each attempt scans the n local declarations for
field names and runs up to three `simp only` passes, two of them over every hypothesis; the cheap
attempt then runs one `simp` and `decoder_omega` on each resulting goal, and the thorough one runs
one `simp` that uses every hypothesis, one `whnf` per remaining goal and `decoder_bits`. It then
recurses on one argument; the depth is the nesting depth of matches and guards in `x`. -/
private partial def reduceDecoder (x : Expr) (runs : Array Expr) : TacticM (Expr × Expr) := withoutRecover do
  let ty ← inferType x
  for pr in runs do
    let some (_, l, r) := (← whnf (← inferType pr)).eq? | continue
    if ← isDefEq ty (← inferType l) then
      if ← isDefEq x l then return (r, pr)
  let e ← whnf x
  let fn := e.getAppFn
  let args := e.getAppArgs
  let idx ← if fn.isConstOf ``Bool.rec then pure 3
    else if let some info ← getMatcherInfo? fn.constName! then pure info.getFirstDiscrPos
    else if let .recInfo info ← getConstInfo fn.constName! then pure info.getMajorIdx
    else throwError "stuck decoder: {e}"
  if fn.isConstOf ``Bool.rec then
    let isDecide := args[3]!.isAppOfArity ``decide 2
    let rewriteGuard (value hp : Expr) : MetaM (Expr × Expr) := do
      let p := Expr.lam `guard (mkConst ``Bool) (mkAppN fn (args.set! 3 (.bvar 0))) .default
      return (mkAppN fn (args.set! 3 value), ← mkCongrArg p hp)
    unless isDecide do
      for pr in runs do
        let some (_, l, r) := (← whnf (← inferType pr)).eq? | continue
        if ← isDefEq (← inferType l) (mkConst ``Bool) then
          if ← isDefEq args[3]! l then return ← rewriteGuard r pr
    let prop ← if isDecide then pure args[3]!.getAppArgs[0]!
      else mkEq args[3]! (mkConst ``Bool.true)
    let inst := if isDecide then args[3]!.getAppArgs[1]! else mkConst ``Bool.true
    let saved ← saveState
    let prove (b : Bool) (thorough : Bool) : TacticM Expr := do
      let m ← mkFreshExprMVar (if b then prop else mkNot prop)
      setGoals [m.mvarId!]
      let fieldNames := (← getLCtx).decls.toArray.filterMap fun od => do
        let d ← od
        if d.userName.toString.startsWith "word_field" || d.userName.toString.startsWith "word_part" then
          some (mkIdent d.userName)
        else none
      if !fieldNames.isEmpty then
        evalTactic (← `(tactic| try simp only [encdec_uop_backwards_matches,
          encdec_bop_backwards_matches, encdec_iop_backwards_matches,
          encdec_mul_op_backwards_matches,
          encdec_amoop_backwards_matches, encdec_csrop_backwards_matches,
          $[$fieldNames:ident],*]))
      else
        evalTactic (← `(tactic| try simp only [*]))
      if (← getGoals).isEmpty then return (← instantiateMVars m)
      evalTactic (← `(tactic| try simp only [Decode.signBitMask] at *))
      evalTactic (← `(tactic| try simp only [Sail.BitVec.extractLsb, BitVec.extractLsb] at *))
      if (← getGoals).isEmpty then return (← instantiateMVars m)
      unless thorough do
        -- Guards about parcel fields are linear arithmetic once the field expressions are unfolded.
        evalTactic (← `(tactic| simp [-BitVec.shiftLeft_add_distrib, Sail.BitVec.extractLsb, BitVec.extractLsb,
          Decode.signBitMask, decoder_creg_add, Functions.regidx_bit_width, decoder_reg_beq, bne, zreg, sp, ra, zero_extend, Sail.BitVec.zeroExtend, encdec_reg_backwards_matches, encdec_creg_backwards_matches, Functions.base_E_enabled,
          encdec_uop_backwards_matches, encdec_bop_backwards_matches, encdec_iop_backwards_matches,
          encdec_amoop_backwards_matches, encdec_mul_op_backwards_matches, encdec_csrop_backwards_matches, width_enc_wide_backwards_matches,
          lrsc_width_valid, decoder_width_matches, decoder_bool_matches, valid_load_encdec, Functions.xlen_bytes, Functions.xlen, width_enc_backwards, width_enc_wide_backwards, decoder_bool_value, Functions.not] <;> decoder_omega))
        unless (← getGoals).isEmpty do throwError "guard needs the thorough proof"
        return (← instantiateMVars m)
      evalTactic (← `(tactic| simp [-BitVec.shiftLeft_add_distrib, Sail.BitVec.extractLsb, BitVec.extractLsb,
        Decode.signBitMask, decoder_creg_add, Functions.regidx_bit_width, decoder_reg_beq, bne, zreg, sp, ra, zero_extend, Sail.BitVec.zeroExtend, encdec_reg_backwards_matches, encdec_creg_backwards_matches, Functions.base_E_enabled,
        encdec_uop_backwards_matches, encdec_bop_backwards_matches, encdec_iop_backwards_matches,
        encdec_amoop_backwards_matches, encdec_mul_op_backwards_matches, encdec_csrop_backwards_matches, width_enc_wide_backwards_matches,
        lrsc_width_valid, decoder_width_matches, decoder_bool_matches, valid_load_encdec, Functions.xlen_bytes, Functions.xlen, width_enc_backwards, width_enc_wide_backwards, decoder_bool_value, Functions.not, *]))
      for g in ← getGoals do
        if (← whnf (← g.getType)).isConstOf ``False then
          throwError "guard has the opposite value"
      unless (← getGoals).isEmpty do evalTactic (← `(tactic| decoder_bits))
      unless (← getGoals).isEmpty do throwError "guard unresolved"
      instantiateMVars m
    -- Failing a guard's proof is expensive, so try the cheap bit-arithmetic proof of each value
    -- before the thorough one.
    let (b, hp) ← try pure (false, ← prove false false) catch _ => do
      saved.restore
      try pure (true, ← prove true false) catch _ => do
        saved.restore
        try pure (false, ← prove false true) catch _ => do
          saved.restore
          pure (true, ← prove true true)
    unless isDecide do
      let hp ← if b then pure hp else mkAppM ``Bool.eq_false_of_not_eq_true #[hp]
      let value := mkConst (if b then ``Bool.true else ``Bool.false)
      return ← rewriteGuard value hp
    let .forallE _ _ resultTy _ ← inferType args[1]! | throwError "branch type expected"
    let u ← getLevel resultTy
    let mut eq := mkApp6 (mkConst (if b then ``dite_eq_left else ``dite_eq_right) [u])
      prop inst hp resultTy args[2]! args[1]!
    let mut result := mkApp args[if b then 2 else 1]! hp
    for arg in args.toList.drop 5 do
      result := mkApp result arg
      eq ← mkCongrFun eq arg
    return (result, eq)
  let (v, pr) ← reduceDecoder args[idx]! runs
  let p := Expr.lam `decoded_arg (← inferType args[idx]!)
    (mkAppN fn (args.set! idx (.bvar 0))) .default
  let eq ← mkCongrArg p pr
  return (mkAppN fn (args.set! idx v), eq)

/-- Reduce one accepted opcode/function-field case, such as ADD's funct7=0 case.
The emitted equality and matching proofs are checked by Lean's kernel.
Cost: `prepareDecoderFields`, which makes O(n^2) comparisons for n hypotheses;
`decoderRunProofs`; one scan of the hypotheses with one `whnf` each, giving at most n + 8 run
proofs; `decode32_start`; then at most 400 steps, each one `whnf`, possibly one `isDefEq`, and one
`reduceDecoder` call over those run proofs. Finally one `simp only` pass over every hypothesis and,
on each remaining goal, up to two `exact` attempts, one `simp` that uses every hypothesis, and
`rfl` or `decoder_bits`. No bound in general. -/
elab "decode32_case" : tactic => do
  prepareDecoderFields
  withMainContext <| evalTactic (← `(tactic| refine ⟨?_, ?_, ?_⟩))
  let gs ← getGoals
  let (eqGoal, remaining) ← if (← whnf (← gs.head!.getType)).isConstOf ``instruction then
    gs.head!.setKind .natural
    pure (gs[1]!, gs.drop 2)
  else pure (gs.head!, gs.tail!)
  setGoals [eqGoal]
  let s ← withMainContext do
    let some (_, l, _) := (← whnf (← eqGoal.getType)).eq? | throwError "decoder equality expected"
    pure l.getAppArgs[1]!
  let mut runs ← decoderRunProofs s
  let fields ← withMainContext do
    let mut fs := #[]
    for d in ← getLCtx do
      unless d.isImplementationDetail do
        if let some (_, _, _) := (← whnf d.type).eq? then
          fs := fs.push d.toExpr
    pure fs
  runs := runs ++ fields
  for name in [``Decode.landingPad_disabled, ``Decode.csr_enabled] do
    runs := runs.push (← mkCongrFun (mkConst name) s)
  evalTactic (← `(tactic| decode32_start))
  let g ← getMainGoal
  g.withContext do
    let some (_, left, right) := (← whnf (← g.getType)).eq? | throwError "equality expected"
    let ty ← inferType left
    let u ← getLevel ty
    let mut cursor := left
    let mut proof ← mkEqRefl left
    let mut done_ := false
    for _ in [:400] do
      unless done_ do
        let e ← whnf cursor
        if e.isAppOf ``EStateM.Result.ok then
          unless ← isDefEq e right do throwError "wrong decoded result"
          g.assign proof
          done_ := true
        else
          setGoals [g]
          let (next, pr) ← reduceDecoder cursor runs
          proof := mkApp6 (mkConst ``Eq.trans [u]) ty left cursor next proof pr
          cursor := next
    unless done_ do throwError "decoder reduction did not finish"
    setGoals []
  setGoals remaining
  withMainContext <| evalTactic (← `(tactic| try simp only [Sail.BitVec.extractLsb, BitVec.extractLsb] at *))
  -- Supply FENCE's operands before normalization expands their equalities.
  withMainContext <| evalTactic (← `(tactic| first
  | exact Or.inl ⟨_, _, _, _, _, rfl⟩
  | exact Or.inr rfl
  | simp [_root_.Step.Matches, RiscvInstruction.Matches, Decode.rd, Decode.rs1, Decode.rs2,
    Decode.immI, Decode.immS, Decode.immB, Decode.immU, Decode.immJ,
    Sail.BitVec.extractLsb, BitVec.extractLsb, Functions.regidx_bit_width,
    Sail.BitVec.access, width_enc_backwards, width_enc_wide_backwards, decoder_bool_value, *] <;> first | rfl | decoder_bits))

end
