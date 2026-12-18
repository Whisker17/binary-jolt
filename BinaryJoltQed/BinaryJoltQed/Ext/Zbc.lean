import Mathlib.Data.List.Nodup
import BinaryJoltQed.Ext.Encoding

/-!
# The Zbc instructions

The Zbc instructions `CLMUL`, `CLMULH` and `CLMULR` multiply 64-bit registers without carries.
Each writes 64 bits of the 128-bit carry-less product of `x[rs1]` and `x[rs2]`. The book describes
them in `docs/book/src/04-families.md`, section "Zbc". Sail decodes and executes them
itself, and `Hart/Zbc/` relates these definitions to Sail's decoder and execute clauses.

`product` is the carry-less product, `getLsbD_product` gives its bits, and `Op.project` selects the
64 bits that each instruction writes. `step` writes the result to `rd`, so `rd = 0` only advances
the PC.
-/

namespace BinaryJoltQed.Full.Zbc

open Rv64i (Reg Word State)
open Ext (RType)

variable {K : Nat}

/-- The three operations (`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply`). -/
inductive Op
  /-- Sail's `CLMUL` takes the low 64 bits of the product. -/
  | clmul
  /-- Sail's `CLMULH` takes the high 64 bits of the product. -/
  | clmulh
  /-- Sail's `CLMULR` takes bits 63 through 126 of the product. -/
  | clmulr
  deriving DecidableEq, Repr

/-- The `funct3` field that selects the operation
(`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply::from_key`). -/
def Op.funct3 : Op → BitVec 3
  | .clmul => 1
  | .clmulr => 2
  | .clmulh => 3

/-- The operation that a `funct3` field selects
(`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply::from_key`). -/
def Op.ofFunct3? (f : BitVec 3) : Option Op :=
  if f = 1 then some .clmul
  else if f = 2 then some .clmulr
  else if f = 3 then some .clmulh
  else none

/-- Sail's `CLMUL`, `CLMULH` and `CLMULR` allow every register, including `x0`, in every field. -/
structure Instr where
  /-- The operation selected by `encdec_backwards`. -/
  op : Op
  /-- The destination of `wX_bits`. -/
  rd : Reg
  /-- The first source read by `rX_bits`. -/
  rs1 : Reg
  /-- The second source read by `rX_bits`. -/
  rs2 : Reg
  deriving DecidableEq, Repr

/-- The OP opcode shared by Zbc and register arithmetic in Sail's `encdec_backwards`. -/
def opcode : BitVec 7 := 0x33

/-- The `funct7` field of every Zbc instruction
(`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply::from_key`). -/
def funct7 : BitVec 7 := 0x05

/-- The R-type word for Sail's `encdec_backwards`, with `rs2` above `rs1`. -/
def Instr.encode (i : Instr) : BitVec 32 :=
  RType.encode
    { funct7, rs2 := i.rs2, rs1 := i.rs1, funct3 := i.op.funct3, rd := i.rd, opcode }

/-- The Zbc instruction that a word encodes. Rust checks the opcode and the function fields in
`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply::from_key` and accepts every
register field. -/
def decode (w : BitVec 32) : Option Instr :=
  let f := RType.ofWord w
  if f.opcode = opcode ∧ f.funct7 = funct7 then
    (Op.ofFunct3? f.funct3).map fun op => { op, rd := f.rd, rs1 := f.rs1, rs2 := f.rs2 }
  else none

/-! ## The carry-less product -/

/-- For every set bit of `right`, XOR `left` shifted by that bit index into the 128-bit product
(`crates/binary-jolt-isa/src/binary_multiply.rs::carryless_product`). -/
def product (left right : Word) : BitVec 128 :=
  (List.range 64).foldl
    (fun acc bit => if right.getLsbD bit then acc ^^^ (left.setWidth 128 <<< bit) else acc) 0

/-- The result is the low 64 bits of `P`, `P >> 64` or `P >> 63`
(`crates/binary-jolt-arith/src/family/binary.rs::CarrylessRecord::result_from_product`). -/
def Op.project : Op → BitVec 128 → Word
  | .clmul, p => p.setWidth 64
  | .clmulh, p => (p >>> 64).setWidth 64
  | .clmulr, p => (p >>> 63).setWidth 64

/-- The value that the instruction writes to `rd`, read from the registers before the instruction
(`crates/binary-jolt-tracer/src/source_trace/segment/replay/exec.rs::execute_binary_mini`). -/
def Instr.result (i : Instr) (σ : State K) : Word :=
  i.op.project (product (σ.read i.rs1) (σ.read i.rs2))

/-- Sail's `run_hart_active` advances the PC by 4. Its `wX_bits` drops writes to `x0`,
so only the modeled PC changes when `rd = 0`. -/
def step (i : Instr) (σ : State K) : State K :=
  σ.next i.rd (i.result σ)

/-- The Zbc operation always succeeds because it reads no memory and checks no operand
(`crates/binary-jolt-tracer/src/source_trace/segment/replay/exec.rs::execute_binary_mini`). -/
def exec (i : Instr) (σ : State K) : Option (State K) :=
  some (step i σ)

/-! ## The decoder -/

/-- The local `funct3` decoder inverts the selector for `CLMUL`, `CLMULR` and `CLMULH`. -/
theorem Op.ofFunct3?_eq_some_iff {f : BitVec 3} {op : Op} :
    Op.ofFunct3? f = some op ↔ f = op.funct3 := by
  cases op <;> revert f <;> decide

/-- The local decoder accepts exactly the R-type encoding of each `CLMUL`, `CLMULH` or `CLMULR`. -/
theorem decode_eq_some_iff {w : BitVec 32} {i : Instr} : decode w = some i ↔ w = i.encode := by
  constructor
  · intro h
    simp only [decode] at h
    split at h
    case isFalse => cases h
    case isTrue hf =>
    obtain ⟨op, hop, rfl⟩ := Option.map_eq_some_iff.mp h
    have f3 := Op.ofFunct3?_eq_some_iff.mp hop
    refine (RType.encode_ofWord w).symm.trans (congrArg RType.encode ?_)
    generalize RType.ofWord w = f at *
    obtain ⟨a, b, c, d, e, g⟩ := f
    cases hf.1; cases hf.2; cases f3
    rfl
  · rintro rfl
    simp [decode, Instr.encode, Op.ofFunct3?_eq_some_iff.mpr rfl]

/-- Each `CLMUL`, `CLMULH` or `CLMULR` survives encoding and local decoding. -/
@[simp] theorem decode_encode (i : Instr) : decode i.encode = some i := decode_eq_some_iff.mpr rfl

/-- The fields used by `encdec_backwards` distinguish the encodings of all Zbc instructions. -/
theorem encode_injective : Function.Injective Instr.encode := fun i j h =>
  Option.some.inj ((decode_encode i).symm.trans ((congrArg decode h).trans (decode_encode j)))

/-- The local Zbc decoder rejects every `funct3` outside the three values selected by
`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply::from_key` for opcode `0x33`. -/
theorem decode_eq_none_of_funct3 {w : BitVec 32} (f3 : (RType.ofWord w).funct3 ∉ [1, 2, 3]) :
    decode w = none := by
  cases h : decode w with
  | none => rfl
  | some i =>
    obtain ⟨op, rd, rs1, rs2⟩ := i
    rw [decode_eq_some_iff.mp h, Instr.encode, RType.ofWord_encode] at f3
    refine (f3 ?_).elim
    show op.funct3 ∈ [1, 2, 3]
    cases op <;> decide

/-! ## The product -/

/-- Bit `k` of the product is the parity of the number of bits `j` of `right` that are set and
have `left[k - j]` set, with `j ≤ k`
(`crates/binary-jolt-isa/src/binary_multiply.rs::carryless_product`). -/
theorem getLsbD_product (left right : Word) (k : Nat) :
    (product left right).getLsbD k =
      decide (((List.range 64).filter fun j =>
        decide (j ≤ k) && left.getLsbD (k - j) && right.getLsbD j).length % 2 = 1) := by
  have shifted (j : Nat) (hj : j < 64) :
      (left.setWidth 128 <<< j).getLsbD k = (decide (j ≤ k) && left.getLsbD (k - j)) := by
    by_cases high : 128 ≤ k
    · rw [BitVec.getLsbD_of_ge _ _ high, BitVec.getLsbD_of_ge left _ (by omega)]
      simp
    by_cases lt : k < j <;>
      simp [lt, show j ≤ k ↔ ¬ k < j by omega, -BitVec.getLsbD_eq_getElem,
        BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth, show k < 128 by omega,
        show k - j < 128 by omega]
  have parity (n : Nat) (b : Bool) :
      (decide (n % 2 = 1) ^^ b) = decide ((n + (if b then 1 else 0)) % 2 = 1) := by
    cases b
    · simp
    · have toggle : (n + 1) % 2 = 1 ↔ ¬ n % 2 = 1 := by omega
      simp only [↓reduceIte, Bool.xor_true, toggle, decide_not]
  unfold product
  generalize h : List.range 64 = xs
  have bound : ∃ n ≤ 64, xs = List.range n := ⟨64, Nat.le_refl _, h.symm⟩
  clear h
  obtain ⟨n, bound, rfl⟩ := bound
  revert bound
  induction n with
  | zero => simp
  | succ n ih =>
    intro bound
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      List.filter_append, List.length_append]
    cases bit : right.getLsbD n
    · simp only [Bool.false_eq_true, ↓reduceIte, ih (by omega), List.filter_cons, bit,
        Bool.and_false, List.filter_nil, List.length_nil, Nat.add_zero]
    · rw [ite_eq_left rfl, BitVec.getLsbD_xor, ih (by omega), shifted n (by omega), parity]
      simp only [List.filter_cons, bit, Bool.and_true, List.filter_nil]
      split <;> rfl

/-- The product has degree at most 126, so bit 127 is zero. Rust's comment on
`crates/binary-jolt-isa/src/binary_multiply.rs::carryless_product` states this bound. -/
theorem getLsbD_product_of_le (left right : Word) {k : Nat} (high : 127 ≤ k) :
    (product left right).getLsbD k = false := by
  rw [getLsbD_product, decide_eq_false_iff_not]
  have empty : ((List.range 64).filter fun j =>
      decide (j ≤ k) && left.getLsbD (k - j) && right.getLsbD j) = [] := by
    refine List.filter_eq_nil_iff.mpr fun j mem => ?_
    have far : 64 ≤ k - j := by
      rw [List.mem_range] at mem
      omega
    simp [BitVec.getLsbD_of_ge left (k - j) far]
  simp [empty]

/-- The carry-less product is commutative. Sail's `carryless_mul` loops over the bits of `x[rs1]`,
and Rust's `crates/binary-jolt-isa/src/binary_multiply.rs::carryless_product` over those of
`x[rs2]`. -/
theorem product_comm (left right : Word) : product left right = product right left := by
  apply BitVec.eq_of_getLsbD_eq
  intro k _
  let hits (a b : Word) := (List.range 64).filter fun j =>
    decide (j ≤ k) && a.getLsbD (k - j) && b.getLsbD j
  have bound (a b : Word) : (hits a b).length ≤ (hits b a).length := by
    have nodup : ((hits a b).map (k - ·)).Nodup := by
      refine List.Nodup.map_on ?_ (List.nodup_range.filter _)
      intro x hx y hy eq
      simp only [hits, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at hx hy
      omega
    rw [← List.length_map (f := (k - ·))]
    apply nodup.length_le_of_subset
    intro i hi
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hi
    simp only [hits, List.mem_filter, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at hj ⊢
    obtain ⟨_, ⟨le, ha⟩, hb⟩ := hj
    rw [Nat.sub_sub_self le]
    refine ⟨?_, ⟨Nat.sub_le _ _, hb⟩, ha⟩
    by_contra far
    rw [BitVec.getLsbD_of_ge a _ (by omega)] at ha
    contradiction
  rw [getLsbD_product, getLsbD_product]
  have eq := Nat.le_antisymm (bound left right) (bound right left)
  unfold hits at eq
  rw [eq]

/-! ## The step -/

/-- The PC advances by 4 as in Sail's `run_hart_active` for a base word. -/
@[simp] theorem step_pc (i : Instr) (σ : State K) : (step i σ).pc = σ.pc + 4 := by
  simp only [step, Rv64i.State.next]

/-- Sail's `execute_CLMUL`, `execute_CLMULH` and `execute_CLMULR` leave RAM unchanged. -/
@[simp] theorem step_ram (i : Instr) (σ : State K) : (step i σ).ram = σ.ram := by
  unfold step Rv64i.State.next Rv64i.State.write
  split <;> rfl

/-- Sail's `wX` discards a write to `x0`, so only the modeled PC changes. -/
theorem step_of_rd_eq_zero (i : Instr) (σ : State K) (zero : i.rd = 0) :
    step i σ = { σ with pc := σ.pc + 4 } := by
  simp [step, Rv64i.State.next, Rv64i.State.write, zero]

/-- For a nonzero destination, Sail's `wX` updates just that general-purpose register. -/
theorem step_of_rd_ne_zero (i : Instr) (σ : State K) (nonzero : i.rd ≠ 0) :
    step i σ =
      { σ with
        pc := σ.pc + 4
        regs := fun r => if r = i.rd then i.result σ else σ.regs r } := by
  unfold step Rv64i.State.next Rv64i.State.write
  split
  · exact absurd ‹_› nonzero
  · rfl

/-- After `wX_bits` writes a nonzero `rd`, the register holds the result from the old operands. -/
theorem read_step_rd (i : Instr) (σ : State K) (nonzero : i.rd ≠ 0) :
    (step i σ).read i.rd = i.result σ := by
  rw [step_of_rd_ne_zero i σ nonzero]
  show (if i.rd = 0 then 0 else if i.rd = i.rd then i.result σ else σ.regs i.rd) = i.result σ
  rw [if_neg nonzero, if_pos rfl]

/-- Sail's `wX_bits` preserves every general-purpose register other than `rd`. -/
theorem read_step_of_ne (i : Instr) (σ : State K) {r : Reg} (other : r ≠ i.rd) :
    (step i σ).read r = σ.read r := by
  by_cases zero : i.rd = 0
  · simp [step_of_rd_eq_zero i σ zero, Rv64i.State.read]
  · simp [step_of_rd_ne_zero i σ zero, Rv64i.State.read, other]

end BinaryJoltQed.Full.Zbc
