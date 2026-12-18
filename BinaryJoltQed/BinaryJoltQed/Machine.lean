/-!
# The RV64IM machine

`Instr` models RV64I and the thirteen RV64M instructions. `exec` executes one instruction,
`step` checks a cycle and `run` repeats it. `Program.Admits false` excludes every M instruction,
even one that discards its result. `SoundPremises` and `HonestPremises` require this restriction.
The file proves `step_eq_some_iff`,
`read_write`, `locate_spec`, `locate_contained`, `exec_ecall` and the case split
`Instr.inS1_or_inS2_or_isAccess_or_inM`. At its end, 49 `#guard` examples and four `example` proofs,
checked against the ISA manual by hand, test the machine on concrete inputs. The machine has these
properties:

* one hart with registers `x0..x31`; `x0` reads zero and writes to it are ignored;
* the program is a partial map from PC to instruction, fetched by PC;
* RAM is `K` little-endian doublewords at `[lowestAddress, lowestAddress + 8K)`, apart from the
  program;
* there are no traps: `ECALL`, `EBREAK` and `jolt.success` leave the state unchanged
  (`NextPC = PC`), and `FENCE` only advances the PC;
* a cycle requires both its current and successor PCs to be multiples of 4 and to fetch
  instructions. Every byte of a data access must lie inside RAM. When `Window.zicclsm` is
  false, the address must also be a multiple of the access width. When it is true, an access
  may start at any byte and may span two consecutive doublewords, as the RISC-V extension
  Zicclsm (misaligned loads and stores to main memory succeed) allows.

`Refinement/M.lean` proves the M steps against the pinned Sail model. The pinned Sail model
supports misaligned accesses and performs them one byte at a time. The load and store
refinements therefore cover misaligned accesses, including those that span two doublewords,
whenever the window allows them. Agreement with the unprivileged ISA manual remains a matter
of review.

The comparison with the Rust test interpreter
(`crates/binary-jolt-arith/tests/suite/common/interp.rs::step_with_straddle`) rests on reading.
It covers RV64I only. For a positive cycle count we expect successful runs to agree on the
final architectural state given corresponding decoded, aligned programs and initial states,
matching RAM geometry, default data-access alignment and enough Rust RAM storage capacity.
No Lean theorem or direct interpreter test establishes this. On the fifteen standard Rust runs
in `fixtures/runs/`, `Tests/Exec/States.lean` compares the scan with the machine before each
cycle, including the reads, and checks each next PC and final RAM. `Tests/Exec/RunBridges.lean`
compares the committed bytes with the machine's honest table.

`step` checks the successor in the same cycle, as required by invariant 4. Rust checks jump
and taken branch targets immediately and checks fall-through on the next fetch or at the end
of `run`. Lean's `run 0` returns the initial state. Rust still validates the final PC at zero
cycles.

`Program.Aligned` requires bit 0 of every listed branch and JAL offset to be zero, as it is
after decoding. For an untaken branch, only `Program.Aligned` constrains the offset. Since
`step` checks the fall-through PC in that case, an untaken branch with offset `+2` can step.
-/

namespace BinaryJoltQed.Rv64i

/-- A register index; `0` is `x0`. -/
abbrev Reg := BitVec 5
/-- A 64-bit register, PC or memory doubleword. -/
abbrev Word := BitVec 64

/-- The six conditional branches. -/
inductive BranchOp | beq | bne | blt | bge | bltu | bgeu
  deriving DecidableEq, Repr

/-- The seven loads. -/
inductive LoadOp | lb | lh | lw | ld | lbu | lhu | lwu
  deriving DecidableEq, Repr

/-- The four stores. -/
inductive StoreOp | sb | sh | sw | sd
  deriving DecidableEq, Repr

/-- The register-immediate ALU operations other than shifts and `ADDIW`. -/
inductive ImmOp | addi | slti | sltiu | xori | ori | andi
  deriving DecidableEq, Repr

/-- The 64-bit immediate shifts (6-bit shift amount). -/
inductive ShiftImmOp | slli | srli | srai
  deriving DecidableEq, Repr

/-- The 32-bit immediate shifts (5-bit shift amount). -/
inductive ShiftImmWOp | slliw | srliw | sraiw
  deriving DecidableEq, Repr

/-- The 64-bit register-register operations. -/
inductive RegOp | add | sub | sll | slt | sltu | xor | srl | sra | or | and
  deriving DecidableEq, Repr

/-- The 32-bit register-register operations. -/
inductive RegWOp | addw | subw | sllw | srlw | sraw
  deriving DecidableEq, Repr

/-- The eight 64-bit multiplications and divisions of the M extension. -/
inductive MulDivOp | mul | mulh | mulhsu | mulhu | div | divu | rem | remu
  deriving DecidableEq, Repr

/-- The five 32-bit multiplications and divisions of the M extension. -/
inductive MulDivWOp | mulw | divw | divuw | remw | remuw
  deriving DecidableEq, Repr

/-- The 52 RV64I instructions, the 13 RV64M instructions and `jolt.success` (`0x0000305B`), with
the decoded operand widths of jolt-qed's `RiscvInstruction` and Sail's AST. The 13-bit branch and
21-bit JAL offsets include the implicit zero at bit 0. A store names `rs2` (the value) before
`rs1` (the base). The `.fence` constructor erases the encoded masks in this single-hart model. -/
inductive Instr
  | lui (rd : Reg) (imm : BitVec 20)
  | auipc (rd : Reg) (imm : BitVec 20)
  | jal (rd : Reg) (imm : BitVec 21)
  | jalr (rd rs1 : Reg) (imm : BitVec 12)
  | branch (op : BranchOp) (rs1 rs2 : Reg) (imm : BitVec 13)
  | load (op : LoadOp) (rd rs1 : Reg) (imm : BitVec 12)
  | store (op : StoreOp) (rs2 rs1 : Reg) (imm : BitVec 12)
  | opImm (op : ImmOp) (rd rs1 : Reg) (imm : BitVec 12)
  | shiftImm (op : ShiftImmOp) (rd rs1 : Reg) (shamt : BitVec 6)
  | addiw (rd rs1 : Reg) (imm : BitVec 12)
  | shiftImmW (op : ShiftImmWOp) (rd rs1 : Reg) (shamt : BitVec 5)
  | op (op : RegOp) (rd rs1 rs2 : Reg)
  | opW (op : RegWOp) (rd rs1 rs2 : Reg)
  | mulDiv (op : MulDivOp) (rd rs1 rs2 : Reg)
  | mulDivW (op : MulDivWOp) (rd rs1 rs2 : Reg)
  | fence
  | ecall
  | ebreak
  | success
  deriving DecidableEq, Repr

/-- Whether the instruction satisfies the terminal-successor condition. `EBREAK` (panic) and
`jolt.success` qualify, and `run` may repeat either halt for padding. -/
def Instr.isHalt : Instr → Bool
  | .ebreak | .success => true
  | _ => false

/-- Loads and stores, the instructions with a data access. -/
def Instr.isAccess : Instr → Bool
  | .load .. | .store .. => true
  | _ => false

/-- The stores `SB`, `SH`, `SW`, `SD`. -/
def Instr.isStore : Instr → Bool
  | .store .. => true
  | _ => false

/-- Subset `S1`: every RV64I instruction that neither shifts nor accesses memory, that is the
ALU instructions other than shifts, LUI, AUIPC, the jumps, the branches, FENCE, ECALL and the
halts. Theorems stated for `S1` carry the hypothesis `i.inS1 = true`. -/
def Instr.inS1 : Instr → Bool
  | .lui .. | .auipc .. | .jal .. | .jalr .. | .branch .. | .opImm .. | .addiw .. => true
  | .op o .. => !(o == .sll || o == .srl || o == .sra)
  | .opW o .. => o == .addw || o == .subw
  | .fence | .ecall | .ebreak | .success => true
  | .load .. | .store .. | .shiftImm .. | .shiftImmW .. | .mulDiv .. | .mulDivW .. => false

/-- Subset `S2`: the twelve shifts (immediate, register and W forms). Together with `S1`,
`Instr.isAccess` and `Instr.inM` this partitions `Instr`. -/
def Instr.inS2 : Instr → Bool
  | .shiftImm .. | .shiftImmW .. => true
  | .op o .. => o == .sll || o == .srl || o == .sra
  | .opW o .. => o == .sllw || o == .srlw || o == .sraw
  | _ => false

/-- Subset `M`: the thirteen instructions of the M extension. Rust's lowering first rejects an
M instruction under a configuration without M, then lowers it with destination `x0` to a `NOOP`
row with `Imm` zero and no mode, and otherwise to an `ADVICE` row whose `Mul` mode names the
opcode and whose `Imm` is the opcode's code
(`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row`). The lane relation does not
constrain the written value of an `ADVICE` row; the BitZ integer records
(`docs/book/src/protocol/bitz.md`) do. -/
def Instr.inM : Instr → Bool
  | .mulDiv .. | .mulDivW .. => true
  | _ => false

/-- Every instruction is in one of four classes: it is an RV64I instruction that neither shifts
nor accesses memory (`Instr.inS1`), one of the twelve shifts (`Instr.inS2`), a load or store
(`Instr.isAccess`), or an M instruction (`Instr.inM`). -/
theorem Instr.inS1_or_inS2_or_isAccess_or_inM (i : Instr) :
    i.inS1 = true ∨ i.inS2 = true ∨ i.isAccess = true ∨ i.inM = true := by
  cases i with
  | op o => cases o <;> simp [Instr.inS1, Instr.inS2]
  | opW o => cases o <;> simp [Instr.inS1, Instr.inS2]
  | _ => simp [Instr.inS1, Instr.inS2, Instr.isAccess, Instr.inM]

/-- Every RV64I instruction is in one of three classes: it neither shifts nor accesses memory
(`Instr.inS1`), it is one of the twelve shifts (`Instr.inS2`), or it is a load or store
(`Instr.isAccess`). -/
theorem Instr.inS1_or_inS2_or_isAccess (i : Instr) (hm : i.inM = false) :
    i.inS1 = true ∨ i.inS2 = true ∨ i.isAccess = true := by
  rcases i.inS1_or_inS2_or_isAccess_or_inM with h | h | h | h
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr h)
  · simp [h] at hm

/-- A machine state. `regs 0` is an ignored architectural slot. `State.read` returns zero for
`x0`, and `State.write` leaves the slot untouched. -/
structure State (K : Nat) where
  pc : Word
  regs : Reg → Word
  ram : Fin K → Word

variable {K : Nat}

/-- The architectural value of register `r`: zero for `x0`, the stored value otherwise. -/
def State.read (σ : State K) (r : Reg) : Word :=
  if r = 0 then 0 else σ.regs r

/-- Writes `v` to `r`; a write to `x0` is ignored. -/
def State.write (σ : State K) (r : Reg) (v : Word) : State K :=
  if r = 0 then σ else { σ with regs := fun r' => if r' = r then v else σ.regs r' }

/-- The RAM window: $K$ consecutive doublewords at addresses
$[\mathrm{lowestAddress}, \mathrm{lowestAddress} + 8K)$, and the rule for whether a load or
store may be misaligned. The base and extent conditions are the checks of Rust's `Layout::new`.
`crates/binary-jolt-arith/src/layout.rs::check_domain` -/
structure Window (K : Nat) where
  /-- The address of the first byte of RAM. -/
  lowestAddress : Word
  /-- The first doubleword starts at a multiple of 8. -/
  aligned : lowestAddress.toNat % 8 = 0
  /-- The last byte of RAM lies below $2^{64}$, so RAM does not wrap around the address space. -/
  fits : lowestAddress.toNat + 8 * K ≤ 2 ^ 64
  /-- Whether loads and stores may be misaligned. When `false`, an access of $n$ bytes must start
  at a multiple of $n$. When `true`, as the RISC-V extension Zicclsm requires, it may start at any
  byte and may span two consecutive doublewords. Rust keeps this switch next to the RAM bounds.
  `crates/binary-jolt-tracer/src/source_trace/memory.rs::RamAccessBounds` -/
  zicclsm : Bool

/-- `w.locate address width` places an access of `width` bytes at `address`: it returns the
doubleword index and the byte offset (below 8) of the access's first byte. It returns `none`
when the access is empty, when some byte lies outside the window, or when `w.zicclsm` is false
and `address` is not a multiple of `width`. With `w.zicclsm` true, byte offset plus width may
exceed 8: the access then continues into the next doubleword, which the window bound keeps
inside RAM. `locate_spec` restates the result arithmetically.
`crates/binary-jolt-tracer/src/source_trace/memory.rs::RamAccessBounds` -/
def Window.locate (w : Window K) (address : Word) (width : Nat) : Option (Fin K × Nat) :=
  let offset := (address - w.lowestAddress).toNat
  if hBounds : offset + width ≤ 8 * K ∧ 0 < width ∧
      (w.zicclsm = true ∨ address.toNat % width = 0) then
    some (⟨offset / 8, by omega⟩, offset % 8)
  else none

/-- RAM doubleword `index + 1`, or zero when `index` is the last doubleword. The zero is never
read: `Window.locate` lets an access continue past doubleword `index` only when
doubleword `index + 1` exists. -/
def State.nextWord (state : State K) (index : Fin K) : Word :=
  if hNext : index.val + 1 < K then state.ram ⟨index.val + 1, hNext⟩ else 0

/-- The 128-bit little-endian value of RAM doublewords `index` and `index + 1`: doubleword
`index` in bits 0 to 63 and `State.nextWord` in bits 64 to 127. Byte $j$ of the pair is the
RAM byte $j$ positions after the first byte of doubleword `index`. -/
def State.pairAt (state : State K) (index : Fin K) : BitVec 128 :=
  state.nextWord index ++ state.ram index

/-- Reading a byte of either doubleword is equivalent to reading its position in the pair. -/
theorem pair_half_byte (pair : BitVec 128) (byte : Nat) (hByte : byte < 8) :
    (pair.setWidth 64 >>> (8 * byte)).setWidth 8 = (pair >>> (8 * byte)).setWidth 8 ∧
    (pair.extractLsb' 64 64 >>> (8 * byte)).setWidth 8 =
      (pair >>> (8 * (8 + byte))).setWidth 8 := by
  have low (x : BitVec 128) :
      (x.setWidth 64 >>> (8 * byte)).setWidth 8 = (x >>> (8 * byte)).setWidth 8 := by
    rw [BitVec.setWidth_ushiftRight_eq_extractLsb, BitVec.extractLsb'_setWidth_of_le (by omega),
      BitVec.setWidth_ushiftRight_eq_extractLsb]
  refine ⟨low pair, ?_⟩
  rw [← BitVec.setWidth_ushiftRight_eq_extractLsb, low, ← BitVec.shiftRight_add, Nat.mul_add]

/-- The low eight bytes of a RAM pair come from its first doubleword. -/
theorem State.pairAt_low_byte (σ : State K) (first : Fin K) (byte : Nat) (hByte : byte < 8) :
    (σ.pairAt first >>> (8 * byte)).setWidth 8 = (σ.ram first >>> (8 * byte)).setWidth 8 := by
  rw [← (pair_half_byte _ byte hByte).1, State.pairAt, BitVec.setWidth_append,
    dite_eq_left (by decide), BitVec.setWidth_eq]

/-- When the next doubleword exists, it supplies the high eight bytes of the RAM pair. -/
theorem State.pairAt_high_byte (σ : State K) (first next : Fin K)
    (hNext : next.val = first.val + 1) (byte : Nat) (hByte : byte < 8) :
    (σ.pairAt first >>> (8 * (8 + byte))).setWidth 8 = (σ.ram next >>> (8 * byte)).setWidth 8 := by
  have hNextWord : σ.nextWord first = σ.ram next := by
    rw [State.nextWord, dite_eq_left (by omega)]
    exact congrArg σ.ram (Fin.ext hNext.symm)
  rw [← (pair_half_byte _ byte hByte).2, State.pairAt, BitVec.extractLsb'_append_eq_left, hNextWord]

/-- The value a load of `width` bytes reads before sign or zero extension. Its low `width`
bytes are the RAM bytes starting at byte `offset` of doubleword `index`, least significant
byte first. When `offset + width ≤ 8` they all lie in doubleword `index`. Otherwise they continue
into doubleword `index + 1`. The higher bytes hold leftover RAM bytes, which `LoadOp.extend`
discards.
`crates/binary-jolt-tracer/src/source_trace/ram.rs::AccessWidth::extract` -/
def State.loadAt (state : State K) (index : Fin K) (offset width : Nat) : Word :=
  if offset + width ≤ 8 then state.ram index >>> (8 * offset)
  else (state.pairAt index >>> (8 * offset)).setWidth 64

/-- Within the requested width, a load reads consecutive bytes of the RAM pair. -/
theorem State.loadAt_byte (σ : State K) (index : Fin K) (offset width position : Nat)
    (hWidth : width ≤ 8) (hPosition : position < width) :
    (σ.loadAt index offset width >>> (8 * position)).setWidth 8 =
      (σ.pairAt index >>> (8 * (offset + position))).setWidth 8 := by
  unfold State.loadAt
  split
  · rw [σ.pairAt_low_byte index _ (by omega), Nat.mul_add, BitVec.shiftRight_add]
  · rw [(pair_half_byte _ position (by omega)).1, Nat.mul_add, BitVec.shiftRight_add]

/-- The 128-bit pair of doublewords `oldPair` (laid out as in `State.pairAt`) after a store of
the low `width` bytes of `source` at byte `offset`: byte $j$ of `source` replaces byte
$\mathrm{offset} + j$ of the pair for $j < \mathrm{width}$, and every other byte keeps its old value. The
machine uses it for a store that spans two doublewords. The result's low and high halves are
the two new doublewords.
`crates/binary-jolt-tracer/src/source_trace/ram.rs::AccessWidth::store_records` -/
def storePair (oldPair : BitVec 128) (source : Word) (width offset : Nat) : BitVec 128 :=
  let mask := BitVec.allOnes 128 >>> (128 - 8 * width)
  (oldPair &&& ~~~(mask <<< (8 * offset))) ||| ((source.setWidth 128 &&& mask) <<< (8 * offset))

/-- The access width in bytes. -/
def LoadOp.width : LoadOp → Nat
  | .lb | .lbu => 1
  | .lh | .lhu => 2
  | .lw | .lwu => 4
  | .ld => 8

/-- The access width in bytes. -/
def StoreOp.width : StoreOp → Nat
  | .sb => 1
  | .sh => 2
  | .sw => 4
  | .sd => 8

/-- The loaded value, from the doubleword shifted so that the access starts at bit 0. -/
def LoadOp.extend : LoadOp → Word → Word
  | .lb, x => (x.setWidth 8).signExtend 64
  | .lh, x => (x.setWidth 16).signExtend 64
  | .lw, x => (x.setWidth 32).signExtend 64
  | .ld, x => x
  | .lbu, x => (x.setWidth 8).setWidth 64
  | .lhu, x => (x.setWidth 16).setWidth 64
  | .lwu, x => (x.setWidth 32).setWidth 64

/-- The doubleword `old` after storing the low `width` bytes of `v` at byte offset `off`, for
`1 ≤ width ≤ 8` and `off + width ≤ 8`. -/
def storeBytes (old v : Word) (width off : Nat) : Word :=
  let mask := BitVec.allOnes 64 >>> (64 - 8 * width)
  (old &&& ~~~(mask <<< (8 * off))) ||| ((v &&& mask) <<< (8 * off))

/-- A masked store replaces each byte inside the store with the corresponding source
byte and preserves every other byte. Both the mask and the observed byte fit in `n` bits. -/
theorem masked_store_byte {n : Nat} (old : BitVec n) (source : Word)
    (offset width position : Nat) (hWidth : 8 * width ≤ n) (hPosition : 8 * position + 8 ≤ n) :
    let mask := BitVec.allOnes n >>> (n - 8 * width)
    let updated := (old &&& ~~~(mask <<< (8 * offset))) |||
      ((source.setWidth n &&& mask) <<< (8 * offset))
    (updated >>> (8 * position)).setWidth 8 =
      if offset ≤ position ∧ position < offset + width then
        (source.setWidth (8 * width)).extractLsb' (8 * (position - offset)) 8
      else (old >>> (8 * position)).setWidth 8 := by
  dsimp only
  apply BitVec.eq_of_getLsbD_eq
  intro bit hBit
  have hInside : 8 * position + bit < n := by omega
  split <;> simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight,
    BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_allOnes, BitVec.getLsbD_extractLsb', hBit, hInside, decide_true, Bool.true_and]
  · simp [show ¬ 8 * position + bit < 8 * offset by omega,
      show 8 * position + bit - 8 * offset = 8 * (position - offset) + bit by omega,
      show n - 8 * width + (8 * (position - offset) + bit) < n by omega,
      show 8 * (position - offset) + bit < n by omega,
      show 8 * (position - offset) + bit < 8 * width by omega]
  · by_cases hEarlier : 8 * position + bit < 8 * offset
    · simp [hEarlier]
    · simp [hEarlier,
        show ¬ n - 8 * width + (8 * position + bit - 8 * offset) < n by omega]

/-- `1` for `true`, `0` for `false`: the result of `SLT`-style comparisons. -/
def ofBool (b : Bool) : Word := if b then 1#64 else 0#64

/-- `sext(imm)`. -/
def sext {n : Nat} (imm : BitVec n) : Word := imm.signExtend 64

/-- The upper immediate of LUI and AUIPC: `sext(imm << 12)`. -/
def upper (imm : BitVec 20) : Word := (imm ++ 0#12).signExtend 64

/-- The low 32 bits, sign-extended: the result rule of the W instructions. -/
def word32 (x : Word) : Word := (x.setWidth 32).signExtend 64

/-- Whether the branch is taken; `blt`/`bge` compare signed, `bltu`/`bgeu` unsigned. -/
def BranchOp.taken : BranchOp → Word → Word → Bool
  | .beq, a, b => a == b
  | .bne, a, b => a != b
  | .blt, a, b => a.slt b
  | .bge, a, b => !a.slt b
  | .bltu, a, b => a.ult b
  | .bgeu, a, b => !a.ult b

/-- The operation on `rs1` and the already sign-extended immediate; `sltiu` compares
unsigned against that sign-extended value. -/
def ImmOp.eval : ImmOp → Word → Word → Word
  | .addi, a, b => a + b
  | .slti, a, b => ofBool (a.slt b)
  | .sltiu, a, b => ofBool (a.ult b)
  | .xori, a, b => a ^^^ b
  | .ori, a, b => a ||| b
  | .andi, a, b => a &&& b

/-- The shift of `a` by `s`; `exec` passes `s < 64` (the 6-bit `shamt`). -/
def ShiftImmOp.eval : ShiftImmOp → Word → Nat → Word
  | .slli, a, s => a <<< s
  | .srli, a, s => a >>> s
  | .srai, a, s => a.sshiftRight s

/-- The shift of the low 32 bits of `a` by `s`, sign-extended; `exec` passes `s < 32`. -/
def ShiftImmWOp.eval : ShiftImmWOp → Word → Nat → Word
  | .slliw, a, s => ((a.setWidth 32) <<< s).signExtend 64
  | .srliw, a, s => ((a.setWidth 32) >>> s).signExtend 64
  | .sraiw, a, s => ((a.setWidth 32).sshiftRight s).signExtend 64

/-- Register-register operations; shifts use the low 6 bits of `b`. -/
def RegOp.eval : RegOp → Word → Word → Word
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .sll, a, b => a <<< (b.setWidth 6).toNat
  | .slt, a, b => ofBool (a.slt b)
  | .sltu, a, b => ofBool (a.ult b)
  | .xor, a, b => a ^^^ b
  | .srl, a, b => a >>> (b.setWidth 6).toNat
  | .sra, a, b => a.sshiftRight (b.setWidth 6).toNat
  | .or, a, b => a ||| b
  | .and, a, b => a &&& b

/-- The W forms; shifts use the low 5 bits of `b` and act on the low 32 bits of `a`. -/
def RegWOp.eval : RegWOp → Word → Word → Word
  | .addw, a, b => word32 (a + b)
  | .subw, a, b => word32 (a - b)
  | .sllw, a, b => ((a.setWidth 32) <<< (b.setWidth 5).toNat).signExtend 64
  | .srlw, a, b => ((a.setWidth 32) >>> (b.setWidth 5).toNat).signExtend 64
  | .sraw, a, b => ((a.setWidth 32).sshiftRight (b.setWidth 5).toNat).signExtend 64

/-- The high doubleword of a 128-bit product. -/
def high (x : BitVec 128) : Word := x.extractLsb' 64 64

/-- The M operations on `rs1 = a` and `rs2 = b`, as the M chapter of the unprivileged ISA manual
defines them. `MULH`, `MULHSU` and `MULHU` return the high doubleword of the 128-bit product of
the operands, each extended by its signedness. Division rounds toward zero. Division by zero
returns all ones for `DIV` and `DIVU` and the dividend for `REM` and `REMU`. The signed overflow
`DIV` of the most negative value by `-1` returns the dividend, and `REM` returns zero; `BitVec.sdiv`
and `BitVec.srem` already give these, and `BitVec.srem` and `BitVec.umod` return the dividend on a
zero divisor. -/
def MulDivOp.eval : MulDivOp → Word → Word → Word
  | .mul, a, b => a * b
  | .mulh, a, b => high (a.signExtend 128 * b.signExtend 128)
  | .mulhsu, a, b => high (a.signExtend 128 * b.setWidth 128)
  | .mulhu, a, b => high (a.setWidth 128 * b.setWidth 128)
  | .div, a, b => if b = 0 then BitVec.allOnes 64 else a.sdiv b
  | .divu, a, b => if b = 0 then BitVec.allOnes 64 else a.udiv b
  | .rem, a, b => a.srem b
  | .remu, a, b => a.umod b

/-- The W forms act on the low 32 bits of `a` and `b` and sign-extend the 32-bit result, with
the 32-bit versions of the division-by-zero and overflow rules of `MulDivOp.eval`. Even
`DIVUW` and `REMUW` sign-extend their unsigned 32-bit result. -/
def MulDivWOp.eval : MulDivWOp → Word → Word → Word
  | .mulw, a, b => (a.setWidth 32 * b.setWidth 32).signExtend 64
  | .divw, a, b =>
      (if b.setWidth 32 = 0 then BitVec.allOnes 32
       else (a.setWidth 32).sdiv (b.setWidth 32)).signExtend 64
  | .divuw, a, b =>
      (if b.setWidth 32 = 0 then BitVec.allOnes 32
       else (a.setWidth 32).udiv (b.setWidth 32)).signExtend 64
  | .remw, a, b => ((a.setWidth 32).srem (b.setWidth 32)).signExtend 64
  | .remuw, a, b => ((a.setWidth 32).umod (b.setWidth 32)).signExtend 64

/-- Write `v` to `rd` and continue at `pc + 4`. -/
def State.next (σ : State K) (rd : Reg) (v : Word) : State K :=
  { σ.write rd v with pc := σ.pc + 4 }

/-- One instruction, without the successor check. Every source register is read before the
destination is written. The result is `none` exactly when `Window.locate` rejects a data
access: a byte lies outside RAM, or the window requires alignment and the access is
misaligned. A load or store that spans two doublewords reads or writes both at once. -/
def exec (w : Window K) : Instr → State K → Option (State K)
  | .lui rd imm, σ => some (σ.next rd (upper imm))
  | .auipc rd imm, σ => some (σ.next rd (σ.pc + upper imm))
  | .jal rd imm, σ => some { σ.write rd (σ.pc + 4) with pc := σ.pc + sext imm }
  | .jalr rd rs1 imm, σ =>
      some { σ.write rd (σ.pc + 4) with pc := (σ.read rs1 + sext imm) &&& ~~~1#64 }
  | .branch op rs1 rs2 imm, σ =>
      some { σ with pc := if op.taken (σ.read rs1) (σ.read rs2) then σ.pc + sext imm
                          else σ.pc + 4 }
  | .load op rd rs1 imm, σ => do
      let (idx, off) ← w.locate (σ.read rs1 + sext imm) op.width
      some (σ.next rd (op.extend (σ.loadAt idx off op.width)))
  | .store op rs2 rs1 imm, σ => do
      let (idx, off) ← w.locate (σ.read rs1 + sext imm) op.width
      if off + op.width ≤ 8 then
        let updated := storeBytes (σ.ram idx) (σ.read rs2) op.width off
        some { σ with pc := σ.pc + 4, ram := fun index => if index = idx then updated else σ.ram index }
      else
        let updated := storePair (σ.pairAt idx) (σ.read rs2) op.width off
        some { σ with pc := σ.pc + 4, ram := fun index =>
          if index = idx then updated.setWidth 64
          else if index.val = idx.val + 1 then updated.extractLsb' 64 64 else σ.ram index }
  | .opImm op rd rs1 imm, σ => some (σ.next rd (op.eval (σ.read rs1) (sext imm)))
  | .shiftImm op rd rs1 shamt, σ => some (σ.next rd (op.eval (σ.read rs1) shamt.toNat))
  | .addiw rd rs1 imm, σ => some (σ.next rd (word32 (σ.read rs1 + sext imm)))
  | .shiftImmW op rd rs1 shamt, σ => some (σ.next rd (op.eval (σ.read rs1) shamt.toNat))
  | .op op rd rs1 rs2, σ => some (σ.next rd (op.eval (σ.read rs1) (σ.read rs2)))
  | .opW op rd rs1 rs2, σ => some (σ.next rd (op.eval (σ.read rs1) (σ.read rs2)))
  | .mulDiv op rd rs1 rs2, σ => some (σ.next rd (op.eval (σ.read rs1) (σ.read rs2)))
  | .mulDivW op rd rs1 rs2, σ => some (σ.next rd (op.eval (σ.read rs1) (σ.read rs2)))
  | .fence, σ => some { σ with pc := σ.pc + 4 }
  | .ecall, σ => some σ
  | .ebreak, σ => some σ
  | .success, σ => some σ

/-- The public program: the instruction listed at each PC, if any. -/
abbrev Program := Word → Option Instr

/-- Every listed PC is a multiple of 4, and bit 0 of every listed branch and JAL offset is
zero. These are the PC alignment and PC-relative offset encoding checks of `preprocess`. -/
def Program.Aligned (prog : Program) : Prop :=
  ∀ pc i, prog pc = some i → pc.toNat % 4 = 0 ∧
    match i with
    | .branch _ _ _ imm => imm.getLsbD 0 = false
    | .jal _ imm => imm.getLsbD 0 = false
    | _ => True

/-- The program lists an M instruction only when the configuration has the M extension, whose
flag is `m` (`Configuration.m`). Rust's lowering rejects an M instruction under a configuration
without M (`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::admit`), so the program of
such a configuration, masks 0, 2, 4 and 6 among those with `ap` false, satisfies
`prog.Admits false`. Every program satisfies `prog.Admits true`. -/
def Program.Admits (prog : Program) (m : Bool) : Prop :=
  ∀ pc i, prog pc = some i → i.inM = true → m = true

/-- A program of a configuration without M lists no M instruction. -/
theorem Program.Admits.inM_eq_false {prog : Program} (h : prog.Admits false) {pc : Word}
    {i : Instr} (hi : prog pc = some i) : i.inM = false := by
  cases hm : i.inM
  · rfl
  · exact absurd (h pc i hi hm) Bool.false_ne_true

/-- One cycle. Fetch and execute the instruction at the current PC. Both the current and
successor PCs must be multiples of 4 and must fetch instructions.

Calling `step` alone can execute an unencodable instruction, such as an untaken branch with
an odd offset. Program admission rejects odd branch and JAL offsets through `Program.Aligned`.
Correspondence with decoded execution requires `Program.Aligned` or hypotheses that imply it. -/
def step (prog : Program) (w : Window K) (σ : State K) : Option (State K) :=
  if σ.pc.toNat % 4 = 0 then do
    let i ← prog σ.pc
    let σ' ← exec w i σ
    if σ'.pc.toNat % 4 = 0 ∧ (prog σ'.pc).isSome then some σ' else none
  else none

/-- A step succeeds exactly when it fetches at an aligned PC, executes successfully, and
lands at an aligned PC with a listed instruction. -/
theorem step_eq_some_iff (prog : Program) (w : Window K) (σ σ' : State K) :
    step prog w σ = some σ' ↔ σ.pc.toNat % 4 = 0 ∧
      ∃ i, prog σ.pc = some i ∧ exec w i σ = some σ' ∧
        σ'.pc.toNat % 4 = 0 ∧ (prog σ'.pc).isSome := by
  by_cases hpc : σ.pc.toNat % 4 = 0
  · simp only [step, ite_eq_left hpc, Option.bind_eq_bind, Option.bind_eq_some_iff]
    constructor
    · rintro ⟨i, hi, s, hs, h⟩
      split at h
      · rename_i hnext
        cases h
        exact ⟨hpc, i, hi, hs, hnext⟩
      · simp at h
    · rintro ⟨_, i, hi, he, hnext⟩
      exact ⟨i, hi, σ', he, ite_eq_left hnext⟩
  · simp [step, hpc]

/-- Execute exactly the requested number of cycles. A halt can repeat on padding cycles.
`run 0` returns the initial state without validating its PC. The Rust test interpreter checks
the final PC even at zero cycles. The module note gives the assumptions of the RV64I comparison
by inspection and the scope of the separate trace tests. -/
def run (prog : Program) (w : Window K) : Nat → State K → Option (State K)
  | 0, σ => some σ
  | n + 1, σ => step prog w σ >>= run prog w n

/-- The state is at a halt if its PC is a multiple of 4 and fetches `EBREAK` or `jolt.success`. -/
def Halted (prog : Program) (σ : State K) : Prop :=
  σ.pc.toNat % 4 = 0 ∧ ∃ i, prog σ.pc = some i ∧ i.isHalt = true

/-- Reading `x0` returns zero for every backing value. -/
@[simp] theorem read_zero (σ : State K) : σ.read 0 = 0 := by simp [State.read]

/-- Writing `x0` leaves the entire state unchanged. -/
@[simp] theorem write_zero (σ : State K) (v : Word) : σ.write 0 v = σ := by
  simp [State.write]

/-- A register write changes only reads of its nonzero destination. -/
theorem read_write (σ : State K) (r s : Reg) (v : Word) :
    (σ.write r v).read s = if s = 0 then 0 else if s = r then v else σ.read s := by
  unfold State.write State.read
  by_cases hr : r = 0 <;> by_cases hs : s = 0 <;> by_cases hsr : s = r <;> simp_all

/-- A register write preserves RAM. -/
@[simp] theorem write_ram (σ : State K) (r : Reg) (v : Word) : (σ.write r v).ram = σ.ram := by
  unfold State.write; split <;> rfl

/-- A register write preserves the PC. -/
@[simp] theorem write_pc (σ : State K) (r : Reg) (v : Word) : (σ.write r v).pc = σ.pc := by
  unfold State.write; split <;> rfl

/-- Only loads and stores can fail to execute. -/
theorem exec_isSome_of_not_access (w : Window K) (i : Instr) (σ : State K)
    (hi : i.isAccess = false) : (exec w i σ).isSome := by
  cases i <;> simp_all [exec, Instr.isAccess]

/-- Only stores change RAM. -/
theorem exec_ram_of_not_store (w : Window K) (i : Instr) (σ σ' : State K)
    (hi : i.isStore = false) (h : exec w i σ = some σ') : σ'.ram = σ.ram := by
  cases i with
  | store => simp [Instr.isStore] at hi
  | load op rd rs1 imm =>
    simp only [exec, Option.bind_eq_bind] at h
    cases hl : w.locate (σ.read rs1 + sext imm) op.width with
    | none => simp [hl] at h
    | some p =>
      obtain ⟨idx, off⟩ := p
      simp only [hl, Option.bind_some, Option.some.injEq] at h
      subst h; simp [State.next]
  | _ => simp only [exec, Option.some.injEq] at h; subst h; simp [State.next]

/-- `ECALL` leaves the state unchanged. -/
theorem exec_ecall (w : Window K) (σ : State K) : exec w .ecall σ = some σ := rfl
/-- `EBREAK` leaves the state unchanged. -/
theorem exec_ebreak (w : Window K) (σ : State K) : exec w .ebreak σ = some σ := rfl
/-- `jolt.success` leaves the state unchanged. -/
theorem exec_success (w : Window K) (σ : State K) : exec w .success σ = some σ := rfl

/-- What `Window.locate` computes, for an access of 1, 2, 4 or 8 bytes: it returns doubleword
`index` and byte offset `offset` exactly when byte `offset` of doubleword `index` is at
`address` with `offset < 8`, all `width` bytes lie in the window, and either the window allows
misaligned accesses or `address` is a multiple of `width`. The width premise excludes the
empty access, which `locate` rejects although the right-hand side can hold for it. -/
theorem locate_spec (w : Window K) (address : Word) (width : Nat) (index : Fin K) (offset : Nat)
    (hWidth : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8) :
    w.locate address width = some (index, offset) ↔
      w.lowestAddress.toNat + 8 * index.val + offset = address.toNat ∧ offset < 8 ∧
        8 * index.val + offset + width ≤ 8 * K ∧ (w.zicclsm = true ∨ address.toNat % width = 0) := by
  constructor
  · intro h
    dsimp only [Window.locate] at h
    split at h
    · rename_i hc
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      have hsub := BitVec.toNat_sub address w.lowestAddress
      have ha := address.isLt
      have hl := w.lowestAddress.isLt
      have hfit := w.fits
      simp only [Nat.reducePow] at *
      exact ⟨by omega, by omega, by omega, hc.2.2⟩
    · simp at h
  · rintro ⟨ha, hoff, hBounds, halign⟩
    have hle : w.lowestAddress ≤ address := BitVec.le_def.mpr (by omega)
    have hsub : (address - w.lowestAddress).toNat = 8 * index.val + offset := by
      rw [BitVec.toNat_sub_of_le hle]
      omega
    have hidx := index.isLt
    have hc : 8 * index.val + offset + width ≤ 8 * K ∧ 0 < width ∧ (w.zicclsm = true ∨ address.toNat % width = 0) :=
      ⟨by omega, by omega, halign⟩
    simp only [Window.locate, hsub, dite_eq_left hc, Option.some.injEq, Prod.mk.injEq]
    refine ⟨Fin.ext ?_, by omega⟩
    change (8 * index.val + offset) / 8 = index.val
    omega

/-- An aligned access of a supported width fits in its starting doubleword. -/
theorem aligned_access_contained {off width : Nat} (hOff : off < 8)
    (hWidth : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8)
    (hAligned : off % width = 0) : off + width ≤ 8 := by
  rcases hWidth with rfl | rfl | rfl | rfl <;> omega

/-- In a window that requires alignment (`zicclsm` is false), an access of 1, 2, 4 or 8 bytes
that `Window.locate` accepts starts at a multiple of its width and lies in one doubleword:
its byte offset plus its width is at most 8. The RV64I completeness proofs use this form. It
holds because the window base is a multiple of 8 and each of these widths divides 8. -/
def LocateContained : Prop :=
  ∀ {wordCount : Nat} (window : Window wordCount) (address : Word) (width : Nat)
    (index : Fin wordCount) (offset : Nat), (width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8) →
    window.zicclsm = false → window.locate address width = some (index, offset) →
    offset + width ≤ 8 ∧ address.toNat % width = 0

/-- In a window that requires alignment, an accepted access of 1, 2, 4 or 8 bytes is aligned
and lies in one doubleword. -/
theorem locate_contained : LocateContained := by
  intro wordCount window address width index offset hWidth hRequiresAlignment hLocated
  obtain ⟨hAddress, hOffset, _, hAlignment⟩ :=
    (locate_spec window address width index offset hWidth).mp hLocated
  have hBase := window.aligned
  simp only [hRequiresAlignment, Bool.false_eq_true, false_or] at hAlignment
  rcases hWidth with rfl | rfl | rfl | rfl <;> omega

/-! ## Examples, checked against the ISA manual by hand -/

section Examples

/-- A two-doubleword window `[0x1000, 0x1010)`. -/
private def exampleWindow : Window 2 := ⟨0x1000#64, by decide, by decide, false⟩

private def exampleState : State 2 :=
  { pc := 0x100#64, regs := fun r => if r = 1 then 0x1000#64 else if r = 2 then 0x80#64 else 0,
    ram := fun j => if j.val = 0 then 0x8877665544332211#64 else 0xfedcba9876543210#64 }

/-- The architectural value of `r` after executing `i` from `exampleState`. -/
private def regAfter (i : Instr) (r : Reg) : Option Word :=
  (exec exampleWindow i exampleState).map (·.read r)

-- keep: (c) addi x3, x0, -1 gives all ones.
#guard regAfter (.opImm .addi 3 0 0xfff#12) 3 == some (BitVec.allOnes 64)
-- keep: (a) an instruction writing x0 preserves its backing slot.
#guard
  let σ := { exampleState with
    regs := fun r => if r = 0 then 0xdeadbeef#64 else exampleState.regs r }
  ((exec exampleWindow (.opImm .addi 0 0 5#12) σ).map (·.regs 0)) == some 0xdeadbeef#64
-- keep: (c) lui x3, 0x80000 gives sext(0x80000000).
#guard regAfter (.lui 3 0x80000#20) 3 == some 0xffffffff80000000#64
-- keep: (c) auipc x3, 1 gives pc + 0x1000.
#guard regAfter (.auipc 3 1#20) 3 == some 0x1100#64
-- keep: (c) lb sign-extends byte 7 of doubleword 0 (0x88).
#guard regAfter (.load .lb 3 1 7#12) 3 == some 0xffffffffffffff88#64
-- keep: (c) lbu zero-extends byte 7 of doubleword 0 (0x88).
#guard regAfter (.load .lbu 3 1 7#12) 3 == some 0x88#64
-- keep: (c) lw sign-extends the upper word of doubleword 0.
#guard regAfter (.load .lw 3 1 4#12) 3 == some 0xffffffff88776655#64
-- keep: (c) lwu zero-extends the upper word of doubleword 0.
#guard regAfter (.load .lwu 3 1 4#12) 3 == some 0x88776655#64
-- keep: (c) ld of doubleword 1.
#guard regAfter (.load .ld 3 1 8#12) 3 == some 0xfedcba9876543210#64
-- keep: (e) a misaligned halfword access has no successor.
#guard (exec exampleWindow (.load .lh 3 1 1#12) exampleState).isNone
-- keep: (c) A misaligned LW can read four bytes of one doubleword.
#guard (exec { exampleWindow with zicclsm := true } (.load .lw 3 1 2#12) exampleState).map
  (·.read 3) == some 0x66554433#64
-- keep: (c) LD reads three bytes of the first word and five of the second.
#guard (exec { exampleWindow with zicclsm := true } (.load .ld 3 1 5#12) exampleState).map
  (·.read 3) == some 0x9876543210887766#64
-- keep: (c) SH replaces the last byte of the first word and the first byte of the second.
#guard (exec { exampleWindow with zicclsm := true } (.store .sh 2 1 7#12) exampleState).map
  (fun state => (state.ram 0, state.ram 1)) == some (0x8077665544332211#64, 0xfedcba9876543200#64)

private def straddleWindow : Window 2 := { exampleWindow with zicclsm := true }

-- A Python script computed the expected values from a little-endian byte array. For stores
-- it replaced the destination slice with the low source bytes before calling int.from_bytes.
-- keep: (c) The first three bytes of this LD come from doubleword zero.
#guard straddleWindow.locate 0x1005#64 8 == some (0, 5)
-- keep: (c) Reading bytes 5 through 12 crosses into the second doubleword.
#guard exampleState.loadAt 0 5 8 == 0x9876543210887766#64
-- keep: (c) SH writes 80 00 across the boundary without disturbing the other bytes.
#guard storePair (exampleState.pairAt 0) (exampleState.read 2) 2 7 ==
  0xfedcba98765432008077665544332211#128

-- keep: (c) An eight-byte access can start on the last byte of the penultimate word.
#guard straddleWindow.locate 0x1007#64 8 == some (0, 7)
-- keep: (e) The same offset in the last word leaves seven bytes outside the window.
#guard (straddleWindow.locate 0x100f#64 8).isNone
-- keep: (c) LD to x0 retires when both words exist.
#guard (exec straddleWindow (.load .ld 0 1 7#12) exampleState).isSome
-- keep: (e) Discarding the result of LD does not bypass the window check.
#guard (exec straddleWindow (.load .ld 0 1 15#12) exampleState).isNone
-- keep: (c) SD replaces byte 7 and the next seven bytes.
#guard (exec straddleWindow (.store .sd 2 1 7#12) exampleState).map
  (fun state => (state.ram 0, state.ram 1)) == some (0x8077665544332211#64, 0xfe00000000000000#64)
-- keep: (e) SD cannot write just the first byte when the next word is missing.
#guard (exec straddleWindow (.store .sd 2 1 15#12) exampleState).isNone

-- Bytes 7 and 8 are 88 80. Reading this slice as signed or unsigned gives -32632 or 32904.
private def signState : State 2 :=
  { exampleState with ram := fun j => if j.val = 0 then exampleState.ram j else 0x80#64 }

-- keep: (c) LH extends the sign bit from the second doubleword.
#guard (exec straddleWindow (.load .lh 3 1 7#12) signState).map (·.read 3) == some 0xffffffffffff8088#64
-- keep: (c) LHU preserves the same halfword and clears the upper bits.
#guard (exec straddleWindow (.load .lhu 3 1 7#12) signState).map (·.read 3) == some 0x8088#64

-- keep: (e) a doubleword access past the end of RAM has no successor.
#guard (exec exampleWindow (.load .ld 3 1 16#12) exampleState).isNone
-- keep: (e) a byte access below the start of RAM has no successor.
#guard (exec exampleWindow (.load .lb 3 1 0xfff#12) exampleState).isNone
-- keep: (c) sh of x2 (0x80) at offset 2 of doubleword 0 replaces bytes 2 and 3.
#guard ((exec exampleWindow (.store .sh 2 1 2#12) exampleState).map (·.ram 0)) ==
  some 0x8877665500802211#64
-- keep: (c) srai fills the high bits with the sign bit.
#guard ((exec exampleWindow (.shiftImm .srai 3 4 4#6)
    (exampleState.write 4 0x8000000000000000#64)).map (·.read 3)) == some 0xf800000000000000#64
-- keep: (c) srli fills the high bits with zeroes.
#guard ((exec exampleWindow (.shiftImm .srli 3 4 4#6)
    (exampleState.write 4 0x8000000000000000#64)).map (·.read 3)) == some 0x0800000000000000#64
-- keep: (c) sraiw replicates bit 31 before sign-extending the result.
#guard (ShiftImmWOp.eval .sraiw 0x0000000080000000#64 4) == 0xfffffffff8000000#64
-- keep: (c) srliw shifts zeroes into the low 32-bit word.
#guard (ShiftImmWOp.eval .srliw 0x0000000080000000#64 4) == 0x0000000008000000#64
-- keep: (c) slt compares all ones as negative one.
#guard RegOp.eval .slt (BitVec.allOnes 64) 1#64 == 1#64
-- keep: (c) sltu compares all ones as the largest unsigned word.
#guard RegOp.eval .sltu (BitVec.allOnes 64) 1#64 == 0#64
-- keep: (c) addw wraps to 32 bits and sign-extends.
#guard RegWOp.eval .addw 0x7fffffff#64 1#64 == 0xffffffff80000000#64
-- keep: (c) division by zero returns all ones for DIV and DIVU.
#guard (MulDivOp.eval .div 7#64 0#64, MulDivOp.eval .divu 7#64 0#64) ==
  (BitVec.allOnes 64, BitVec.allOnes 64)
-- keep: (c) remainder by zero returns the dividend for REM and REMU.
#guard (MulDivOp.eval .rem 7#64 0#64, MulDivOp.eval .remu 7#64 0#64) == (7#64, 7#64)
-- keep: (c) the signed overflow -2^63 / -1 gives quotient -2^63 and remainder zero.
#guard (MulDivOp.eval .div 0x8000000000000000#64 (BitVec.allOnes 64),
    MulDivOp.eval .rem 0x8000000000000000#64 (BitVec.allOnes 64)) == (0x8000000000000000#64, 0#64)
-- keep: (c) signed division rounds -7 / 2 toward zero: quotient -3, remainder -1.
#guard (MulDivOp.eval .div (-7#64) 2#64, MulDivOp.eval .rem (-7#64) 2#64) == (-3#64, -1#64)
-- keep: (c) the high products of all ones read it as -1 or 2^64 - 1 by signedness.
#guard (MulDivOp.eval .mulh (BitVec.allOnes 64) (BitVec.allOnes 64),
    MulDivOp.eval .mulhsu (BitVec.allOnes 64) (BitVec.allOnes 64),
    MulDivOp.eval .mulhu (BitVec.allOnes 64) (BitVec.allOnes 64)) ==
  (0#64, BitVec.allOnes 64, 0xfffffffffffffffe#64)
-- keep: (c) MULW ignores the upper words of its operands.
#guard MulDivWOp.eval .mulw 0x100000003#64 0x200000002#64 == 6#64
-- keep: (c) DIVUW sign-extends its unsigned 32-bit quotient.
#guard MulDivWOp.eval .divuw 0xffffffff#64 1#64 == BitVec.allOnes 64
-- keep: (c) the 32-bit signed overflow -2^31 / -1 gives -2^31 sign-extended.
#guard MulDivWOp.eval .divw 0x80000000#64 0xffffffff#64 == 0xffffffff80000000#64
-- keep: (c) DIVW by zero returns all ones and REMUW by zero the sign-extended low word.
#guard (MulDivWOp.eval .divw 5#64 0x100000000#64, MulDivWOp.eval .remuw 0x80000000#64 0#64) ==
  (BitVec.allOnes 64, 0xffffffff80000000#64)
-- keep: (c) jalr clears bit 0 of the target and links pc + 4.
#guard ((exec exampleWindow (.jalr 3 1 1#12) exampleState).map fun σ => (σ.pc, σ.read 3)) ==
  some (0x1000#64, 0x104#64)
-- keep: (c) a taken backward branch.
#guard ((exec exampleWindow (.branch .bltu 2 1 0x1ff8#13) exampleState).map (·.pc)) ==
  some 0xf8#64
-- keep: (b) a jump to a listed but misaligned PC has no successor.
#guard (step (fun pc => if pc = 0x100#64 then some (.jal 3 2#21)
    else if pc = 0x102#64 then some .ebreak else none) exampleWindow exampleState).isNone
-- keep: (b) a jump from a misaligned PC fails even when its target is aligned and listed.
#guard (step (fun pc => if pc = 0x102#64 then some (.jal 3 2#21)
    else if pc = 0x104#64 then some .ebreak else none) exampleWindow
    { exampleState with pc := 0x102#64 }).isNone
-- keep: (a) a jump to an aligned listed PC steps and links pc + 4.
#guard ((step (fun pc => if pc = 0x100#64 then some (.jal 3 4#21)
    else if pc = 0x104#64 then some .ebreak else none) exampleWindow exampleState).map
    fun σ => (σ.pc, σ.read 3)) == some (0x104#64, 0x104#64)
-- keep: (a) an untaken branch with offset +2 can fall through to an aligned PC.
#guard ((step (fun pc => if pc = 0x100#64 then some (.branch .bne 0 0 2#13)
    else if pc = 0x104#64 then some .ebreak else none) exampleWindow exampleState).map
    (·.pc)) == some 0x104#64

-- keep: (a) program admission accepts a branch with offset +2.
example : Program.Aligned (fun pc => if pc = 0x100#64 then some (.branch .bne 0 0 2#13)
    else none) := by
  intro pc i hfetch
  dsimp only at hfetch
  split at hfetch
  · rename_i hpc
    subst pc
    cases hfetch
    decide
  · cases hfetch

-- keep: (b) program admission rejects an odd branch offset.
example : ¬Program.Aligned (fun pc => if pc = 0x100#64 then some (.branch .bne 0 0 1#13)
    else none) := by
  intro h
  have hbranch := h 0x100#64 (.branch .bne 0 0 1#13) rfl
  revert hbranch
  decide

-- keep: (b) program admission rejects an odd JAL offset.
example : ¬Program.Aligned (fun pc => if pc = 0x100#64 then some (.jal 3 1#21)
    else none) := by
  intro h
  have hjal := h 0x100#64 (.jal 3 1#21) rfl
  revert hjal
  decide

-- keep: (b) a listed ebreak at a misaligned PC does not satisfy Halted.
example : ¬Halted (fun pc => if pc = 0x102#64 then some .ebreak else none)
    { exampleState with pc := 0x102#64 } := by
  intro h
  exact (by decide : ¬((0x102#64).toNat % 4 = 0)) h.1

end Examples

end BinaryJoltQed.Rv64i
