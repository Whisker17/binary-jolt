import BinaryJoltQed.Machine

/-!
# Memory ports of a custom instruction

A *port* is a run of consecutive 64-bit words in memory whose first address is in a register.
Every Xkeccak and Xbigint instruction reads and writes memory only through its ports.
The book describes them in `docs/book/src/04-families.md`, section "Port calls".

Memory here is a function from byte addresses to the 64-bit words that start there. A step
uses only multiples of 8. The RAM bounds and the write permissions of the machine are not part
of these definitions.
-/

namespace BinaryJoltQed.Ext

open Rv64i (Reg Word)

/-- Memory as a function from a byte address to the 64-bit little-endian word at that address.
Only the values at multiples of 8 have a meaning. -/
abbrev Mem := Word → Word

/-- The byte address of word `i` of a run that starts at `base`. -/
def wordAddress (base : Word) (i : Nat) : Word := base + BitVec.ofNat 64 (8 * i)

/-- The `n` consecutive words that start at `base`. -/
def readWords (mem : Mem) (base : Word) (n : Nat) : Vector Word n :=
  .ofFn fun i => mem (wordAddress base i)

/-- The memory after the words `v` are written from `base` upwards. Other addresses keep their
words. -/
def writeWords {n : Nat} (mem : Mem) (base : Word) (v : Vector Word n) : Mem := fun address =>
  let offset := (address - base).toNat
  if h : offset % 8 = 0 ∧ offset / 8 < n then v[offset / 8] else mem address

/-- Whether an instruction reads a port, writes it, or does both. -/
inductive Direction
  | read
  | write
  /-- The instruction reads the old words and then replaces them. -/
  | readWrite
  deriving DecidableEq, Repr

/-- Whether the instruction reads the words of the port. -/
def Direction.reads : Direction → Bool
  | .read | .readWrite => true
  | .write => false

/-- Whether the instruction writes the words of the port. -/
def Direction.writes : Direction → Bool
  | .write | .readWrite => true
  | .read => false

/-- One port of an instruction (`crates/binary-jolt-isa/src/ports.rs::CallPort`). -/
structure Port where
  /-- The register that contains the byte address of the first word. -/
  base : Reg
  /-- The position of the port's first word in the operand it belongs to. -/
  firstSlot : Nat
  /-- The number of words. -/
  words : Nat
  /-- Whether the instruction reads the port, writes it, or does both. -/
  direction : Direction
  deriving DecidableEq, Repr

/-- The base address is a multiple of 8 and the last word ends at or below `2^64`.
`crates/binary-jolt-tracer/src/source_trace/memory_call.rs::InstructionTable::check_port` refuses
every other port. It also checks the RAM bounds, which are not part of this condition. -/
def Port.Addressable (regs : Reg → Word) (p : Port) : Prop :=
  (regs p.base).toNat % 8 = 0 ∧ (regs p.base).toNat + 8 * p.words ≤ 2 ^ 64

instance (regs : Reg → Word) (p : Port) : Decidable (p.Addressable regs) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- `address` is the address of one of the port's words. -/
def Port.Covers (regs : Reg → Word) (p : Port) (address : Word) : Prop :=
  ∃ i < p.words, address = wordAddress (regs p.base) i

/-- Word `i` of a run that was read is the memory word at its address. -/
@[simp] theorem getElem_readWords (mem : Mem) (base : Word) {n i : Nat} (hi : i < n) :
    (readWords mem base n)[i] = mem (wordAddress base i) := by
  simp [readWords]

/-- Two memories that agree on a run of words give the same words when the run is read. -/
theorem readWords_congr {mem mem' : Mem} {base : Word} {n : Nat}
    (h : ∀ i < n, mem (wordAddress base i) = mem' (wordAddress base i)) :
    readWords mem base n = readWords mem' base n := by
  ext i hi
  simp [h i hi]

/-- A write leaves every address outside the written run unchanged. -/
theorem writeWords_of_ne {n : Nat} (mem : Mem) (base : Word) (v : Vector Word n) {address : Word}
    (h : ∀ i < n, address ≠ wordAddress base i) : writeWords mem base v address = mem address := by
  simp only [writeWords]
  split
  case isFalse => rfl
  case isTrue hk =>
  refine absurd ?_ (h _ hk.2)
  have hd : 8 * ((address - base).toNat / 8) = (address - base).toNat := by omega
  simp only [wordAddress, hd, BitVec.ofNat_toNat, BitVec.setWidth_eq]
  rw [BitVec.add_comm, BitVec.sub_add_cancel]

/-- A written word is found at its address, provided the run is at most `2^64` bytes long. -/
theorem writeWords_wordAddress {n : Nat} (mem : Mem) (base : Word) (v : Vector Word n)
    (hn : 8 * n ≤ 2 ^ 64) {i : Nat} (hi : i < n) :
    writeWords mem base v (wordAddress base i) = v[i] := by
  have hk : (wordAddress base i - base).toNat = 8 * i := by
    rw [wordAddress, BitVec.add_comm, BitVec.add_sub_cancel, BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (by omega)
  have hd : 8 * i / 8 = i := by omega
  simp [writeWords, hk, hd, hi]

end BinaryJoltQed.Ext
