module

public import BinaryJoltQed.Protocol.Tables.Defs.Public
public import BinaryJoltQed.Protocol.Tables.Succinct
public import BinaryJoltQed.Protocol.Tables.Layout

/-!
# Protocol tables: public data

The embeddings of public bits and words, the index helpers `slice` and `concat`, and the address
widths `logKRam` and `logKBytecode`. The public rows `PublicRows`, with their PCs, PC range and
checked final row, are defined in `Protocol/Tables/Defs/Public.lean`. This module proves that the
checked final row has the declared final PC (`PublicRows.pc_finalRow`).

The conventions are those of `Protocol/Tables.lean`.
-/

@[expose] public section

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Tables

open Layout (ChunkWidths ChunkIndex)

section Embeddings

variable {R : Type*} [CommRing R]

/-- A public bit as a ring element: 1 for `true`, 0 for `false`. -/
def ofBool (b : Bool) : R := if b then 1 else 0

/-- In characteristic two the embedding of Booleans sends XOR to addition. -/
theorem ofBool_xor [CharP R 2] (a b : Bool) : (ofBool (a ^^ b) : R) = ofBool a + ofBool b := by
  cases a <;> cases b <;> simp [ofBool, CharTwo.add_self_eq_zero]

/-- In characteristic two an XOR fold, embedded, is the sum of the embedded bits. -/
theorem ofBool_foldl_xor [CharP R 2] (g : ℕ → Bool) (l : List ℕ) (b : Bool) :
    (ofBool (l.foldl (fun acc j => acc ^^ g j) b) : R) =
      ofBool b + (l.map fun j => (ofBool (g j) : R)).sum := by
  induction l generalizing b with
  | nil => simp
  | cons a l ih =>
    rw [List.foldl_cons, ih, ofBool_xor, List.map_cons, List.sum_cons, add_assoc]

/-- Bit `i` of a public 64-bit word as a ring element, $U_i$ (low bit first). -/
def wordBit (U : BitVec 64) (i : Fin 64) : R := ofBool (U.getLsbD i)

end Embeddings

/-! ## Index helpers -/

/-- The integer formed by bits `l, …, l + w - 1` of `x`, low bit first: the slice
$x_{l:l+w}$ read as an integer. -/
def slice (x l w : ℕ) : Fin (2 ^ w) :=
  ⟨x / 2 ^ l % 2 ^ w, Nat.mod_lt _ (Nat.two_pow_pos w)⟩

/-- The concatenation $x\Vert y$ for integer-coded Boolean vectors: `x` gives the
low `m` bits and `y` the next `n` bits. -/
def concat {m n : ℕ} (x : Fin (2 ^ m)) (y : Fin (2 ^ n)) : Fin (2 ^ (m + n)) :=
  ⟨x.val + 2 ^ m * y.val, by
    have hx := x.isLt
    have hy := y.isLt
    rw [Nat.pow_add]
    calc x.val + 2 ^ m * y.val < 2 ^ m + 2 ^ m * y.val := by omega
      _ = 2 ^ m * (y.val + 1) := by ring
      _ ≤ 2 ^ m * 2 ^ n := Nat.mul_le_mul_left _ hy⟩

/-- Number of RAM word-address bits $a=\sum_c k_c$ of a layout, summed over the RAM chunks `c`
(Rust `log_K_ram`). -/
def logKRam (widths : ChunkWidths) : ℕ := widths.ram.sum

/-- Number of bytecode row-address bits $b=\sum_c k_c$ of a layout, summed over the bytecode
chunks `c` (Rust `log_K_bytecode`). -/
def logKBytecode (widths : ChunkWidths) : ℕ := widths.bytecode.sum

namespace PublicRows

variable {a b : ℕ}

/-- When the PC range fits, the checked final row has PC $\mathrm{final}$. The row that Rust's
`check_final_pc` selects is the one whose geometric PC is the declared final PC. -/
theorem pc_finalRow {pub : PublicRows a b} (hpc : pub.PcRangeFits) {f : Fin (2 ^ b)}
    (hf : pub.finalRow = some f) : pub.pc f = pub.final := by
  unfold finalRow at hf
  split_ifs at hf with h
  cases hf
  apply BitVec.eq_of_toNat_eq
  have h₁ := hpc.aligned
  have h₂ := hpc.fits
  simp only [pc, BitVec.toNat_add, BitVec.toNat_ofNat]
  have h₃ : 4 * ((pub.final.toNat - pub.pcBase.toNat) / 4) < 2 ^ 64 := by omega
  have h₄ : pub.pcBase.toNat + 4 * ((pub.final.toNat - pub.pcBase.toNat) / 4) < 2 ^ 64 := by
    omega
  rw [Nat.mod_eq_of_lt h₃, Nat.mod_eq_of_lt h₄]
  omega

end PublicRows

end BinaryJoltQed.Protocol.Tables
