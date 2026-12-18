import BinaryJoltQed.Protocol.Tables.Defs.Aperture

/-!
# Program counter and fall-through values when bytecode rows beyond the text have odd addresses

This module proves the properties of the columns `pcAt` and `ftAt` and the checked final row
`finalRowAt` of `Protocol/Tables/Defs/Aperture.lean`. They follow the grid of
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid` and the lifts of
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry`.

## Main results

* `pcAt_of_ap_false`, `ftAt_of_ap_false`: without `ap`, the columns are `PublicRows.pc` and
  `PublicRows.ft`.
* `pcAt_of_lt_extent`, `pcAt_of_extent_le`: a text row has its text PC, and a tail row has the
  text PC plus one.
* `ftAt_eq_pcAt_succ`: the fall-through of a row is the PC of the next row when both rows lie on
  the same side of the extent.
* `pcAt_extent_eq_ftAt_add_one`, `ftAt_ne_pcAt_extent`: under `ap`, the fall-through of the last
  text row is one below the PC of the first tail row. The two therefore differ.
* `pcAt_toNat_mod_four`, `pcAt_ne_of_getLsbD_zero`: on an aligned base, a tail row has a PC one
  past a multiple of four. No even PC names it.
* `finalRowAt_of_ap_false`: without `ap`, the checked final row is `PublicRows.finalRow`.
* `finalRowAt_lt_extent`: under `ap`, the checked final row is a text row.
* `pcAt_finalRowAt`: on an aligned base, the PC of the checked final row is the declared final PC.
-/

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Tables (PublicRows)

variable {a b : ℕ}

/-- Without `ap`, no row is in the odd tail. Rust: the grid of
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::for_configuration` sets `odd_tail` to
`Configuration::ap`, and `crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::in_odd_tail` reads
it first. -/
theorem inOddTail_of_ap_false {cfg : Configuration} (h : cfg.ap = false) (extent index : ℕ) :
    inOddTail cfg extent index = false := by
  simp [inOddTail, h]

/-- Without `ap`, the PC column is `PublicRows.pc` on every row. Rust: without `ap`,
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry` adds no odd-tail bit. -/
theorem pcAt_of_ap_false {cfg : Configuration} (h : cfg.ap = false) (extent : ℕ)
    (pub : PublicRows a b) (k : Fin (2 ^ b)) : pcAt cfg extent pub k = pub.pc k := by
  simp [pcAt, inOddTail_of_ap_false h, PublicRows.pc]

/-- Without `ap`, the fall-through column is `PublicRows.ft` on every row. Rust: without `ap`,
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry` adds no odd-tail bit. -/
theorem ftAt_of_ap_false {cfg : Configuration} (h : cfg.ap = false) (extent : ℕ)
    (pub : PublicRows a b) (k : Fin (2 ^ b)) : ftAt cfg extent pub k = pub.ft k := by
  rw [ftAt, pcAt_of_ap_false h, PublicRows.ft]

/-- A text row, below the extent, has its text PC `PublicRows.pc` in every configuration. Rust:
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::pc_at` adds one only in the odd tail. -/
theorem pcAt_of_lt_extent (cfg : Configuration) {extent : ℕ} (pub : PublicRows a b)
    {k : Fin (2 ^ b)} (h : k.val < extent) : pcAt cfg extent pub k = pub.pc k := by
  simp [pcAt, inOddTail, Nat.not_le.mpr h, PublicRows.pc]

/-- Under `ap`, a row at or past the extent has its text PC plus one. Rust:
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::pc_at` in the odd tail. -/
theorem pcAt_of_extent_le {cfg : Configuration} (ha : cfg.ap = true) {extent : ℕ}
    (pub : PublicRows a b) {k : Fin (2 ^ b)} (h : extent ≤ k.val) :
    pcAt cfg extent pub k = pub.pc k + 1#64 := by
  simp [pcAt, inOddTail, ha, h, PublicRows.pc]

/-- The fall-through of row `k` is the PC of row `k + 1` when both rows lie in the odd tail or
neither does. This holds on every row of a configuration without `ap`. Rust: the identity
`FT(k) = PC(k + 1)` of `crates/binary-jolt-verifier/src/public/bytecode.rs::geometry`, which
adds the same odd-tail bit to both lifts of row `k`. -/
theorem ftAt_eq_pcAt_succ (cfg : Configuration) (extent : ℕ) (pub : PublicRows a b)
    (k : Fin (2 ^ b)) (hk : k.val + 1 < 2 ^ b)
    (htail : inOddTail cfg extent (k.val + 1) = inOddTail cfg extent k.val) :
    ftAt cfg extent pub k = pcAt cfg extent pub ⟨k.val + 1, hk⟩ := by
  simp only [ftAt, pcAt, htail, Nat.mul_add, BitVec.ofNat_add]; ac_rfl

/-- Under `ap`, when an odd tail follows the text, the first tail row's PC is one past the
fall-through of the last text row `k`. Rust: in
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry`, row `k` gets no odd-tail bit and
row `k + 1` gets one. -/
theorem pcAt_extent_eq_ftAt_add_one {cfg : Configuration} (ha : cfg.ap = true) {extent : ℕ}
    (pub : PublicRows a b) (k : Fin (2 ^ b)) (hk : k.val + 1 = extent) (hlt : extent < 2 ^ b) :
    pcAt cfg extent pub ⟨extent, hlt⟩ = ftAt cfg extent pub k + 1#64 := by
  subst hk; simp [ftAt, pcAt, inOddTail, ha, Nat.mul_add, BitVec.ofNat_add]; ac_rfl

/-- Under `ap`, let an odd tail follow the text. The fall-through of the last text row `k` is not
the PC of the first tail row. Rust: the two lifts of
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry` at rows `k` and `k + 1`. -/
theorem ftAt_ne_pcAt_extent {cfg : Configuration} (ha : cfg.ap = true) {extent : ℕ}
    (pub : PublicRows a b) (k : Fin (2 ^ b)) (hk : k.val + 1 = extent) (hlt : extent < 2 ^ b) :
    ftAt cfg extent pub k ≠ pcAt cfg extent pub ⟨extent, hlt⟩ := by
  rw [pcAt_extent_eq_ftAt_add_one ha pub k hk hlt]; bv_omega

/-- On a 4-aligned base, the PC of row `k` is 1 modulo 4 in the odd tail and 0 modulo 4
otherwise. Reduction modulo $2^{64}$ keeps the residue modulo 4. Rust: tail rows satisfy
`crates/binary-jolt-isa/src/grid.rs::Stride::is_odd_pc`, and the other rows satisfy
`crates/binary-jolt-isa/src/grid.rs::Stride::is_text_pc`. -/
theorem pcAt_toNat_mod_four (cfg : Configuration) (extent : ℕ) {pub : PublicRows a b}
    (haligned : pub.pcBase.toNat % 4 = 0) (k : Fin (2 ^ b)) :
    (pcAt cfg extent pub k).toNat % 4 = if inOddTail cfg extent k.val then 1 else 0 := by
  simp only [pcAt]; split <;> bv_omega

/-- On an even base, an even PC is never the PC of a row in the odd tail. Under `ap`, this is why
the control check `crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL`, which forces an even
next PC, keeps an indirect jump off the tail rows. -/
theorem pcAt_ne_of_getLsbD_zero (cfg : Configuration) (extent : ℕ) {pub : PublicRows a b}
    (heven_base : pub.pcBase.getLsbD 0 = false) {k : Fin (2 ^ b)}
    (htail : inOddTail cfg extent k.val = true) {pc : BitVec 64} (heven : pc.getLsbD 0 = false) :
    pcAt cfg extent pub k ≠ pc := by
  rintro rfl; simp only [pcAt, htail, ↓reduceIte, BitVec.getLsbD, Nat.testBit_zero,
    decide_eq_false_iff_not] at heven heven_base; bv_omega

/-- Without `ap`, the checked final row is `PublicRows.finalRow`. Rust: without `ap`, the check
`FinalPcPastExtent` of `crates/binary-jolt-verifier/src/statement.rs::check_final_pc` never
fails. -/
theorem finalRowAt_of_ap_false {cfg : Configuration} (h : cfg.ap = false) (extent : ℕ)
    (pub : PublicRows a b) : finalRowAt cfg extent pub = pub.finalRow := by
  unfold finalRowAt; split <;> simp_all [inOddTail]

/-- The checked final row is `f` exactly when `PublicRows.finalRow` is `f` and `f` is not in the
odd tail. Rust: `crates/binary-jolt-verifier/src/statement.rs::check_final_pc` returns the index
exactly when every check passes. -/
theorem finalRowAt_eq_some_iff (cfg : Configuration) (extent : ℕ) (pub : PublicRows a b)
    (f : Fin (2 ^ b)) :
    finalRowAt cfg extent pub = some f ↔
      pub.finalRow = some f ∧ inOddTail cfg extent f.val = false := by
  unfold finalRowAt; split <;> grind

/-- Under `ap`, the checked final row is a text row: its index is below the extent. Without
`ap`, the final row may lie past the text. Rust: the check `FinalPcPastExtent` of
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`. -/
theorem finalRowAt_lt_extent {cfg : Configuration} (ha : cfg.ap = true) {extent : ℕ}
    {pub : PublicRows a b} {f : Fin (2 ^ b)} (hf : finalRowAt cfg extent pub = some f) :
    f.val < extent := by
  simpa [inOddTail, ha] using ((finalRowAt_eq_some_iff cfg extent pub f).1 hf).2

/-- On a 4-aligned base, the checked final row has PC $\mathrm{final}$ on the `ap` grid. Rust:
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc` takes the index from
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::index_of`, and the row at that index has a
text PC. -/
theorem pcAt_finalRowAt (cfg : Configuration) (extent : ℕ) {pub : PublicRows a b}
    (haligned : pub.pcBase.toNat % 4 = 0) {f : Fin (2 ^ b)}
    (hf : finalRowAt cfg extent pub = some f) : pcAt cfg extent pub f = pub.final := by
  obtain ⟨h1, h2⟩ := (finalRowAt_eq_some_iff cfg extent pub f).1 hf
  unfold PublicRows.finalRow at h1; split_ifs at h1 with h; cases h1
  simp only [pcAt, h2, Bool.false_eq_true, ↓reduceIte]; bv_omega

end BinaryJoltQed.Full
