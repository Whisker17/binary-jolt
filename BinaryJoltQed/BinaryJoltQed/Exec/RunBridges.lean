import BinaryJoltQed.Exec.Defs.RunBridges
import BinaryJoltQed.Exec.States
import BinaryJoltQed.Run.Sound.Sound
import BinaryJoltQed.Run.Complete

/-!
# Run bridges: the scan against the extractor and the honest run

The register and RAM scan of `Exec/Defs/States.lean` against the machine traces of `Run/`.
`stateBefore_eq_extract` says that under `Inputs.Represents`, the premises of the extractor's
soundness (`Run.SoundPremises`) and a RAM window at the lowest address that is aligned to the
8-byte word (`crates/binary-jolt-arith/src/layout.rs::WORD_BYTES`) and does not wrap, before
every cycle and after the last (every `j` up to $T$), registers `x1`–`x31` and the $2^a$ RAM
words of the scan state `stateBefore inp j` are those of `Run.extract` at `j`.
`stateBefore_regZero`, under `Inputs.Represents` and `Run.SoundPremises` alone, says that
register 0 is zero before each of the $T$ cycles. `Committed.toBits_ofTable` reads the bytes of a
Boolean table (`Committed.ofTable`, `Exec/Defs/RunBridges.lean`) back as the table when $32T<$
`USize.size`. `honestTable_restart` says that row $j$ of `Run.honestTable` is `Run.honestRow` at
cycle 0 from the state before cycle $j$, which the fixture test evaluates. `stateBefore_honest`
and `scan_honestTable` say that under `Inputs.Represents`, when the committed rows are the bytes
of `Run.honestTable` of a run that satisfies `Run.HonestPremises`, all 32 registers and the RAM
of the scan's states are the run's, and the scan's final RAM is the run's final RAM.

The premise of `stateBefore_eq_extract` is `Run.SoundPremises`, not only one-hot chunks: the
scan takes the destination registers, the store gate and the RAM words from the public masks and
the chunk supports, while `Run.extract` decodes them from the table's bytecode row and source
parts, and the two agree only under `RowsEncoded` and the lane constraints. The proof composes
the invariant of the extractor's soundness proof (`Run.Sound.inv_stateAt`: the extracted state
holds the register and RAM histories `regAt` and `ramAt`) with `stateBefore_regs` and
`stateBefore_ram` (the scan state holds the same histories). The honest theorems need neither
`Run.SoundPremises` nor the extractor: `Run.regAt_honest` and `Run.ramAt_honest` give the honest
table's histories directly.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout
open BinaryJoltQed.Rv64i (Program Window)
open BinaryJoltQed.Run.Sound (regAt ramAt)

/-! ## The histories over $\mathbb{F}_2$ and over `F` -/

section Map

variable {R S : Type*} [CommRing R] [CommRing S] (φ : R →+* S) {T : ℕ} (widths : ChunkWidths)
  (bits : Fin T → Fin 256 → R) (pub : PublicRows (logKRam widths) (logKBytecode widths))

theorem regAt_map (k : Fin 32) (i : Fin 64) (n : ℕ) :
    regAt widths (mapTable φ bits) pub k i n = φ (regAt widths bits pub k i n) := by
  simp only [regAt, map_sum, map_mul, map_add, map_one, rdWa_map, store_map, incTable_map,
    Tables.map_indicator]

theorem ramAt_map (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (n : ℕ) :
    ramAt widths (mapTable φ bits) pub k i n = φ (ramAt widths bits pub k i n) := by
  simp only [ramAt, map_sum, map_mul, map_add, ramRa_map, store_map, incTable_map,
    Tables.map_indicator, Tables.initialRam, wordBit, map_ofBool]

end Map

/-! ## The scan against the extractor -/

section Extract

variable {F : Type} [Field F] [CharP F 2] [DecidableEq F] {inp : Inputs F} {ctx : EvalContext F}

/-- The committed rows as a Boolean table. Cost: one `Committed.bit` read per entry. -/
def committedTable (inp : Inputs F) (logT : ℕ) : Fin (2 ^ logT) → Fin 256 → Bool :=
  fun j c => inp.committed.bit j.val c.val

omit [DecidableEq F] in
theorem toBits_eq_mapTable (logT : ℕ) :
    inp.committed.toBits (R := F) logT = mapTable bitHom (boolTable (committedTable inp logT)) :=
  embed_eq_mapTable (committedTable inp logT)

omit [CharP F 2] in
theorem boolOf_toBits (logT : ℕ) :
    Run.boolOf (inp.committed.toBits (R := F) logT) = committedTable inp logT :=
  Run.Sound.boolOf_embed (committedTable inp logT)

omit [DecidableEq F] in
/-- An element of $\mathbb{F}_2$ whose image in `F` is the embedded bit `b` is that bit. -/
theorem eq_ofBool_of_bitHom {z : ZMod 2} {b : Bool} (h : (ofBool b : F) = bitHom z) :
    z = ofBool b :=
  Run.Sound.bitHom_injective (F := F) (by rw [← h, map_ofBool])

/-- The 64-bit word of `x` is `wordOf f` when every bit of `x` embeds as `f`. -/
theorem toBitVec_eq_wordOf {x : UInt64} {f : Fin 64 → ZMod 2}
    (h : ∀ i : Fin 64, f i = ofBool (bitOf x i.val)) : x.toBitVec = wordOf f := by
  refine Run.Sound.word_ext fun i => ?_
  rw [Run.Sound.getLsbD_wordOf, h i, ← bitOf_eq_getLsbD x i.val i.isLt]
  cases bitOf x i.val <;> decide

variable {panic : Bool} {prog : Program}

/-- **The scan state is the extracted state.** Under the premises of the extractor's
soundness, for every `j` up to $T$, every nonzero register and every RAM word of
`stateBefore inp j` is that of `Run.extract` at `j`. The premise is `Run.SoundPremises`, not one-hot
chunks alone: the scan takes the destination registers, the store gate and the RAM words from the
public masks and the chunk supports, while `Run.extract` decodes them from the table, and the
two agree only under `RowsEncoded` and the lane constraints. `haligned` and `hfits` are Rust's
layout checks on the lowest address (`Layout::check_domain`,
`crates/binary-jolt-arith/src/layout.rs::check_domain`): alignment to the 8-byte RAM word
(`WORD_BYTES`, `layout.rs::WORD_BYTES`) and a RAM window ending at or below $2^{64}$. -/
theorem stateBefore_eq_extract (h : inp.Represents ctx)
    (hs : Run.SoundPremises ctx.widths (inp.committed.toBits (R := F) ctx.logT) ctx.pub
      ctx.lowestAddress panic prog)
    (haligned : ctx.lowestAddress.toNat % 8 = 0)
    (hfits : ctx.lowestAddress.toNat + 8 * 2 ^ logKRam ctx.widths ≤ 2 ^ 64)
    (j : Fin (2 ^ ctx.logT + 1)) :
    (∀ r : Fin 32, r ≠ 0 → ((stateBefore inp j).regs[r.val]!).toBitVec =
      (Run.extract ctx.widths (inp.committed.toBits (R := F) ctx.logT) ctx.pub j).read
        (BitVec.ofNat 5 r.val)) ∧
    ∀ k : Fin (2 ^ logKRam ctx.widths), ((stateBefore inp j).ram[k.val]!).toBitVec =
      (Run.extract ctx.widths (inp.committed.toBits (R := F) ctx.logT) ctx.pub j).ram k := by
  let w : Window (2 ^ logKRam ctx.widths) := ⟨ctx.lowestAddress, haligned, hfits, false⟩
  have hp := Run.Sound.boolPremises_of_sound hs
  rw [boolOf_toBits] at hp
  have hinv := Run.Sound.inv_stateAt (w := w) hp j.val (Nat.lt_succ_iff.mp j.isLt)
  have hj : j.val ≤ 2 ^ ctx.logT := Nat.lt_succ_iff.mp j.isLt
  have hext : Run.extract ctx.widths (inp.committed.toBits (R := F) ctx.logT) ctx.pub j =
      Run.stateAt ctx.widths (committedTable inp ctx.logT) ctx.pub j.val := by
    rw [Run.extract, boolOf_toBits]
  refine ⟨fun r hr => ?_, fun k => ?_⟩
  · rw [hext, hinv.regs r hr]
    refine toBitVec_eq_wordOf fun i => eq_ofBool_of_bitHom (F := F) ?_
    rw [stateBefore_regs h r i j.val hj, ← regAt_map, ← toBits_eq_mapTable]
    rfl
  · rw [hext, hinv.ram k]
    refine toBitVec_eq_wordOf fun i => eq_ofBool_of_bitHom (F := F) ?_
    rw [stateBefore_ram h k i j.val hj, ← ramAt_map, ← toBits_eq_mapTable]
    rfl

/-- **Register 0 of the scan.** Under the premises of the extractor's soundness, register 0 of
`stateBefore inp j` is zero before each of the $T$ cycles. The constraints pin register 0's
history only at the $T$ cycles (`BoolPremises.regZero`), so the state after the last cycle is not
covered; the machine reads register 0 as zero by definition (`State.read`). -/
theorem stateBefore_regZero (h : inp.Represents ctx)
    (hs : Run.SoundPremises ctx.widths (inp.committed.toBits (R := F) ctx.logT) ctx.pub
      ctx.lowestAddress panic prog)
    (j : Fin (2 ^ ctx.logT)) : (stateBefore inp j).regs[0]! = 0 := by
  have hp := Run.Sound.boolPremises_of_sound hs
  rw [boolOf_toBits] at hp
  apply UInt64.toBitVec_inj.mp
  refine BitVec.eq_of_getLsbD_eq fun i hi => ?_
  have hz := hp.regZero j ⟨i, hi⟩
  have hv := stateBefore_regVal h 0 ⟨i, hi⟩ j
  rw [toBits_eq_mapTable, regVal_map, hz, map_zero] at hv
  rw [UInt64.toBitVec_zero, BitVec.getLsbD_zero, ← bitOf_eq_getLsbD _ i hi]
  cases hb : bitOf (stateBefore inp j).regs[0]! i
  · rfl
  · simp [hb, ofBool] at hv

end Extract

/-! ## The honest table as committed bytes -/

theorem testBit_rowByte (row : Fin 256 → Bool) (y : Fin 256) :
    (rowByte row ⟨y.val / 8, by omega⟩).toNat.testBit (y.val % 8) = row y := by
  have h8 : y.val % 8 < 8 := Nat.mod_lt _ (by norm_num)
  have hy : 8 * (y.val / 8) + y.val % 8 = y.val := Nat.div_add_mod y.val 8
  rw [rowByte, UInt8.toNat_ofBitVec, BitVec.testBit_toNat, BitVec.getLsbD_setWidth,
    BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD, List.getElem?_ofFn]
  simp only [h8, decide_true, Bool.true_and, dite_true, Option.getD_some]
  exact congrArg row (Fin.ext hy)

/-- `pushTableBytes` appends the bytes `tableByte B i` at their own indices. -/
theorem pushTableBytes_spec {T : ℕ} (B : Fin T → Fin 256 → Bool) :
    ∀ (n : ℕ) (acc : ByteArray), (∀ i < acc.size, acc[i]! = tableByte B i) →
      (pushTableBytes B n acc).size = acc.size + n ∧
        ∀ i < acc.size + n, (pushTableBytes B n acc)[i]! = tableByte B i
  | 0, acc, h => ⟨rfl, h⟩
  | n + 1, acc, h => by
    have h' : ∀ i < (acc.push (tableByte B acc.size)).size,
        (acc.push (tableByte B acc.size))[i]! = tableByte B i := by
      intro i hi
      rw [ByteArray.size_push] at hi
      rw [ByteArray.getElem!_push]
      split
      · next he => rw [he]
      · exact h i (by omega)
    obtain ⟨hs, hg⟩ := pushTableBytes_spec B n _ h'
    rw [ByteArray.size_push] at hs hg
    refine ⟨by rw [pushTableBytes, hs]; omega, fun i hi => ?_⟩
    rw [pushTableBytes]
    exact hg i (by omega)

/-- The bytes of `Committed.ofTable B`: $32T$ of them, byte `p` being `tableByte B p`. -/
theorem Committed.ofTable_words {T : ℕ} (B : Fin T → Fin 256 → Bool) :
    (Committed.ofTable B).words.size = 32 * T ∧
      ∀ p < 32 * T, (Committed.ofTable B).words[p]! = tableByte B p := by
  have h0 : (ByteArray.emptyWithCapacity (32 * T)).size = 0 := rfl
  obtain ⟨hs, hg⟩ := pushTableBytes_spec B (32 * T) (ByteArray.emptyWithCapacity (32 * T))
    (fun i hi => by omega)
  rw [h0, Nat.zero_add] at hs hg
  exact ⟨hs, hg⟩

/-- **The round trip.** The committed bytes of a Boolean table read back as the table: `toBits`
of `Committed.ofTable B` is the 0/1 embedding of `B`, the form of `Run.honestBits`, when the
$32T$ bytes are addressable ($32T<$ `USize.size`, which `Inputs.Represents` gives). -/
theorem Committed.toBits_ofTable {R : Type} [CommRing R] {logT : ℕ}
    (B : Fin (2 ^ logT) → Fin 256 → Bool) (hs : 32 * 2 ^ logT < USize.size) :
    (Committed.ofTable B).toBits (R := R) logT = fun j c => ofBool (B j c) := by
  funext j c
  have hj := j.isLt
  obtain ⟨hsize, hget⟩ := Committed.ofTable_words B
  have hp : 32 * j.val + c.val / 8 < 32 * 2 ^ logT := by omega
  rw [Committed.toBits, Committed.bit_eq_byte _ _ _ c.isLt (by omega) (by omega)]
  congr 1
  have hq : (32 * j.val + c.val / 8) / 32 = j.val := by omega
  have hr : (32 * j.val + c.val / 8) % 32 = c.val / 8 := by omega
  rw [hget _ hp, tableByte, dif_pos hp]
  simp only [hq, hr]
  exact testBit_rowByte _ c

/-! ## Restarting the honest table -/

section Restart

variable {K : ℕ} (prog : Program) (w : Window K)

/-- One more cycle of a run is one `step` after it (`Rv64i.run_add_cycles`). -/
theorem run_succ_bind (σ₀ : Rv64i.State K) (n : ℕ) :
    Rv64i.run prog w (n + 1) σ₀ = (Rv64i.run prog w n σ₀).bind (Rv64i.step prog w) := by
  rw [Rv64i.run_add_cycles]
  cases Rv64i.run prog w n σ₀ <;> simp [Rv64i.run]

variable {widths : ChunkWidths} (pcBase : BitVec 64) {w : Window (2 ^ logKRam widths)}

/-- **Restarting the honest row.** Row `j` of a run from `σ₀` is the row at cycle 0 of the run
from the state `σ` before cycle `j`. `Run.honestRow` reruns the first `j` cycles for each column;
the restarted row runs none. -/
theorem honestRow_restart {σ₀ σ : Rv64i.State (2 ^ logKRam widths)} {j : ℕ}
    (h : Rv64i.run prog w j σ₀ = some σ) :
    Run.honestRow widths pcBase prog w σ₀ j = Run.honestRow widths pcBase prog w σ 0 := by
  simp only [Run.honestRow, h, Rv64i.run]

/-- Entry `(j, c)` of `Run.honestTable` is column `c` of the honest row restarted at the state
before cycle `j`. -/
theorem honestTable_restart {σ₀ σ : Rv64i.State (2 ^ logKRam widths)} {T : ℕ} (j : Fin T)
    (h : Rv64i.run prog w j.val σ₀ = some σ) (c : Fin 256) :
    Run.honestTable widths pcBase prog w σ₀ T j c = Run.honestRow widths pcBase prog w σ 0 c := by
  rw [Run.honestTable_apply, honestRow_restart prog pcBase h]

end Restart

/-! ## The scan on the honest table -/

section Honest

variable {F : Type} [Field F] [CharP F 2] [DecidableEq F] {inp : Inputs F} {ctx : EvalContext F}
  {prog : Program} {w : Window (2 ^ logKRam ctx.widths)} {panic : Bool}
  {σf : Rv64i.State (2 ^ logKRam ctx.widths)}

omit [DecidableEq F] in
/-- A 64-bit word whose bits embed in `F` as the bits of `v` is `v`. -/
theorem toBitVec_eq_of_ofBool {x : UInt64} {v : BitVec 64}
    (h : ∀ i : Fin 64, (ofBool (bitOf x i.val) : F) = ofBool (v.getLsbD i.val)) :
    x.toBitVec = v := by
  refine BitVec.eq_of_getLsbD_eq fun i hi => ?_
  have e := h ⟨i, hi⟩
  rw [← bitOf_eq_getLsbD x i hi]
  cases hb : bitOf x i <;> cases hv : v.getLsbD i <;> simp_all [ofBool]

/-- **The scan follows the honest run.** When the committed rows are the bytes of the honest
table of a run of `prog` in a window `w` (`Run.honestTable`) and the run satisfies the
completeness premises `Run.HonestPremises` (it runs $T$ cycles from `Run.initialState` and halts
with the public outputs), then before each cycle `j` up to $T$ the run of `j` cycles exists and
every register, `x0` included, and every RAM word of `stateBefore inp j` is the run's. The proof
identifies the scan's register and RAM histories (`stateBefore_regs`, `stateBefore_ram`) with
the honest table's (`Run.regAt_honest`, `Run.ramAt_honest`). -/
theorem stateBefore_honest (h : inp.Represents ctx)
    (hc : inp.committed = Committed.ofTable
      (Run.honestTable ctx.widths ctx.pub.pcBase prog w (Run.initialState ctx.pub) (2 ^ ctx.logT)))
    (hP : Run.HonestPremises (logT := ctx.logT) ctx.widths ctx.pub prog w panic σf)
    (j : Fin (2 ^ ctx.logT + 1)) :
    ∃ σ, Rv64i.run prog w j.val (Run.initialState ctx.pub) = some σ ∧
      (∀ r : Fin 32,
        ((stateBefore inp j).regs[r.val]!).toBitVec = σ.read (BitVec.ofNat 5 r.val)) ∧
      ∀ k : Fin (2 ^ logKRam ctx.widths), ((stateBefore inp j).ram[k.val]!).toBitVec = σ.ram k := by
  have hj : j.val ≤ 2 ^ ctx.logT := Nat.lt_succ_iff.mp j.isLt
  have hbits : inp.committed.toBits (R := F) ctx.logT =
      Run.honestBits F ctx.widths ctx.pub.pcBase prog w (Run.initialState ctx.pub) := by
    rw [hc, Committed.toBits_ofTable _ h.committed_lt]
    rfl
  obtain ⟨σ, hσ⟩ := Run.run_prefix prog w _ _ hP.runs hj
  refine ⟨σ, hσ, fun r => toBitVec_eq_of_ofBool (F := F) fun i => ?_,
    fun k => toBitVec_eq_of_ofBool (F := F) fun i => ?_⟩
  · rw [stateBefore_regs h r i j.val hj]
    have e := Run.regAt_honest F hP r i j.val hj σ hσ
    rw [← hbits] at e
    exact e
  · rw [stateBefore_ram h k i j.val hj]
    have e := Run.ramAt_honest F hP k i j.val hj σ hσ
    rw [← hbits] at e
    exact e

/-- **The scan's final RAM on the honest table** is the final RAM of the run, under the
hypotheses of `stateBefore_honest`. -/
theorem scan_honestTable (h : inp.Represents ctx)
    (hc : inp.committed = Committed.ofTable
      (Run.honestTable ctx.widths ctx.pub.pcBase prog w (Run.initialState ctx.pub) (2 ^ ctx.logT)))
    (hP : Run.HonestPremises (logT := ctx.logT) ctx.widths ctx.pub prog w panic σf)
    (k : Fin (2 ^ logKRam ctx.widths)) :
    ((scan inp).2.ram[k.val]!).toBitVec = σf.ram k := by
  obtain ⟨σ, hrun, -, hram⟩ := stateBefore_honest h hc hP (Fin.last _)
  rw [Fin.val_last, hP.runs, Option.some.injEq] at hrun
  rw [(scan_prefix inp).1, h.logT, hrun]
  exact hram k

end Honest

end BinaryJoltQed.Exec
