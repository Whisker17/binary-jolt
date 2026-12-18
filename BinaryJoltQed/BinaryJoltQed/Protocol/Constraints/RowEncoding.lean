import BinaryJoltQed.Bytecode.Row
import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# The public row of a source instruction, read back by the lane

Rust lowers each source instruction to a `BytecodeRow` (`BytecodeRow::from_source`,
`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`), which Lean models as `Rv64i.rowOf`.
`Codec::encode` (`crates/binary-jolt-arith/src/codec.rs::encode`) writes the row into the bytecode
table: the one-hot variant lane at the variant's dense position, the register lanes, the immediate
and `PCPlusImm` (`codec.rs::encode`). The codec writes no kind, branch or store lane. The verifier
derives these fields from the variant lane. For each variant it adds the kind and branch weights to
the variant's router coefficient, and it takes the store weight as a separate coefficient
(`crates/binary-jolt-verifier/src/public/bytecode.rs::with_lift`). It multiplies the router
coefficient by the variant column and adds it to the router fold, and it adds the store coefficient
times the column to the separate value fold (`bytecode.rs::from_columns`). `StoresRow`
describes the public fields of one row as Lean reads them, with the kind digits, branch and store
flags of the variant. The lane reads its `BytecodeRow` back from the fetched fields (`laneRow`).
This file shows that at a cycle whose bytecode chunks are one-hot and select a row that stores `row`
(`bytecodeRowSelected_bytecodeIndex`), `laneRow` is `row` (`laneRow_eq_of_storesRow`), and in
particular `Rv64i.rowOf lowestAddress (pub.pc k) i` for a source instruction `i` (`laneRow_rowOf`).
A row that stores a source row satisfies the selector, kind indicator, branch and store clauses of
`RowsEncoded.kinds` (`storesRow_kinds`) and the field `RowsEncoded.registers`
(`storesRow_registers`). When it stores `Rv64i.rowOf lowestAddress (pub.pc k) i`, it also satisfies
`RowsEncoded.target` (`storesRow_rowOf_target`).

Two gaps remain. No theorem here builds `StoresRow` at each populated index of a source table.
No theorem proves the `invalid` field, the immediate clauses of `kinds` or the `window` field of
`RowsEncoded` for a source table. The `window` field needs a bound on the bytecode exponent
`b`, such as $b\le28$ from `EvalContext.dims.bytecode`. Without one,
$\mathrm{pc}_{\rm base}=0$, $b=32$ and a `SUCCESS` row at $k=3\cdot2^{30}$ give a target high
word of 3, outside the codec window $\{-1,0,1,2\}$ of `pcWindow`.
-/

namespace BinaryJoltQed.Protocol

open Tables (PublicRows ofBool wordBit logKRam logKBytecode)
open Layout (ChunkWidths)
open BinaryJoltQed.Bytecode (BytecodeRow Configuration Variant)

section Stored

variable {a b : ℕ}

/-- The public fields of bytecode row `k` for the valid source row `row`: the row is valid; the
row has a variant `v` at a dense position `q` of the `rv64i` variants, and its `Variant`
indicator is one-hot at `q`; its shift, access and key kind indicators are those of the digits
`shiftDigit`, `accessDigit` and `keyDigit` of the variant; `Branch` and `Store` are `isBranch`
and `isStore` of the variant; the register names are below 32 (Rust's `RV64I` register names are
`0..32`) and the register indicators are one-hot at the row's `rs1`, `rs2` and `rd`; and `Imm`
and `PCImm` are the row's `imm` and `pcPlusImm`. `Codec::encode` writes the variant lane, the
lanes of the nonzero register names, `Imm` and `PCImm`
(`crates/binary-jolt-arith/src/codec.rs::encode`). The verifier derives the kind, `Branch` and
`Store` fields from the variant lane
(`crates/binary-jolt-verifier/src/public/bytecode.rs::with_lift`,
`crates/binary-jolt-verifier/src/public/bytecode.rs::from_columns`). It derives `Valid`
as the sum of the variant lanes and the register-0 indicator as `Valid` minus the other register
lanes (`public/bytecode.rs::from_columns`). A row without a variant is not a
`StoresRow`: Rust encodes it as an all-zero row (`codec.rs::encode`). -/
structure StoresRow (pub : PublicRows a b) (k : Fin (2 ^ b)) (row : BytecodeRow) : Prop where
  /-- The row is valid. -/
  valid : pub.valid k = true
  /-- The row's variant `v` sits at a dense position `q`, and the variant selector is one-hot
  at `q`. -/
  variant : ∃ (q : Fin (2 ^ 6)) (v : Variant), variantAt q.val = some v ∧ row.variant = some v ∧
    ∀ q', pub.variant k q' = decide (q' = q)
  /-- The shift kind indicator is that of the variant's shift digit. -/
  shiftKind : ∀ s : Fin (2 ^ 3), pub.shiftKind k s = decide (row.variant.bind shiftDigit = some s.val)
  /-- The access kind indicator is that of the variant's access digit. -/
  accessKind : ∀ s : Fin (2 ^ 4),
    pub.accessKind k s = decide (row.variant.bind accessDigit = some s.val)
  /-- The key kind indicator is that of the variant's key digit. -/
  keyKind : ∀ s : Fin (2 ^ 3), pub.keyKind k s = decide (row.variant.bind keyDigit = some s.val)
  /-- `Branch` is whether the variant is a conditional branch. -/
  branch : pub.branch k = row.variant.any isBranch
  /-- `Store` is whether the variant is a store. -/
  store : pub.store k = row.variant.any isStore
  /-- The register name `rs1` is below 32. -/
  rs1_lt : row.rs1.toNat < 32
  /-- The register name `rs2` is below 32. -/
  rs2_lt : row.rs2.toNat < 32
  /-- The register name `rd` is below 32. -/
  rd_lt : row.rd.toNat < 32
  /-- `Rs1Ra` is the indicator of the row's `rs1`. -/
  rs1 : ∀ u : Fin (2 ^ 5), pub.rs1Ra k u = decide (u.val = row.rs1.toNat)
  /-- `Rs2Ra` is the indicator of the row's `rs2`. -/
  rs2 : ∀ u : Fin (2 ^ 5), pub.rs2Ra k u = decide (u.val = row.rs2.toNat)
  /-- `RdWa` is the indicator of the row's `rd`. -/
  rd : ∀ u : Fin (2 ^ 5), pub.rdWa k u = decide (u.val = row.rd.toNat)
  /-- `Imm` is the row's immediate. -/
  imm : pub.imm k = row.imm
  /-- `PCImm` is the row's `pcPlusImm`. -/
  pcImm : pub.pcImm k = row.pcPlusImm

end Stored

/-- `wordOf` of the embedded bits of a word is the word. -/
theorem wordOf_wordBit (W : BitVec 64) : wordOf (fun i => (wordBit W i : ZMod 2)) = W := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hb : ∀ x : Bool, decide ((ofBool x : ZMod 2) = 1) = x := by decide
  unfold wordOf boolWord
  rw [BitVec.getLsbD_setWidth, BitVec.getLsbD_ofBoolListLE]
  simp [hi, List.getD_eq_getElem?_getD, wordBit, hb]

/-- On the indicator of a selector position `q₀`, `selected` returns `q₀`. -/
theorem selected_indicator : ∀ q₀ : Fin (2 ^ 6),
    selected (fun q : Fin (2 ^ 6) => (if q = q₀ then 1 else 0 : ZMod 2)) = some q₀ := by
  decide +kernel

/-- `registerName` of the indicator of a register name `r < 32` is `r`. -/
theorem registerName_toNat (r : BitVec 8) (hr : r.toNat < 32) :
    registerName (fun u : Fin 32 => (ofBool (decide (u.val = r.toNat)) : ZMod 2)) = r := by
  have : (fun u : Fin 32 => (ofBool (decide (u.val = r.toNat)) : ZMod 2)) =
      fun u => if u = ⟨r.toNat, hr⟩ then 1 else 0 := by
    funext u
    by_cases h : u.val = r.toNat <;> simp [ofBool, Fin.ext_iff, h]
  rw [this, registerName_indicator]
  exact BitVec.eq_of_toNat_eq (by simp)

/-- On a row whose variant is a dense `rv64i` variant `v`, `Bytecode.stores` (the store test of
`Variant::is_store` on variant names, `Bytecode/Row.lean`) is the codec's store flag `isStore v`
(finite check). -/
theorem stores_eq_isStore (row : BytecodeRow) (v : Variant) (hv : row.variant = some v)
    (hmem : v ∈ Configuration.rv64i.variants) : Bytecode.stores row = isStore v := by
  unfold Bytecode.stores
  rw [hv]
  clear hv
  revert hmem
  revert v
  decide

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- **The lane reads the stored variant.** At a cycle `j` whose bytecode chunks are one-hot and
select a row that stores `row` (`StoresRow`) with variant `v`, the lane row's variant is `v`. -/
theorem laneRow_variant_of_storesRow (j : Fin T)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, Tables.OneHot (boolBits j) c.1 c.2)
    (h : Layout.bytecodeIndex widths (boolBits j) < 2 ^ logKBytecode widths) (row : BytecodeRow)
    (hs : StoresRow pub ⟨_, h⟩ row) (v : Variant) (hv : row.variant = some v) :
    (laneRow boolBits widths pub j).variant = some v := by
  obtain ⟨_, hf'⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths boolBits j hot
  have hf : ∀ f, Tables.fetch widths (boolTable boolBits) f j = f ⟨_, h⟩ := fun f => hf' f
  obtain ⟨q, v₀, hq, hrv, hvar⟩ := hs.variant
  rw [hv, Option.some.injEq] at hrv
  subst hrv
  have hsel : selected (fun q' => Tables.variant widths (boolTable boolBits) pub q' j) = some q := by
    have : (fun q' => Tables.variant widths (boolTable boolBits) pub q' j) =
        fun q' => if q' = q then 1 else 0 := by
      funext q'
      simp only [Tables.variant]
      rw [hf]
      simp only [hvar]
      by_cases e : q' = q <;> simp [ofBool, e]
    rw [this, selected_indicator]
  simp only [laneRow, hsel, Option.bind_some]
  exact hq

/-- **The lane reads the stored row.** At a cycle `j` whose bytecode chunks are one-hot, let
$k_j$ be the decoded row index (`bytecodeRowSelected_bytecodeIndex`). If row $k_j$ stores the
source row `row` (`StoresRow`), and `row` has the placeholder `exit`, `mode` and `tag` of a
source row, the PC $\mathrm{pc}_{k_j}$ and the fall-through PC $\mathrm{pc}_{k_j}+4$, then
`laneRow` at `j` is `row`. -/
theorem laneRow_eq_of_storesRow (j : Fin T)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, Tables.OneHot (boolBits j) c.1 c.2)
    (h : Layout.bytecodeIndex widths (boolBits j) < 2 ^ logKBytecode widths) (row : BytecodeRow)
    (hs : StoresRow pub ⟨_, h⟩ row) (hexit : row.exit = false) (hmode : row.mode = none)
    (htag : row.tag = none) (hpc : row.pc = pub.pc ⟨_, h⟩)
    (hft : row.fallThroughPc = pub.pc ⟨_, h⟩ + 4#64) :
    laneRow boolBits widths pub j = row := by
  obtain ⟨h', hf⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths boolBits j hot
  have key : ∀ f, Tables.fetch widths (boolTable boolBits) f j = f ⟨_, h⟩ := fun f => hf f
  obtain ⟨_, v₀, -, hrv, -⟩ := hs.variant
  have hvar := laneRow_variant_of_storesRow boolBits widths pub j hot h row hs v₀ hrv
  simp only [laneRow] at hvar
  have h₁ := hs.rs1_lt
  have h₂ := hs.rs2_lt
  have h₃ := hs.rd_lt
  have hreg : ∀ (g : Fin (2 ^ logKBytecode widths) → Fin (2 ^ 5) → Bool) (r : BitVec 8),
      r.toNat < 32 → (∀ u, g ⟨_, h⟩ u = decide (u.val = r.toNat)) →
      registerName (fun u : Fin 32 => Tables.fetch widths (boolTable boolBits)
        (fun k => ofBool (g k u)) j) = r := fun g r hr hg => by
    simp only [key, hg]
    exact registerName_toNat r hr
  obtain ⟨e, m, t, v, p, i, f, pi, r₁, r₂, rd⟩ := row
  simp only at hs hexit hmode htag hpc hft h₁ h₂ h₃ hrv
  subst hexit hmode htag hpc hft
  unfold laneRow
  simp only [hvar, Tables.pc, Tables.imm, Tables.ft, Tables.pcImm, key,
    wordOf_wordBit, hs.imm, hs.pcImm, PublicRows.ft]
  have e₁ : registerName (fun u => Tables.rs1Ra widths (boolTable boolBits) pub u j) = r₁ :=
    hreg pub.rs1Ra r₁ h₁ hs.rs1
  have e₂ : registerName (fun u => Tables.rs2Ra widths (boolTable boolBits) pub u j) = r₂ :=
    hreg pub.rs2Ra r₂ h₂ hs.rs2
  have e₃ : registerName (fun u => Tables.rdWa widths (boolTable boolBits) pub u j) = rd :=
    hreg pub.rdWa rd h₃ hs.rd
  rw [e₁, e₂, e₃]
  simp only [BytecodeRow.mk.injEq, and_true, true_and]
  exact hrv.symm

/-- `Rv64i.rowOf` is a routed source row `Rv64i.sourceRow` for every instruction. -/
theorem rowOf_eq_sourceRow (lowestAddress pc : Rv64i.Word) (i : Rv64i.Instr) :
    ∃ imm v rs1 rs2 rd, Rv64i.rowOf lowestAddress pc i = Rv64i.sourceRow pc imm v rs1 rs2 rd := by
  unfold Rv64i.rowOf
  split <;> first | exact ⟨_, _, _, _, _, rfl⟩ | (split <;> exact ⟨_, _, _, _, _, rfl⟩)

/-- **Source normalisation of the lane row.** At a cycle `j` whose bytecode chunks are one-hot
and select row $k_j$ (`bytecodeRowSelected_bytecodeIndex`), if row $k_j$ stores the row
`Rv64i.rowOf lowestAddress pc_{k_j} i` of a source instruction `i` (`StoresRow`), then `laneRow`
at `j` is that row. -/
theorem laneRow_rowOf (lowestAddress : BitVec 64) (j : Fin T)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, Tables.OneHot (boolBits j) c.1 c.2)
    (h : Layout.bytecodeIndex widths (boolBits j) < 2 ^ logKBytecode widths) (i : Rv64i.Instr)
    (hs : StoresRow pub ⟨_, h⟩ (Rv64i.rowOf lowestAddress (pub.pc ⟨_, h⟩) i)) :
    laneRow boolBits widths pub j = Rv64i.rowOf lowestAddress (pub.pc ⟨_, h⟩) i := by
  obtain ⟨imm, v, rs1, rs2, rd, e⟩ := rowOf_eq_sourceRow lowestAddress (pub.pc ⟨_, h⟩) i
  rw [e] at hs ⊢
  exact laneRow_eq_of_storesRow boolBits widths pub j hot h _ hs rfl rfl rfl rfl rfl

/-- The classifier that `Rv64i.sourceRow` uses to choose its stored target, restated to name it
in the proofs below: `JAL`, `JAL_X0`, `AUIPC` and the six branches. -/
private def sourceReadsTarget : Variant → Bool
  | .JAL | .JAL_X0 | .AUIPC | .BEQ | .BNE | .BLT | .BGE | .BLTU | .BGEU => true
  | _ => false

/-- On the dense `rv64i` variants, the codec's `readsTarget` is `sourceReadsTarget`. -/
private theorem readsTarget_eq_source :
    ∀ v ∈ Configuration.rv64i.variants, readsTarget v = sourceReadsTarget v := by
  decide

/-- The target that `Rv64i.sourceRow` stores. When the row's variant
$v'$ (`withRdX0 v` if `rd` is `x0`, else `v`) is a dense `rv64i` variant, the row stores
$\mathrm{pc}+\mathrm{imm}$ if $v'$ reads the target (`readsTarget`) and `pc` otherwise. The value
`pc` is the canonical value of an unread target (`BytecodeRow::canonicalize_pc_plus_imm`,
`crates/binary-jolt-arith/src/bytecode/row.rs::canonicalize_pc_plus_imm`). -/
theorem sourceRow_pcPlusImm (pc imm : Rv64i.Word) (v : Variant) (rs1 rs2 rd : Rv64i.Reg)
    (hv : (if rd = 0 then Rv64i.withRdX0 v else v) ∈ Configuration.rv64i.variants) :
    (Rv64i.sourceRow pc imm v rs1 rs2 rd).pcPlusImm =
      if readsTarget (if rd = 0 then Rv64i.withRdX0 v else v) then pc + imm else pc := by
  rw [readsTarget_eq_source _ hv]
  unfold Rv64i.sourceRow sourceReadsTarget
  split <;> rfl

/-- **Canonical target of a source row.** If bytecode row `k` stores the row
`Rv64i.rowOf lowestAddress pc_k i` of a source instruction (`StoresRow`), then its `PCImm` is
$\mathrm{pc}_k+\mathrm{imm}_k$ when its variant reads the target (`readsTarget`) and
$\mathrm{pc}_k$ otherwise, which is the field `RowsEncoded.target` at row `k`. -/
theorem storesRow_rowOf_target {a b : ℕ} (pub : PublicRows a b) (lowestAddress : BitVec 64)
    (k : Fin (2 ^ b)) (i : Rv64i.Instr)
    (hs : StoresRow pub k (Rv64i.rowOf lowestAddress (pub.pc k) i)) (q : Fin (2 ^ 6))
    (hq : pub.variant k q = true) :
    pub.pcImm k = if (variantAt q.val).any readsTarget then pub.pc k + pub.imm k else pub.pc k := by
  obtain ⟨imm, v, rs1, rs2, rd, e⟩ := rowOf_eq_sourceRow lowestAddress (pub.pc k) i
  rw [e] at hs
  obtain ⟨q₀, v₀, hq₀, hrv, hvar⟩ := hs.variant
  have hqq : q = q₀ := of_decide_eq_true ((hvar q).symm.trans hq)
  subst hqq
  have hv : variantAt q.val = some (if rd = 0 then Rv64i.withRdX0 v else v) := by
    rw [hq₀]
    exact hrv.symm
  have hmem : (if rd = 0 then Rv64i.withRdX0 v else v) ∈ Configuration.rv64i.variants :=
    List.mem_of_getElem? hv
  rw [hs.pcImm, hs.imm, sourceRow_pcPlusImm _ _ _ _ _ _ hmem, hv, Option.any_some]
  rfl

/-- A row that stores a source row satisfies the field `RowsEncoded.registers` at that row. -/
theorem storesRow_registers {a b : ℕ} (pub : PublicRows a b) (k : Fin (2 ^ b)) (row : BytecodeRow)
    (hs : StoresRow pub k row) :
    ∃ r₁ r₂ rd : Fin (2 ^ 5),
      (∀ u, pub.rs1Ra k u = decide (u = r₁)) ∧ (∀ u, pub.rs2Ra k u = decide (u = r₂)) ∧
      (∀ u, pub.rdWa k u = decide (u = rd)) :=
  ⟨⟨_, hs.rs1_lt⟩, ⟨_, hs.rs2_lt⟩, ⟨_, hs.rd_lt⟩, fun u => by rw [hs.rs1]; simp [Fin.ext_iff],
    fun u => by rw [hs.rs2]; simp [Fin.ext_iff], fun u => by rw [hs.rd]; simp [Fin.ext_iff]⟩

/-- A row that stores a source row of variant `v` satisfies the selector, kind, branch and store
clauses of `RowsEncoded.kinds` at that row. -/
theorem storesRow_kinds {a b : ℕ} (pub : PublicRows a b) (k : Fin (2 ^ b)) (row : BytecodeRow)
    (v : Variant) (hv : row.variant = some v) (hs : StoresRow pub k row) :
    ∃ q : Fin (2 ^ 6), variantAt q.val = some v ∧ (∀ q', pub.variant k q' = decide (q' = q)) ∧
      (∀ s, pub.shiftKind k s = decide (shiftDigit v = some s.val)) ∧
      (∀ s, pub.accessKind k s = decide (accessDigit v = some s.val)) ∧
      (∀ s, pub.keyKind k s = decide (keyDigit v = some s.val)) ∧
      pub.branch k = isBranch v ∧ pub.store k = isStore v := by
  obtain ⟨q, v₀, hq, hrv, hvar⟩ := hs.variant
  refine ⟨q, hq.trans (hrv.symm.trans hv), hvar, fun s => ?_, fun s => ?_, fun s => ?_, ?_, ?_⟩
  · rw [hs.shiftKind, hv]; rfl
  · rw [hs.accessKind, hv]; rfl
  · rw [hs.keyKind, hv]; rfl
  · rw [hs.branch, hv]; rfl
  · rw [hs.store, hv]; rfl

end BinaryJoltQed.Protocol
