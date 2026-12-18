import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# Bitness of the derived tables on a Boolean table

The tables of `Protocol/Tables.lean` up to the routed witness are ring expressions in the committed
entries whose constants are the public bits 0 and 1. These are the column reads, chunk entries and
stored digits, the position, `SB`, `Inc` and variant-bit tables, the chunk and address products, the
mirror chunks and flips, the fetched public fields, the register and RAM states, finals and reads,
the successor PC, the variant and comparison words, the router sources and selectors, and
`Tables.routedWitness`. A ring hom $\varphi:R\to S$ commutes with each of them: the table of the
image $\varphi\circ\mathrm{bits}$ is the image of the table (`mapTable` and the `_map` theorems).
This file does not state the commutation for the other tables of `Tables.lean`, such as the lane
factors, the initial RAM and the I/O mask. Over a field `F` of characteristic two, the embedding of
a Boolean table `boolBits` is the image of the same table over $\mathbb{F}_2$ (`boolTable boolBits`,
`ZMod 2`) under the ring hom `ZMod.castHom` (`embed_eq_mapTable`). Every element of $\mathbb{F}_2$
is 0 or 1. Hence every Boolean-cube entry of the tables that the lane witness reads is a bit over
`F` (`IsBit`, the `_isBit` theorems): the chunk entries, address products, fetched fields, register
and RAM states and reads, the successor PC, the router sources and selectors, and the routed witness
`Tables.routedWitness`. This is the statement that the protocol's sums and products of committed
bits stay in $\{0,1\}$ on the cube.

The packed lane factors `Tables.laneB` and `Tables.laneC` weight witness bits by powers of
$\theta$ and are not bits; nothing here claims they are. The bitness of the routed witness is a
statement about its unweighted entries.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Tables

open Layout (ChunkWidths ChunkIndex)

section Map

variable {R S : Type*} [CommRing R] [CommRing S] (φ : R →+* S) {T : ℕ}
  (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The image of a committed table under a ring hom `φ`, entry by entry. -/
def mapTable : Fin T → Fin 256 → S := fun j y => φ (bits j y)

/-- A ring hom fixes the embedded public bits. -/
theorem map_ofBool (b : Bool) : φ (ofBool b : R) = ofBool b := by
  cases b <;> simp [ofBool]

/-- A ring hom fixes the embedded bits of a public word. -/
theorem map_wordBit (U : BitVec 64) (i : Fin 64) : φ (wordBit U i : R) = wordBit U i :=
  map_ofBool φ _

/-- A ring hom maps an index indicator $[p]$ to the same indicator. -/
theorem map_indicator (p : Prop) [Decidable p] : φ (if p then (1 : R) else 0) = if p then 1 else 0 := by
  split_ifs <;> simp

/-- `column` commutes with a ring hom. -/
theorem column_map (j : Fin T) (y : ℕ) : column (mapTable φ bits) j y = φ (column bits j y) := by
  unfold column mapTable
  split_ifs <;> simp

/-- `restoredEntry` commutes with a ring hom. -/
theorem restoredEntry_map (col : ℕ → ℕ) (k v : ℕ) (j : Fin T) :
    restoredEntry (mapTable φ bits) col k v j = φ (restoredEntry bits col k v j) := by
  unfold restoredEntry
  split_ifs <;> simp [column_map, map_sum]

/-- `chunkEntry` commutes with a ring hom. -/
theorem chunkEntry_map (c : ChunkIndex widths) (v : Fin (2 ^ Layout.chunkWidth widths c))
    (j : Fin T) : chunkEntry widths (mapTable φ bits) c v j = φ (chunkEntry widths bits c v j) :=
  restoredEntry_map φ bits _ _ _ j

/-- `chunkStored` commutes with a ring hom. -/
theorem chunkStored_map (c : ChunkIndex widths) (j : Fin T)
    (w : Fin (2 ^ Layout.chunkWidth widths c - 1)) :
    chunkStored widths (mapTable φ bits) c j w = φ (chunkStored widths bits c j w) :=
  column_map φ bits j _

/-- `posTable` commutes with a ring hom. -/
theorem posTable_map (d : Fin 2) (v : Fin (2 ^ 3)) (j : Fin T) :
    posTable (mapTable φ bits) d v j = φ (posTable bits d v j) :=
  restoredEntry_map φ bits _ _ _ j

/-- `sbTable` commutes with a ring hom. -/
theorem sbTable_map (j : Fin T) : sbTable (mapTable φ bits) j = φ (sbTable bits j) :=
  column_map φ bits j _

/-- `incTable` commutes with a ring hom. -/
theorem incTable_map (i : Fin 64) (j : Fin T) :
    incTable (mapTable φ bits) i j = φ (incTable bits i j) :=
  column_map φ bits j _

/-- `variantBits` commutes with a ring hom. -/
theorem variantBits_map (z : Fin (2 ^ 10)) (j : Fin T) :
    variantBits widths (mapTable φ bits) z j = φ (variantBits widths bits z j) := by
  unfold variantBits
  split_ifs <;> simp [column_map]

/-- `chunkProduct` commutes with a ring hom. -/
theorem chunkProduct_map (cs : List (ℕ × ℕ)) (k : ℕ) (j : Fin T) :
    chunkProduct (mapTable φ bits) cs k j = φ (chunkProduct bits cs k j) := by
  induction cs generalizing k with
  | nil => simp [chunkProduct]
  | cons c cs ih =>
    obtain ⟨s, w⟩ := c
    simp [chunkProduct, ih, restoredEntry_map]

/-- `bcRa` commutes with a ring hom. -/
theorem bcRa_map (k : Fin (2 ^ logKBytecode widths)) (j : Fin T) :
    bcRa widths (mapTable φ bits) k j = φ (bcRa widths bits k j) :=
  chunkProduct_map φ bits _ _ j

/-- `ramRa` commutes with a ring hom. -/
theorem ramRa_map (k : Fin (2 ^ logKRam widths)) (j : Fin T) :
    ramRa widths (mapTable φ bits) k j = φ (ramRa widths bits k j) :=
  chunkProduct_map φ bits _ _ j

/-- `bytecodeRaChunk` commutes with a ring hom. -/
theorem bytecodeRaChunk_map (i : Fin widths.bytecode.length)
    (v : Fin (2 ^ Layout.chunkWidth widths (Layout.bytecodeChunk widths i))) (j : Fin T) :
    bytecodeRaChunk widths (mapTable φ bits) i v j = φ (bytecodeRaChunk widths bits i v j) :=
  chunkEntry_map φ widths bits _ v j

/-- `ramRaChunk` commutes with a ring hom. -/
theorem ramRaChunk_map (i : Fin widths.ram.length)
    (v : Fin (2 ^ Layout.chunkWidth widths (Layout.ramChunk widths i))) (j : Fin T) :
    ramRaChunk widths (mapTable φ bits) i v j = φ (ramRaChunk widths bits i v j) :=
  chunkEntry_map φ widths bits _ v j

/-- `mirrorChunk` commutes with a ring hom. -/
theorem mirrorChunk_map (c : Fin (Layout.constraintChunks widths).length)
    (v : Fin (2 ^ ((Layout.constraintChunks widths)[c]).2)) (j : Fin T) :
    mirrorChunk widths (mapTable φ bits) c v j = φ (mirrorChunk widths bits c v j) :=
  restoredEntry_map φ bits _ _ _ j

/-- `mirrorFlip` commutes with a ring hom. -/
theorem mirrorFlip_map (c : Fin (Layout.constraintChunks widths).length)
    (v : Fin (2 ^ ((Layout.constraintChunks widths)[c]).2)) (j : Fin T) :
    mirrorFlip widths (mapTable φ bits) c v j = φ (mirrorFlip widths bits c v j) :=
  mirrorChunk_map φ widths bits c _ j

/-- `fetch` of a row function `f` commutes with a ring hom applied to the table and to `f`. -/
theorem fetch_map (f : Fin (2 ^ logKBytecode widths) → R) (j : Fin T) :
    fetch widths (mapTable φ bits) (fun k => φ (f k)) j = φ (fetch widths bits f j) := by
  simp [fetch, bcRa_map, map_sum]

/-- `pc` commutes with a ring hom. -/
theorem pc_map (i : Fin 64) (j : Fin T) : pc widths (mapTable φ bits) pub i j = φ (pc widths bits pub i j) := by
  simp [pc, fetch, bcRa_map, map_sum, map_wordBit]

/-- `ft` commutes with a ring hom. -/
theorem ft_map (i : Fin 64) (j : Fin T) : ft widths (mapTable φ bits) pub i j = φ (ft widths bits pub i j) := by
  simp [ft, fetch, bcRa_map, map_sum, map_wordBit]

/-- `imm` commutes with a ring hom. -/
theorem imm_map (i : Fin 64) (j : Fin T) :
    imm widths (mapTable φ bits) pub i j = φ (imm widths bits pub i j) := by
  simp [imm, fetch, bcRa_map, map_sum, map_wordBit]

/-- `pcImm` commutes with a ring hom. -/
theorem pcImm_map (i : Fin 64) (j : Fin T) :
    pcImm widths (mapTable φ bits) pub i j = φ (pcImm widths bits pub i j) := by
  simp [pcImm, fetch, bcRa_map, map_sum, map_wordBit]

/-- `variant` commutes with a ring hom. -/
theorem variant_map (q : Fin (2 ^ 6)) (j : Fin T) :
    variant widths (mapTable φ bits) pub q j = φ (variant widths bits pub q j) := by
  simp [variant, fetch, bcRa_map, map_sum, map_ofBool]

/-- `shiftKind` commutes with a ring hom. -/
theorem shiftKind_map (q : Fin (2 ^ 3)) (j : Fin T) :
    shiftKind widths (mapTable φ bits) pub q j = φ (shiftKind widths bits pub q j) := by
  simp [shiftKind, fetch, bcRa_map, map_sum, map_ofBool]

/-- `accessKind` commutes with a ring hom. -/
theorem accessKind_map (q : Fin (2 ^ 4)) (j : Fin T) :
    accessKind widths (mapTable φ bits) pub q j = φ (accessKind widths bits pub q j) := by
  simp [accessKind, fetch, bcRa_map, map_sum, map_ofBool]

/-- `keyKind` commutes with a ring hom. -/
theorem keyKind_map (q : Fin (2 ^ 3)) (j : Fin T) :
    keyKind widths (mapTable φ bits) pub q j = φ (keyKind widths bits pub q j) := by
  simp [keyKind, fetch, bcRa_map, map_sum, map_ofBool]

/-- `branch` commutes with a ring hom. -/
theorem branch_map (j : Fin T) : branch widths (mapTable φ bits) pub j = φ (branch widths bits pub j) := by
  simp [branch, fetch, bcRa_map, map_sum, map_ofBool]

/-- `store` commutes with a ring hom. -/
theorem store_map (j : Fin T) : store widths (mapTable φ bits) pub j = φ (store widths bits pub j) := by
  simp [store, fetch, bcRa_map, map_sum, map_ofBool]

/-- `rs1Ra` commutes with a ring hom. -/
theorem rs1Ra_map (u : Fin 32) (j : Fin T) :
    rs1Ra widths (mapTable φ bits) pub u j = φ (rs1Ra widths bits pub u j) := by
  simp [rs1Ra, fetch, bcRa_map, map_sum, map_ofBool]

/-- `rs2Ra` commutes with a ring hom. -/
theorem rs2Ra_map (u : Fin 32) (j : Fin T) :
    rs2Ra widths (mapTable φ bits) pub u j = φ (rs2Ra widths bits pub u j) := by
  simp [rs2Ra, fetch, bcRa_map, map_sum, map_ofBool]

/-- `rdWa` commutes with a ring hom. -/
theorem rdWa_map (u : Fin 32) (j : Fin T) :
    rdWa widths (mapTable φ bits) pub u j = φ (rdWa widths bits pub u j) := by
  simp [rdWa, fetch, bcRa_map, map_sum, map_ofBool]

/-- `regVal` commutes with a ring hom. -/
theorem regVal_map (k : Fin 32) (i : Fin 64) (j : Fin T) :
    regVal widths (mapTable φ bits) pub k i j = φ (regVal widths bits pub k i j) := by
  simp only [regVal, map_sum, map_mul, map_add, map_one, map_indicator, rdWa_map, store_map,
    incTable_map]

/-- `ramVal` commutes with a ring hom. -/
theorem ramVal_map (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    ramVal widths (mapTable φ bits) pub k i j = φ (ramVal widths bits pub k i j) := by
  simp only [ramVal, initialRam, map_sum, map_mul, map_add, map_indicator, map_wordBit, ramRa_map,
    store_map, incTable_map]

/-- `ramFinal` commutes with a ring hom. -/
theorem ramFinal_map (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    ramFinal (T := T) widths (mapTable φ bits) pub k i = φ (ramFinal widths bits pub k i) := by
  simp [ramFinal, initialRam, map_sum, map_wordBit, ramRa_map, store_map, incTable_map]

/-- `rs1` commutes with a ring hom. -/
theorem rs1_map (i : Fin 64) (j : Fin T) :
    rs1 widths (mapTable φ bits) pub i j = φ (rs1 widths bits pub i j) := by
  simp [rs1, map_sum, rs1Ra_map, regVal_map]

/-- `rs2` commutes with a ring hom. -/
theorem rs2_map (i : Fin 64) (j : Fin T) :
    rs2 widths (mapTable φ bits) pub i j = φ (rs2 widths bits pub i j) := by
  simp [rs2, map_sum, rs2Ra_map, regVal_map]

/-- `rdPre` commutes with a ring hom. -/
theorem rdPre_map (i : Fin 64) (j : Fin T) :
    rdPre widths (mapTable φ bits) pub i j = φ (rdPre widths bits pub i j) := by
  simp [rdPre, map_sum, rdWa_map, regVal_map]

/-- `ramRead` commutes with a ring hom. -/
theorem ramRead_map (i : Fin 64) (j : Fin T) :
    ramRead widths (mapTable φ bits) pub i j = φ (ramRead widths bits pub i j) := by
  simp [ramRead, map_sum, ramRa_map, ramVal_map]

/-- `nextPC` commutes with a ring hom. -/
theorem nextPC_map (i : Fin 64) (j : Fin T) :
    nextPC widths (mapTable φ bits) pub i j = φ (nextPC widths bits pub i j) := by
  unfold nextPC
  split_ifs <;> simp [pc_map, map_wordBit]

/-- `variantWord` commutes with a ring hom. -/
theorem variantWord_map (n : Fin 8) (i : Fin 64) (j : Fin T) :
    variantWord widths (mapTable φ bits) pub n i j = φ (variantWord widths bits pub n i j) := by
  fin_cases n <;>
    simp [variantWord, rs1_map, rs2_map, rdPre_map, imm_map, ft_map, pcImm_map, pc_map, nextPC_map]

/-- `compareWord` commutes with a ring hom. -/
theorem compareWord_map (n : Fin 3) (i : Fin 64) (j : Fin T) :
    compareWord widths (mapTable φ bits) pub n i j = φ (compareWord widths bits pub n i j) := by
  fin_cases n <;> simp [compareWord, rs1_map, rs2_map, imm_map]

/-- The router source table `source` commutes with a ring hom. -/
theorem source_map (r : LaneRouter) (s : Fin (2 ^ r.sourceBits)) (j : Fin T) :
    source widths (mapTable φ bits) pub r s j = φ (source widths bits pub r s j) := by
  cases r with
  | variant =>
    have hv : variantBits widths (mapTable φ bits) s j = φ (variantBits widths bits s j) :=
      variantBits_map φ widths bits s j
    simp only [source, map_sum, map_mul, map_add, map_indicator, variantWord_map, hv]
  | shift => exact rs2_map φ widths bits pub _ j
  | memory => simp only [source, map_mul, map_add, map_one, map_ofBool, ramRead_map, rdPre_map]
  | compare => simp only [source, map_sum, map_mul, map_add, map_indicator, compareWord_map]
  | branch => simp only [source, map_mul, map_add, map_one, map_ofBool, ft_map, pcImm_map]

/-- The router selector table `select` commutes with a ring hom. -/
theorem select_map (r : LaneRouter) (h : Fin (2 ^ r.selectBits)) (j : Fin T) :
    select widths (mapTable φ bits) pub r h j = φ (select widths bits pub r h j) := by
  cases r with
  | variant => exact variant_map φ widths bits pub _ j
  | branch => simp only [select, map_mul, branch_map, sbTable_map]
  | _ => simp only [select, map_mul, posTable_map, shiftKind_map, accessKind_map, keyKind_map]

/-- The routed witness `routedWitness` commutes with a ring hom. -/
theorem routedWitness_map (route : RouteTensor) (c : Fin 448) (j : Fin T) :
    routedWitness widths (mapTable φ bits) pub route c j =
      φ (routedWitness widths bits pub route c j) := by
  simp only [routedWitness, map_sum, map_add, map_mul, map_indicator, map_ofBool, source_map,
    select_map]

end Map

/-! ## Bitness over a field of characteristic two -/

section Bits

variable {F : Type*} [Field F] [CharP F 2] {T : ℕ} (boolBits : Fin T → Fin 256 → Bool)
  (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- `x` is a bit: $x\in\{0,1\}$. -/
def IsBit {R : Type*} [CommRing R] (x : R) : Prop := x = 0 ∨ x = 1

/-- The ring hom $\mathbb{F}_2\to F$ (`ZMod.castHom`) of a ring `F` of characteristic two. -/
abbrev bitHom : ZMod 2 →+* F := ZMod.castHom (dvd_refl 2) F

/-- The image of an element of $\mathbb{F}_2$ in `F` is a bit. -/
theorem isBit_bitHom (x : ZMod 2) : IsBit (bitHom x : F) := by
  fin_cases x
  · exact Or.inl (map_zero _)
  · exact Or.inr (map_one _)

/-- The embedding of a Boolean table into `F` is the image of its $\mathbb{F}_2$ table
`boolTable boolBits` under `bitHom`. -/
theorem embed_eq_mapTable :
    (fun j y => (ofBool (boolBits j y) : F)) = mapTable bitHom (boolTable boolBits) := by
  funext j y
  exact (map_ofBool bitHom (boolBits j y)).symm

/-- Every committed column of the embedded table is a bit. -/
theorem column_isBit (j : Fin T) (y : ℕ) :
    IsBit (column (fun j y => (ofBool (boolBits j y) : F)) j y) := by
  rw [embed_eq_mapTable, column_map]; exact isBit_bitHom _

/-- Every restored chunk entry $e_{c,v}[j]$ of the embedded table is a bit. -/
theorem chunkEntry_isBit (c : ChunkIndex widths) (v : Fin (2 ^ Layout.chunkWidth widths c))
    (j : Fin T) : IsBit (chunkEntry widths (fun j y => (ofBool (boolBits j y) : F)) c v j) := by
  rw [embed_eq_mapTable, chunkEntry_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{Pos}_d[v,j]$ of the position tables of the embedded table is a bit. -/
theorem posTable_isBit (d : Fin 2) (v : Fin (2 ^ 3)) (j : Fin T) :
    IsBit (posTable (fun j y => (ofBool (boolBits j y) : F)) d v j) := by
  rw [embed_eq_mapTable, posTable_map]; exact isBit_bitHom _

/-- Every entry of the restored mirror chunks of the embedded table is a bit. -/
theorem mirrorChunk_isBit (c : Fin (Layout.constraintChunks widths).length)
    (v : Fin (2 ^ ((Layout.constraintChunks widths)[c]).2)) (j : Fin T) :
    IsBit (mirrorChunk widths (fun j y => (ofBool (boolBits j y) : F)) c v j) := by
  rw [embed_eq_mapTable, mirrorChunk_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{BcRa}[k,j]$ of the bytecode address product is a bit. -/
theorem bcRa_isBit (k : Fin (2 ^ logKBytecode widths)) (j : Fin T) :
    IsBit (bcRa widths (fun j y => (ofBool (boolBits j y) : F)) k j) := by
  rw [embed_eq_mapTable, bcRa_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{RamRa}[k,j]$ of the RAM address product is a bit. -/
theorem ramRa_isBit (k : Fin (2 ^ logKRam widths)) (j : Fin T) :
    IsBit (ramRa widths (fun j y => (ofBool (boolBits j y) : F)) k j) := by
  rw [embed_eq_mapTable, ramRa_map]; exact isBit_bitHom _

/-- Every bit of the fetched `PC` is a bit. -/
theorem pc_isBit (i : Fin 64) (j : Fin T) :
    IsBit (pc widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, pc_map]; exact isBit_bitHom _

/-- Every bit of the fetched `FT` is a bit. -/
theorem ft_isBit (i : Fin 64) (j : Fin T) :
    IsBit (ft widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, ft_map]; exact isBit_bitHom _

/-- Every bit of the fetched `Imm` is a bit. -/
theorem imm_isBit (i : Fin 64) (j : Fin T) :
    IsBit (imm widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, imm_map]; exact isBit_bitHom _

/-- Every bit of the fetched `PCImm` is a bit. -/
theorem pcImm_isBit (i : Fin 64) (j : Fin T) :
    IsBit (pcImm widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, pcImm_map]; exact isBit_bitHom _

/-- Every entry of the fetched `Variant` selector is a bit. -/
theorem variant_isBit (q : Fin (2 ^ 6)) (j : Fin T) :
    IsBit (variant widths (fun j y => (ofBool (boolBits j y) : F)) pub q j) := by
  rw [embed_eq_mapTable, variant_map]; exact isBit_bitHom _

/-- Every entry of the fetched `ShiftKind` selector is a bit. -/
theorem shiftKind_isBit (q : Fin (2 ^ 3)) (j : Fin T) :
    IsBit (shiftKind widths (fun j y => (ofBool (boolBits j y) : F)) pub q j) := by
  rw [embed_eq_mapTable, shiftKind_map]; exact isBit_bitHom _

/-- Every entry of the fetched `AccessKind` selector is a bit. -/
theorem accessKind_isBit (q : Fin (2 ^ 4)) (j : Fin T) :
    IsBit (accessKind widths (fun j y => (ofBool (boolBits j y) : F)) pub q j) := by
  rw [embed_eq_mapTable, accessKind_map]; exact isBit_bitHom _

/-- Every entry of the fetched `KeyKind` selector is a bit. -/
theorem keyKind_isBit (q : Fin (2 ^ 3)) (j : Fin T) :
    IsBit (keyKind widths (fun j y => (ofBool (boolBits j y) : F)) pub q j) := by
  rw [embed_eq_mapTable, keyKind_map]; exact isBit_bitHom _

/-- The fetched `Branch` flag is a bit. -/
theorem branch_isBit (j : Fin T) :
    IsBit (branch widths (fun j y => (ofBool (boolBits j y) : F)) pub j) := by
  rw [embed_eq_mapTable, branch_map]; exact isBit_bitHom _

/-- The fetched `Store` flag is a bit. -/
theorem store_isBit (j : Fin T) :
    IsBit (store widths (fun j y => (ofBool (boolBits j y) : F)) pub j) := by
  rw [embed_eq_mapTable, store_map]; exact isBit_bitHom _

/-- Every entry of the fetched `Rs1Ra` indicator is a bit. -/
theorem rs1Ra_isBit (u : Fin 32) (j : Fin T) :
    IsBit (rs1Ra widths (fun j y => (ofBool (boolBits j y) : F)) pub u j) := by
  rw [embed_eq_mapTable, rs1Ra_map]; exact isBit_bitHom _

/-- Every entry of the fetched `Rs2Ra` indicator is a bit. -/
theorem rs2Ra_isBit (u : Fin 32) (j : Fin T) :
    IsBit (rs2Ra widths (fun j y => (ofBool (boolBits j y) : F)) pub u j) := by
  rw [embed_eq_mapTable, rs2Ra_map]; exact isBit_bitHom _

/-- Every entry of the fetched `RdWa` indicator is a bit. -/
theorem rdWa_isBit (u : Fin 32) (j : Fin T) :
    IsBit (rdWa widths (fun j y => (ofBool (boolBits j y) : F)) pub u j) := by
  rw [embed_eq_mapTable, rdWa_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{RegVal}[k,i,j]$ of the register history is a bit. -/
theorem regVal_isBit (k : Fin 32) (i : Fin 64) (j : Fin T) :
    IsBit (regVal widths (fun j y => (ofBool (boolBits j y) : F)) pub k i j) := by
  rw [embed_eq_mapTable, regVal_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{RamVal}[k,i,j]$ of the RAM history is a bit. -/
theorem ramVal_isBit (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    IsBit (ramVal widths (fun j y => (ofBool (boolBits j y) : F)) pub k i j) := by
  rw [embed_eq_mapTable, ramVal_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{RamFinal}[k,i]$ of the final RAM is a bit. -/
theorem ramFinal_isBit (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    IsBit (ramFinal widths (fun j y => (ofBool (boolBits j y) : F)) pub k i) := by
  rw [embed_eq_mapTable, ramFinal_map]; exact isBit_bitHom _

/-- Every bit of the read word `Rs1` is a bit. -/
theorem rs1_isBit (i : Fin 64) (j : Fin T) :
    IsBit (rs1 widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, rs1_map]; exact isBit_bitHom _

/-- Every bit of the read word `Rs2` is a bit. -/
theorem rs2_isBit (i : Fin 64) (j : Fin T) :
    IsBit (rs2 widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, rs2_map]; exact isBit_bitHom _

/-- Every bit of the old destination word `RdPre` is a bit. -/
theorem rdPre_isBit (i : Fin 64) (j : Fin T) :
    IsBit (rdPre widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, rdPre_map]; exact isBit_bitHom _

/-- Every bit of the RAM read word `RamRead` is a bit. -/
theorem ramRead_isBit (i : Fin 64) (j : Fin T) :
    IsBit (ramRead widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, ramRead_map]; exact isBit_bitHom _

/-- Every bit of the successor word `NextPC` is a bit. -/
theorem nextPC_isBit (i : Fin 64) (j : Fin T) :
    IsBit (nextPC widths (fun j y => (ofBool (boolBits j y) : F)) pub i j) := by
  rw [embed_eq_mapTable, nextPC_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{Source}_r[s,j]$ of every router source table is a bit. -/
theorem source_isBit (r : LaneRouter) (s : Fin (2 ^ r.sourceBits)) (j : Fin T) :
    IsBit (source widths (fun j y => (ofBool (boolBits j y) : F)) pub r s j) := by
  rw [embed_eq_mapTable, source_map]; exact isBit_bitHom _

/-- Every entry $\mathrm{Select}_r[h,j]$ of every router selector table is a bit. -/
theorem select_isBit (r : LaneRouter) (h : Fin (2 ^ r.selectBits)) (j : Fin T) :
    IsBit (select widths (fun j y => (ofBool (boolBits j y) : F)) pub r h j) := by
  rw [embed_eq_mapTable, select_map]; exact isBit_bitHom _

/-- Every entry $Z[c,j]$ of the routed witness is a bit, for every route tensor. -/
theorem routedWitness_isBit (route : RouteTensor) (c : Fin 448) (j : Fin T) :
    IsBit (routedWitness widths (fun j y => (ofBool (boolBits j y) : F)) pub route c j) := by
  rw [embed_eq_mapTable, routedWitness_map]; exact isBit_bitHom _

end Bits

end BinaryJoltQed.Protocol.Tables
