import BinaryJoltQed.Run.Sound.Words
import BinaryJoltQed.Run.Statements

/-!
# Soundness of the extractor: from the field to $\mathbb{F}_2$

`SoundPremises` states the constraint entries on a table over a field `F` of characteristic two.
`extract` reads the table as a Boolean table (`boolOf`) and evaluates the tables of
`Protocol/Tables.lean` over $\mathbb{F}_2$. This file moves the entries that soundness uses to
$\mathbb{F}_2$: `boolPremises_of_sound` derives `BoolPremises`, the facts about the Boolean
table that the cycle-by-cycle argument uses, from `SoundPremises`.

`LaneRowsHold` gives a Boolean table `B` whose embedding is the committed table; `boolOf` reads
`B` back (`boolOf_embed`). The embedding is the image of the $\mathbb{F}_2$ table under the
injective ring hom `Tables.bitHom` (`Tables.embed_eq_mapTable`), and every table commutes with
it (the `_map` theorems of `Protocol/Constraints/Bitness.lean`). Hence an equation between
tables over `F` holds over $\mathbb{F}_2$.
-/

open scoped BigOperators

namespace BinaryJoltQed.Run.Sound

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol (ConstraintEquations RowsEncoded FinalRowHalts RegisterReads boolTable
  laneWitness)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool wordBit mapTable bitHom)

/-- The facts about the Boolean table `B` over $\mathbb{F}_2$ (`boolTable B`) and the public data
that the cycle-by-cycle soundness argument uses. -/
structure BoolPremises {T : ℕ} (widths : ChunkWidths) (B : Fin T → Fin 256 → Bool)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word) (panic : Bool)
    (prog : Program) : Prop where
  /-- There is a cycle. -/
  pos : 0 < T
  /-- The RAM exponent is at most 64. -/
  ramExp : logKRam widths ≤ 64
  /-- The public rows satisfy the packed-row identities. -/
  encoded : RowsEncoded lowestAddress pub
  /-- The program is aligned. -/
  aligned : prog.Aligned
  /-- The program lists no M instruction. -/
  admits : prog.Admits false
  /-- Every valid row is an instruction of the program. -/
  lists : ListsProgram prog lowestAddress pub
  /-- The lane rows hold at every cycle. -/
  holds : ∀ j, Lane.Holds (laneWitness B widths pub lowestAddress j)
  /-- Every chunk is one-hot at every cycle. -/
  oneHot : ∀ j, ∀ c ∈ Protocol.Layout.constraintChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2
  /-- The register indicators are one-hot and the read words are the register history. -/
  regReads : RegisterReads widths (boolTable B) pub
  /-- Register zero holds zero. -/
  regZero : ∀ j i, Protocol.Tables.regVal widths (boolTable B) pub 0 i j = 0
  /-- One RAM word is selected and read at every cycle. -/
  ramAccess : ∀ j, ∃ k : Fin (2 ^ logKRam widths),
    (∀ k', Protocol.Tables.ramRa widths (boolTable B) k' j = if k' = k then 1 else 0) ∧
    ∀ i, Protocol.Tables.ramRead widths (boolTable B) pub i j =
      Protocol.Tables.ramVal widths (boolTable B) pub k i j
  /-- The PC fetched at cycle zero is the entry PC. -/
  entry : ∀ i, Protocol.Tables.pc widths (boolTable B) pub i ⟨0, pos⟩ = wordBit pub.entry i
  /-- The final RAM agrees with the public I/O words under the mask. -/
  outputs : ∀ k, pub.ioMask k = true → ∀ i,
    Protocol.Tables.ramFinal widths (boolTable B) pub k i = wordBit (pub.valIo k) i
  /-- The final row is a valid halt row of the selected kind. -/
  final : FinalRowHalts widths pub panic

section Transfer

variable {F : Type} [Field F] [CharP F 2]

/-- `bitHom` is injective. -/
theorem bitHom_injective : Function.Injective (bitHom : ZMod 2 →+* F) :=
  (bitHom : ZMod 2 →+* F).injective

omit [CharP F 2] in
/-- `boolOf` reads the embedding of a Boolean table back as the table. -/
theorem boolOf_embed [DecidableEq F] {T : ℕ} (B : Fin T → Fin 256 → Bool) :
    boolOf (fun j c => (ofBool (B j c) : F)) = B := by
  funext j c
  unfold boolOf
  cases h : B j c <;> simp [Protocol.Tables.ofBool, h]

/-- A chunk whose restored vector is an indicator stores at most one set column. -/
theorem oneHot_of_chunksOneHot {T : ℕ} (widths : ChunkWidths) (B : Fin T → Fin 256 → Bool)
    (hot : Protocol.ChunksOneHot widths (boolTable B)) (j : Fin T) :
    ∀ c ∈ Protocol.Layout.constraintChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2 := by
  intro c hc
  obtain ⟨n, hn, rfl⟩ := List.mem_iff_getElem.mp hc
  obtain ⟨v, hv⟩ := hot ⟨n, hn⟩ j
  have key : ∀ v₁, 1 ≤ v₁ → (h : v₁ < 2 ^ ((Protocol.Layout.constraintChunks widths)[n]).2) →
      Protocol.Layout.readColumn (B j) ((Protocol.Layout.constraintChunks widths)[n].1 + v₁ - 1) =
        true → (⟨v₁, h⟩ : Fin _) = v := by
    intro v₁ h₁ h hr
    have e := hv ⟨v₁, h⟩
    have hcol := Protocol.Tables.column_ofBool (R := ZMod 2) B j
      ((Protocol.Layout.constraintChunks widths)[n].1 + v₁ - 1)
    unfold Protocol.Tables.mirrorChunk Protocol.Tables.restoredEntry at e
    simp only [show v₁ ≠ 0 by omega, ↓reduceIte] at e
    have e' : Protocol.Tables.column (boolTable B) j
        ((Protocol.Layout.constraintChunks widths)[n].1 + v₁ - 1) = 1 := by
      rw [show boolTable B = fun j y => (ofBool (B j y) : ZMod 2) from rfl, hcol, hr]; rfl
    by_contra hne
    simp only [hne, ↓reduceIte] at e
    have : (1 : ZMod 2) = 0 := by
      rw [← e', ← e]; rfl
    exact one_ne_zero this
  intro v₁ v₂ h₁ h₁' h₂ h₂' r₁ r₂
  have e₁ := key v₁ h₁ h₁' r₁
  have e₂ := key v₂ h₂ h₂' r₂
  exact congrArg Fin.val (e₁.trans e₂.symm)

variable [DecidableEq F] {logT : ℕ} {widths : ChunkWidths} {bits : Fin (2 ^ logT) → Fin 256 → F}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {lowestAddress : Word} {panic : Bool}
  {prog : Program}

/-- **The premises over $\mathbb{F}_2$.** Under `SoundPremises`, the Boolean table that
`extract` reads satisfies `BoolPremises`. -/
theorem boolPremises_of_sound (h : SoundPremises widths bits pub lowestAddress panic prog) :
    BoolPremises widths (boolOf bits) pub lowestAddress panic prog := by
  obtain ⟨r₆, claimedRow, hc⟩ := h.constraints
  obtain ⟨B, hB, hholds⟩ := hc.spartanOuter.laneRows
  have hbits : bits = mapTable bitHom (boolTable B) :=
    (funext fun j => funext fun c => hB j c).trans (Protocol.Tables.embed_eq_mapTable B)
  have hbool : boolOf bits = B := by
    rw [show bits = fun j c => (ofBool (B j c) : F) from funext fun j => funext fun c => hB j c]
    exact boolOf_embed B
  rw [hbool]
  have inj := bitHom_injective (F := F)
  have hind : ∀ {n : ℕ} (u r : Fin n),
      ((if u = r then 1 else 0 : F)) = bitHom (if u = r then 1 else 0 : ZMod 2) := fun u r =>
    (Protocol.Tables.map_indicator bitHom (u = r)).symm
  have hmirror : Protocol.ChunksOneHot widths (boolTable B) := by
    intro c j
    obtain ⟨v, hv⟩ := hc.reduceCycles.chunksOneHot c j
    refine ⟨v, fun w => inj ?_⟩
    rw [← Protocol.Tables.mirrorChunk_map, ← hbits, hv w, hind]
  refine
    { pos := Nat.two_pow_pos logT
      ramExp := by have := h.dims.ram.2; omega
      encoded := h.encoded
      aligned := h.aligned
      admits := h.admits
      lists := h.lists
      holds := hholds
      oneHot := oneHot_of_chunksOneHot widths B hmirror
      regReads := ?_
      regZero := ?_
      ramAccess := ?_
      entry := ?_
      outputs := ?_
      final := hc.memoryBytecode.finalRow }
  · rw [Protocol.registerReads_iff_oneHot]
    intro j
    obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, -⟩ := hc.routerCycles.registerReads j
    refine ⟨r₁, r₂, rd, fun u => inj ?_, fun u => inj ?_, fun u => inj ?_⟩
    · rw [← Protocol.Tables.rs1Ra_map, ← hbits, h₁ u, hind]
    · rw [← Protocol.Tables.rs2Ra_map, ← hbits, h₂ u, hind]
    · rw [← Protocol.Tables.rdWa_map, ← hbits, h₃ u, hind]
  · intro j i
    apply inj
    rw [← Protocol.Tables.regVal_map, ← hbits, (hc.routerCycles.registerWrite j).1 i, map_zero]
  · intro j
    obtain ⟨k, hk, hr⟩ := hc.routerCycles.ramAccess j
    refine ⟨k, fun k' => inj ?_, fun i => inj ?_⟩
    · rw [← Protocol.Tables.ramRa_map, ← hbits, hk k', hind]
    · rw [← Protocol.Tables.ramRead_map, ← Protocol.Tables.ramVal_map, ← hbits, (hr i).1]
  · intro i
    apply inj
    rw [← Protocol.Tables.pc_map, ← hbits, Protocol.Tables.map_wordBit]
    exact hc.memoryBytecode.entryPc i
  · intro k hk i
    apply inj
    have e := hc.memoryRead.outputs k i
    simp only [Protocol.Tables.ioMask, hk, Protocol.Tables.ofBool, ↓reduceIte, one_mul, CharTwo.add_eq_zero] at e
    rw [← Protocol.Tables.ramFinal_map, ← hbits, Protocol.Tables.map_wordBit, e]
    rfl

end Transfer

end BinaryJoltQed.Run.Sound
