import BinaryJoltQed.Protocol.Constraints.Entries

/-!
# Constraint entries: entries that hold by definition

The entries that hold for every table by definition (`initialMemory_holds`, `pcSuccessor_holds`),
and the one-hot entries restated through the mirror residual and the decoded indices.

The conventions are those of `Protocol/Constraints.lean`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)
open Tables (PublicRows logKRam logKBytecode RouteTensor)
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts Configuration Variant)

/-! ## Entries that hold by definition, and one-hot chunks through the mirror residual -/

section Facts

variable {T : ℕ}

/-- `InitialMemory` holds for every table: at cycle zero no earlier cycle contributes to
`Tables.regVal` or `Tables.ramVal`, which leaves zero and $M_0$. -/
theorem initialMemory_holds {R : Type*} [CommRing R] (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : InitialMemory widths bits pub := by
  intro j hj
  have hl : ∀ l : Fin T, ¬ l < j := fun l h => by
    rw [Fin.lt_def, hj] at h
    exact Nat.not_lt_zero _ h
  refine ⟨fun k i => ?_, fun k i => ?_⟩ <;> simp [Tables.regVal, Tables.ramVal, hl]

/-- `PcSuccessor` holds for every table in characteristic two: before the last cycle both sides
are the next fetched PC, and at the last cycle both sides vanish because
$\mathrm{final}_i+\mathrm{final}_i=0$. -/
theorem pcSuccessor_holds {R : Type*} [CommRing R] [CharP R 2] (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → R) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    PcSuccessor widths bits pub := by
  intro i j
  unfold Tables.nextPC
  by_cases h1 : j.val + 1 < T
  · have hT : j.val + 1 ≠ T := by omega
    rw [dite_eq_left h1, ite_eq_right hT, add_zero, Finset.sum_eq_single ⟨j.val + 1, h1⟩]
    · simp
    · intro l _ hl
      have : l.val ≠ j.val + 1 := fun h => hl (Fin.ext h)
      simp [this]
    · simp
  · have hT : j.val + 1 = T := by omega
    rw [dite_eq_right h1, ite_eq_left hT, CharTwo.add_self_eq_zero]
    refine Finset.sum_eq_zero fun l _ => ?_
    have : l.val ≠ j.val + 1 := by omega
    simp [this]

/-- The restored vectors of chunk `c` as the table family of `OneHotMirror.batchedResidual`: cycle
and digit indexed by their bits, through `finFunctionFinEquiv`. Batch `reduce.cycles`
(`ChunkMirror`) forms the batched mirror residual of this family. -/
def mirrorFamily {F : Type*} [Field F] {logT : ℕ} (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (c : Fin (Layout.constraintChunks widths).length) :
    (Fin logT → Fin 2) → (Fin ((Layout.constraintChunks widths)[c]).2 → Fin 2) → F :=
  fun j v => Tables.mirrorChunk widths bits c (finFunctionFinEquiv v) (finFunctionFinEquiv j)

/-- `ChunksOneHot` is equivalent to the vanishing of the batched mirror residual of every
chunk (`OneHotMirror.batchedResidual_eq_zero_iff`), over a field of characteristic two with
$T=2^{\mathit{logT}}$. Batch `reduce.cycles` checks a weighted combination at sampled points
(`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic`). -/
theorem chunksOneHot_iff_mirrorResidual {F : Type*} [Field F] [CharP F 2] {logT : ℕ}
    (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F) :
    ChunksOneHot widths bits ↔ ∀ c, OneHotMirror.batchedResidual (mirrorFamily widths bits c) = 0 := by
  simp only [OneHotMirror.batchedResidual_eq_zero_iff]
  constructor
  · intro h c j
    obtain ⟨v, hv⟩ := h c (finFunctionFinEquiv j)
    refine ⟨finFunctionFinEquiv.symm v, funext fun w => ?_⟩
    simp [mirrorFamily, OneHotMirror.indicator, hv, Equiv.eq_symm_apply]
  · intro h c j
    obtain ⟨u, hu⟩ := h c (finFunctionFinEquiv.symm j)
    refine ⟨finFunctionFinEquiv u, fun w => ?_⟩
    have := congrFun hu (finFunctionFinEquiv.symm w)
    simpa [mirrorFamily, OneHotMirror.indicator, Equiv.symm_apply_eq] using this

/-- `RegisterReads` is equivalent to the one-hotness of the three fetched register indicators
at every cycle: the read words are the indicator-weighted sums that batch `memory.read` checks
(`Tables.rs1`, `Tables.rs2`, `Tables.rdPre`), and under one-hot indicators each sum is the
selected register's value. -/
theorem registerReads_iff_oneHot {R : Type*} [CommRing R] (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → R) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    RegisterReads widths bits pub ↔ ∀ j : Fin T, ∃ r₁ r₂ rd : Fin 32,
      (∀ u, Tables.rs1Ra widths bits pub u j = if u = r₁ then 1 else 0) ∧
      (∀ u, Tables.rs2Ra widths bits pub u j = if u = r₂ then 1 else 0) ∧
      (∀ u, Tables.rdWa widths bits pub u j = if u = rd then 1 else 0) := by
  constructor
  · intro h j
    obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, -⟩ := h j
    exact ⟨r₁, r₂, rd, h₁, h₂, h₃⟩
  · intro h j
    obtain ⟨r₁, r₂, rd, h₁, h₂, h₃⟩ := h j
    refine ⟨r₁, r₂, rd, h₁, h₂, h₃, fun i => ⟨?_, ?_, ?_⟩⟩ <;>
      simp [Tables.rs1, Tables.rs2, Tables.rdPre, h₁, h₂, h₃]

/-- On a Boolean table whose RAM chunks are one-hot at cycle `j`, the RAM address product
selects the index that Rust's parity decoder reads (`Layout.ramIndex`, Rust
`Layout::ram_index`, `crates/binary-jolt-arith/src/layout.rs::ram_index`, which reads bit `i` of a
chunk's digit as the parity of its stored indicators under mask `i`, `layout.rs::index`): that
index is below $2^a$ and $\mathrm{RamRa}[k,j]=[k=k_j]$. Hence `RamWordSelected` holds at `j`
with $k_j$ the decoded index. -/
theorem ramWordSelected_ramIndex {R : Type*} [CommRing R] [CharP R 2] (widths : ChunkWidths)
    (boolBits : Fin T → Fin 256 → Bool) (j : Fin T)
    (hot : ∀ c ∈ Layout.ramChunks widths, Tables.OneHot (boolBits j) c.1 c.2) :
    ∃ h : Layout.ramIndex widths (boolBits j) < 2 ^ logKRam widths, ∀ k : Fin (2 ^ logKRam widths),
      Tables.ramRa widths (fun j y => (Tables.ofBool (boolBits j y) : R)) k j =
        if k = ⟨_, h⟩ then 1 else 0 :=
  ⟨Tables.ramIndex_lt widths (boolBits j) hot, fun k => by
    rw [Tables.ramRa_oneHot widths boolBits j hot]
    simp [Fin.ext_iff]⟩

/-- On a Boolean table whose bytecode chunks are one-hot at cycle `j`, every bytecode fetch
evaluates the public row function at the index that Rust's parity decoder reads
(`Layout.bytecodeIndex`, Rust `Layout::bytecode_index`,
`crates/binary-jolt-arith/src/layout.rs::bytecode_index`, through the parity loop of
`Layout::index`, `layout.rs::index`): that index is below $2^b$ and
$\sum_k\mathrm{BcRa}[k,j]f(k)=f(k_j)$ for every row function `f`, in particular for the fetched
fields `Tables.pc`, `Tables.imm` and the selectors. Hence `BytecodeRowSelected` holds at `j` with
$k_j$ the decoded index. -/
theorem bytecodeRowSelected_bytecodeIndex {R : Type*} [CommRing R] [CharP R 2]
    (widths : ChunkWidths)
    (boolBits : Fin T → Fin 256 → Bool) (j : Fin T)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, Tables.OneHot (boolBits j) c.1 c.2) :
    ∃ h : Layout.bytecodeIndex widths (boolBits j) < 2 ^ logKBytecode widths,
      ∀ f : Fin (2 ^ logKBytecode widths) → R,
        Tables.fetch widths (fun j y => (Tables.ofBool (boolBits j y) : R)) f j = f ⟨_, h⟩ := by
  refine ⟨Tables.bytecodeIndex_lt widths (boolBits j) hot, fun f => ?_⟩
  simp only [Tables.fetch, Tables.bcRa_oneHot widths boolBits j hot, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_eq_single ⟨_, Tables.bytecodeIndex_lt widths (boolBits j) hot⟩]
  · simp
  · intro b _ hb
    rw [ite_eq_right fun he => hb (Fin.ext he)]
  · simp

end Facts

end BinaryJoltQed.Protocol
