import BinaryJoltQed.Run.Extract

/-!
# Completeness: decoding the committed row

`committedRow` (`Run/Extract.lean`) writes the honest source parts of a cycle and the fetched
bytecode row into the column map of `Protocol/Tables/Layout.lean`. This file shows that the
decoders read them back: every chunk of the row is one-hot (`committedRow_oneHot`), the
position, RAM index and bytecode index decode to the recorded values, and `Protocol.laneParts`
of a table whose row is `committedRow widths k parts` is `parts` (`laneParts_committedRow`).

The chunk argument is generic. `Encodes row cs x` says that the stored indicators of the chunks
`cs` in `row` are the one-hot digits of `x`. It gives one-hot chunks and `indexOf row cs = x`
(`Encodes.oneHot`, `Encodes.indexOf_eq`). A row whose set chunk columns are those of
`chunkColumns cs x` encodes `x` on `cs` when no two (chunk, digit) pairs share a column
(`Separated`, `encodes_of_mem`).
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Bytecode (SourceParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths ChunkIndex readColumn indexOf)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## Encoded chunks -/

/-- The stored indicators of the chunks `cs` (`(start, width)`, least significant first) in
`row` are the one-hot digits of `x`: in chunk `(s, w)`, the indicator of digit $v\ge1$ (column
$s+v-1$) is set exactly when $v$ is the chunk's digit $x \bmod 2^w$, and the remaining chunks
encode $\lfloor x/2^w\rfloor$. -/
def Encodes (row : Fin Protocol.Layout.width → Bool) : List (ℕ × ℕ) → ℕ → Prop
  | [], _ => True
  | (s, w) :: cs, x =>
    (∀ v, 1 ≤ v → v < 2 ^ w → (readColumn row (s + v - 1) = true ↔ v = x % 2 ^ w)) ∧
      Encodes row cs (x / 2 ^ w)

/-- Encoded chunks are one-hot. -/
theorem Encodes.oneHot {row : Fin Protocol.Layout.width → Bool} :
    ∀ {cs : List (ℕ × ℕ)} {x : ℕ}, Encodes row cs x → ∀ c ∈ cs, Protocol.Tables.OneHot row c.1 c.2
  | [], _, _, c, hc => by simp at hc
  | (s, w) :: cs, x, ⟨h, hcs⟩, c, hc => by
    rcases List.mem_cons.mp hc with rfl | hc
    · intro v₁ v₂ h₁ h₁' h₂ h₂' r₁ r₂
      rw [(h v₁ h₁ h₁').mp r₁, (h v₂ h₂ h₂').mp r₂]
    · exact Encodes.oneHot hcs c hc

/-- The digit that `Layout.digit` reads from an encoded chunk is the chunk's digit. -/
theorem digit_of_encodes {row : Fin Protocol.Layout.width → Bool} {s w x : ℕ}
    (h : ∀ v, 1 ≤ v → v < 2 ^ w → (readColumn row (s + v - 1) = true ↔ v = x % 2 ^ w)) :
    Protocol.Layout.digit row s w = x % 2 ^ w := by
  have hlt : x % 2 ^ w < 2 ^ w := Nat.mod_lt _ (Nat.two_pow_pos w)
  have hot : Protocol.Tables.OneHot row s w := by
    intro v₁ v₂ h₁ h₁' h₂ h₂' r₁ r₂
    rw [(h v₁ h₁ h₁').mp r₁, (h v₂ h₂ h₂').mp r₂]
  by_cases hd : 1 ≤ x % 2 ^ w
  · exact Protocol.Tables.digit_eq_of_set row s w hot _ ⟨hd, hlt, (h _ hd hlt).mpr rfl⟩
  · rw [Protocol.Tables.digit_eq_of_unset row s w fun v h₁ h₂ hr => by
      have := (h v h₁ h₂).mp hr
      omega]
    omega

/-- An index below the chunks' range decodes from its encoding. -/
theorem Encodes.indexOf_eq {row : Fin Protocol.Layout.width → Bool} :
    ∀ {cs : List (ℕ × ℕ)} {x : ℕ}, Encodes row cs x → x < 2 ^ (cs.map Prod.snd).sum →
      indexOf row cs = x
  | [], x, _, hx => by simp at hx; simp [indexOf, hx]
  | (s, w) :: cs, x, ⟨h, hcs⟩, hx => by
    have hx' : x / 2 ^ w < 2 ^ (cs.map Prod.snd).sum := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos w), ← Nat.pow_add, Nat.add_comm]
      simpa using hx
    simp only [indexOf]
    rw [digit_of_encodes h, Encodes.indexOf_eq hcs hx', Nat.mod_add_div]

/-! ## Separated chunks -/

/-- No column of chunk `a` is a column of chunk `b`: $s_a+v_a-1\ne s_b+v_b-1$ for all stored
digits $1\le v_a<2^{w_a}$ and $1\le v_b<2^{w_b}$. -/
def ColumnsDisjoint (a b : ℕ × ℕ) : Prop :=
  ∀ v₁ v₂, 1 ≤ v₁ → v₁ < 2 ^ a.2 → 1 ≤ v₂ → v₂ < 2 ^ b.2 → a.1 + v₁ - 1 ≠ b.1 + v₂ - 1

/-- The chunks of `cs` occupy pairwise disjoint columns. Chunks of width zero store nothing, so
they may repeat. -/
def Separated (cs : List (ℕ × ℕ)) : Prop := cs.Pairwise ColumnsDisjoint

/-- Every column of `chunkColumns cs x` is a stored digit column of a chunk of `cs`. -/
theorem mem_chunkColumns {y : ℕ} :
    ∀ {cs : List (ℕ × ℕ)} {x : ℕ}, y ∈ chunkColumns cs x →
      ∃ c ∈ cs, ∃ v, 1 ≤ v ∧ v < 2 ^ c.2 ∧ y = c.1 + v - 1
  | [], _, hy => by simp [chunkColumns] at hy
  | (s, w) :: cs, x, hy => by
    simp only [chunkColumns, List.mem_append] at hy
    rcases hy with hy | hy
    · split at hy
      · simp at hy
      · rw [List.mem_singleton] at hy
        exact ⟨(s, w), List.mem_cons_self, x % 2 ^ w, by omega,
          Nat.mod_lt _ (Nat.two_pow_pos w), hy⟩
    · obtain ⟨c, hc, v, h⟩ := mem_chunkColumns hy
      exact ⟨c, List.mem_cons_of_mem _ hc, v, h⟩

/-- A column of chunk `c` lies in the columns of chunks `cs` only if `c` shares a column with
one of them. -/
theorem not_mem_chunkColumns {c : ℕ × ℕ} {v : ℕ} (hv : 1 ≤ v) (hv' : v < 2 ^ c.2)
    {cs : List (ℕ × ℕ)} (hd : ∀ b ∈ cs, ColumnsDisjoint c b) (x : ℕ) :
    c.1 + v - 1 ∉ chunkColumns cs x := by
  intro hy
  obtain ⟨b, hb, v', h₁, h₂, he⟩ := mem_chunkColumns hy
  exact hd b hb v v' hv hv' h₁ h₂ he

/-- A column of chunk `c` lies in the columns of chunks `cs` only if `c` shares a column with
one of them (the symmetric form). -/
theorem not_mem_chunkColumns' {c : ℕ × ℕ} {v : ℕ} (hv : 1 ≤ v) (hv' : v < 2 ^ c.2)
    {cs : List (ℕ × ℕ)} (hd : ∀ b ∈ cs, ColumnsDisjoint b c) (x : ℕ) :
    c.1 + v - 1 ∉ chunkColumns cs x := by
  intro hy
  obtain ⟨b, hb, v', h₁, h₂, he⟩ := mem_chunkColumns hy
  exact hd b hb v' v h₁ h₂ hv hv' he.symm

/-- On separated chunks, a row whose stored indicators are the members of `chunkColumns cs x`
encodes `x`. -/
theorem encodes_of_mem (row : Fin Protocol.Layout.width → Bool) :
    ∀ (cs : List (ℕ × ℕ)) (x : ℕ), Separated cs →
      (∀ c ∈ cs, ∀ v, 1 ≤ v → v < 2 ^ c.2 →
        (readColumn row (c.1 + v - 1) = true ↔ c.1 + v - 1 ∈ chunkColumns cs x)) →
      Encodes row cs x
  | [], _, _, _ => trivial
  | (s, w) :: cs, x, hsep, h => by
    rw [Separated, List.pairwise_cons] at hsep
    obtain ⟨hhead, htail⟩ := hsep
    have hlt : x % 2 ^ w < 2 ^ w := Nat.mod_lt _ (Nat.two_pow_pos w)
    refine ⟨fun v hv hv' => ?_, encodes_of_mem row cs _ htail fun c hc v hv hv' => ?_⟩
    · rw [h (s, w) List.mem_cons_self v hv hv']
      simp only [chunkColumns, List.mem_append]
      have hn := not_mem_chunkColumns (c := (s, w)) hv hv' hhead (x / 2 ^ w)
      constructor
      · rintro (hy | hy)
        · split at hy
          · simp at hy
          · rw [List.mem_singleton] at hy
            omega
        · exact absurd hy hn
      · intro he
        left
        have hd : ¬ x % 2 ^ w = 0 := by omega
        simp only [hd, ↓reduceIte, List.mem_singleton]
        omega
    · rw [h c (List.mem_cons_of_mem _ hc) v hv hv']
      simp only [chunkColumns, List.mem_append]
      constructor
      · rintro (hy | hy)
        · split at hy
          · simp at hy
          · rw [List.mem_singleton] at hy
            exact absurd hy.symm (hhead c hc _ v (by omega) hlt hv hv')
        · exact hy
      · exact Or.inr

/-! ## The chunks of a layout -/

/-- The first column of position chunk 0. -/
theorem posChunkStart_zero : Protocol.Layout.posChunkStart 0 = 66 := rfl

/-- The first column of position chunk 1. -/
theorem posChunkStart_one : Protocol.Layout.posChunkStart 1 = 73 := rfl

/-- The width of RAM chunk `i` in placement order. -/
theorem chunkWidth_ramChunk (widths : ChunkWidths) (i : Fin widths.ram.length) :
    Protocol.Layout.chunkWidth widths (Protocol.Layout.ramChunk widths i) = widths.ram[i] := by
  show (widths.ram ++ widths.bytecode)[i.val]'(by simp; omega) = widths.ram[i.val]
  exact List.getElem_append_left i.isLt

/-- The width of bytecode chunk `i` in placement order. -/
theorem chunkWidth_bytecodeChunk (widths : ChunkWidths) (i : Fin widths.bytecode.length) :
    Protocol.Layout.chunkWidth widths (Protocol.Layout.bytecodeChunk widths i) =
      widths.bytecode[i] := by
  show (widths.ram ++ widths.bytecode)[widths.ram.length + i.val]'(by simp) =
    widths.bytecode[i.val]
  rw [List.getElem_append_right (by omega)]
  simp

/-- The RAM and bytecode chunks of a layout are its placed chunks, with their starts and widths
in placement order. -/
theorem mem_addressChunks {widths : ChunkWidths} {c : ℕ × ℕ}
    (hc : c ∈ Protocol.Layout.ramChunks widths ++ Protocol.Layout.bytecodeChunks widths) :
    ∃ i : ChunkIndex widths, c = (Protocol.Layout.chunkStart widths i,
      Protocol.Layout.chunkWidth widths i) := by
  simp only [List.mem_append, Protocol.Layout.ramChunks, Protocol.Layout.bytecodeChunks,
    List.mem_map, List.mem_finRange, true_and] at hc
  rcases hc with ⟨i, rfl⟩ | ⟨i, rfl⟩
  · exact ⟨Protocol.Layout.ramChunk widths i, by rw [chunkWidth_ramChunk]⟩
  · exact ⟨Protocol.Layout.bytecodeChunk widths i, by rw [chunkWidth_bytecodeChunk]⟩

/-- Two different placed chunks occupy disjoint columns. -/
theorem columnsDisjoint_chunkIndex {widths : ChunkWidths} {i j : ChunkIndex widths}
    (hij : i ≠ j) :
    ColumnsDisjoint (Protocol.Layout.chunkStart widths i, Protocol.Layout.chunkWidth widths i)
      (Protocol.Layout.chunkStart widths j, Protocol.Layout.chunkWidth widths j) := by
  intro v₁ v₂ h₁ h₁' h₂ h₂' he
  exact hij ((Protocol.Layout.chunkColumn_injective widths).1 i j v₁ v₂ ⟨h₁, h₁'⟩ ⟨h₂, h₂'⟩
    he).1

/-- Every column of a placed chunk is at or after column 81. -/
theorem fixedColumns_le_of_addressChunk {widths : ChunkWidths} {c : ℕ × ℕ}
    (hc : c ∈ Protocol.Layout.ramChunks widths ++ Protocol.Layout.bytecodeChunks widths) {v : ℕ}
    (hv : 1 ≤ v) (hv' : v < 2 ^ c.2) : 81 ≤ c.1 + v - 1 := by
  obtain ⟨i, rfl⟩ := mem_addressChunks hc
  exact (Protocol.Layout.chunkColumn_injective widths).2 i v ⟨hv, hv'⟩

/-- On an admissible layout every column of a placed chunk is below 256. -/
theorem lt_width_of_addressChunk {widths : ChunkWidths} (hadm : Protocol.Layout.Admissible widths)
    {c : ℕ × ℕ}
    (hc : c ∈ Protocol.Layout.ramChunks widths ++ Protocol.Layout.bytecodeChunks widths) {v : ℕ}
    (hv : 1 ≤ v) (hv' : v < 2 ^ c.2) : c.1 + v - 1 < 256 := by
  obtain ⟨i, rfl⟩ := mem_addressChunks hc
  exact Protocol.Layout.chunkColumn_lt_width widths hadm i v ⟨hv, hv'⟩

/-- The RAM chunks come before the bytecode chunks in placement order, each list in order. -/
theorem addressChunks_separated (widths : ChunkWidths) :
    Separated (Protocol.Layout.ramChunks widths ++ Protocol.Layout.bytecodeChunks widths) := by
  unfold Separated Protocol.Layout.ramChunks Protocol.Layout.bytecodeChunks
  rw [List.pairwise_append, List.pairwise_map, List.pairwise_map]
  refine ⟨(List.pairwise_lt_finRange _).imp fun {i j} hij => ?_,
    (List.pairwise_lt_finRange _).imp fun {i j} hij => ?_, ?_⟩
  · have h := columnsDisjoint_chunkIndex (widths := widths)
      (i := Protocol.Layout.ramChunk widths i) (j := Protocol.Layout.ramChunk widths j)
      (fun he => by
        simp only [Protocol.Layout.ramChunk, Fin.ext_iff] at he
        exact absurd he (Nat.ne_of_lt hij))
    rwa [chunkWidth_ramChunk, chunkWidth_ramChunk] at h
  · have h := columnsDisjoint_chunkIndex (widths := widths)
      (i := Protocol.Layout.bytecodeChunk widths i) (j := Protocol.Layout.bytecodeChunk widths j)
      (fun he => by
        simp only [Protocol.Layout.bytecodeChunk, Fin.ext_iff] at he
        exact absurd he (by omega))
    rwa [chunkWidth_bytecodeChunk, chunkWidth_bytecodeChunk] at h
  · simp only [List.mem_map, List.mem_finRange, true_and]
    rintro _ ⟨i, rfl⟩ _ ⟨j, rfl⟩
    have h := columnsDisjoint_chunkIndex (widths := widths)
      (i := Protocol.Layout.ramChunk widths i) (j := Protocol.Layout.bytecodeChunk widths j)
      (fun he => by
        simp only [Protocol.Layout.ramChunk, Protocol.Layout.bytecodeChunk, Fin.ext_iff] at he
        omega)
    rwa [chunkWidth_ramChunk, chunkWidth_bytecodeChunk] at h

/-- The position chunks, then the RAM and bytecode chunks, occupy disjoint columns. -/
theorem allChunks_separated (widths : ChunkWidths) :
    Separated (Protocol.Layout.posChunks ++ Protocol.Layout.ramChunks widths ++
      Protocol.Layout.bytecodeChunks widths) := by
  rw [List.append_assoc]
  unfold Separated
  rw [List.pairwise_append]
  refine ⟨?_, addressChunks_separated widths, ?_⟩
  · simp only [Protocol.Layout.posChunks, posChunkStart_zero, posChunkStart_one, List.pairwise_pair]
    intro v₁ v₂ _ h₁ _ _
    simp only at h₁ ⊢
    omega
  · intro a ha b hb v₁ v₂ h₁ h₁' h₂ h₂' he
    have hb' := fixedColumns_le_of_addressChunk hb h₂ h₂'
    simp only [Protocol.Layout.posChunks, posChunkStart_zero, posChunkStart_one, List.mem_cons,
      List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl <;> simp only at h₁' he <;> omega

/-! ## The committed row -/

/-- The digit columns of the honest committed row: a column of the position, RAM or bytecode
chunks is set exactly when it lies in `chunkColumns` of its chunk list. -/
theorem readColumn_committedRow_chunk (widths : ChunkWidths) (k : ℕ) (parts : SourceParts)
    {y : ℕ} (h66 : 66 ≤ y) (h80 : y ≠ 80) (h256 : y < 256) :
    readColumn (committedRow widths k parts) y = true ↔ y ∈
      chunkColumns Protocol.Layout.posChunks parts.pos.toNat ++
        chunkColumns (Protocol.Layout.ramChunks widths) parts.ramIndex.toNat ++
        chunkColumns (Protocol.Layout.bytecodeChunks widths) k := by
  have h64 : ¬ y < 64 := by omega
  have h64' : y ≠ 64 := by omega
  have h65 : y ≠ 65 := by omega
  simp only [readColumn, Protocol.Layout.width, h256, ↓reduceDIte, committedRow,
    Protocol.Layout.shouldBranchColumn, Protocol.Layout.jalrLowBitColumn,
    Protocol.Layout.keysDifferColumn, Protocol.Layout.posChunks, h64, h64', h65, h80, ↓reduceIte,
    decide_eq_true_eq]

/-- Bit `c < 64` of the honest committed row is bit `c` of `Inc`. -/
theorem readColumn_committedRow_inc (widths : ChunkWidths) (k : ℕ) (parts : SourceParts)
    (i : Fin 64) :
    readColumn (committedRow widths k parts) (Protocol.Layout.incColumn i) = parts.inc.getLsbD i := by
  have hi := i.isLt
  simp [readColumn, Protocol.Layout.width, Protocol.Layout.incColumn, committedRow, hi,
    show i.val < 256 by omega]

/-- The flag columns of the honest committed row. -/
theorem readColumn_committedRow_flags (widths : ChunkWidths) (k : ℕ) (parts : SourceParts) :
    readColumn (committedRow widths k parts) Protocol.Layout.shouldBranchColumn =
        parts.shouldBranch ∧
      readColumn (committedRow widths k parts) Protocol.Layout.jalrLowBitColumn =
        parts.jalrLowBit ∧
      readColumn (committedRow widths k parts) Protocol.Layout.keysDifferColumn =
        parts.keysDiffer := by
  simp [readColumn, Protocol.Layout.width, committedRow, Protocol.Layout.shouldBranchColumn,
    Protocol.Layout.jalrLowBitColumn, Protocol.Layout.keysDifferColumn]

/-- The separation facts of the three chunk lists: within each list, and across them. -/
theorem allChunks_separated' (widths : ChunkWidths) :
    Separated Protocol.Layout.posChunks ∧ Separated (Protocol.Layout.ramChunks widths) ∧
      Separated (Protocol.Layout.bytecodeChunks widths) ∧
      (∀ a ∈ Protocol.Layout.posChunks, ∀ b ∈ Protocol.Layout.ramChunks widths, ColumnsDisjoint a b) ∧
      (∀ a ∈ Protocol.Layout.posChunks ++ Protocol.Layout.ramChunks widths,
        ∀ b ∈ Protocol.Layout.bytecodeChunks widths, ColumnsDisjoint a b) := by
  have hsep := allChunks_separated widths
  unfold Separated at hsep ⊢
  rw [List.pairwise_append, List.pairwise_append] at hsep
  obtain ⟨⟨hP, hR, hPR⟩, hB, hPRB⟩ := hsep
  exact ⟨hP, hR, hB, hPR, hPRB⟩

/-- The honest committed row encodes the position on the position chunks. -/
theorem encodes_committedRow_pos (widths : ChunkWidths) (k : ℕ) (parts : SourceParts) :
    Encodes (committedRow widths k parts) Protocol.Layout.posChunks parts.pos.toNat := by
  obtain ⟨hP, -, -, hPR, hPRB⟩ := allChunks_separated' widths
  refine encodes_of_mem _ _ _ hP fun c hc v hv hv' => ?_
  have hcol : 66 ≤ c.1 + v - 1 ∧ c.1 + v - 1 < 80 := by
    simp only [Protocol.Layout.posChunks, posChunkStart_zero, posChunkStart_one, List.mem_cons,
      List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp only at hv' ⊢ <;> omega
  rw [readColumn_committedRow_chunk widths k parts hcol.1 (by omega) (by omega)]
  have hR := not_mem_chunkColumns hv hv' (hPR c hc) parts.ramIndex.toNat
  have hB := not_mem_chunkColumns hv hv' (hPRB c (List.mem_append_left _ hc)) k
  simp only [List.mem_append]
  tauto

/-- The honest committed row encodes the RAM index on the RAM chunks. -/
theorem encodes_committedRow_ram (widths : ChunkWidths) (hadm : Protocol.Layout.Admissible widths)
    (k : ℕ) (parts : SourceParts) :
    Encodes (committedRow widths k parts) (Protocol.Layout.ramChunks widths)
      parts.ramIndex.toNat := by
  obtain ⟨-, hR, -, hPR, hPRB⟩ := allChunks_separated' widths
  refine encodes_of_mem _ _ _ hR fun c hc v hv hv' => ?_
  have hc' := List.mem_append_left (Protocol.Layout.bytecodeChunks widths) hc
  have h81 := fixedColumns_le_of_addressChunk hc' hv hv'
  rw [readColumn_committedRow_chunk widths k parts (by omega) (by omega)
    (lt_width_of_addressChunk hadm hc' hv hv')]
  have hP := not_mem_chunkColumns' hv hv' (fun b hb => hPR b hb c hc) parts.pos.toNat
  have hB := not_mem_chunkColumns hv hv' (hPRB c (List.mem_append_right _ hc)) k
  simp only [List.mem_append]
  tauto

/-- The honest committed row encodes the bytecode row on the bytecode chunks. -/
theorem encodes_committedRow_bytecode (widths : ChunkWidths)
    (hadm : Protocol.Layout.Admissible widths) (k : ℕ) (parts : SourceParts) :
    Encodes (committedRow widths k parts) (Protocol.Layout.bytecodeChunks widths) k := by
  obtain ⟨-, -, hB, -, hPRB⟩ := allChunks_separated' widths
  refine encodes_of_mem _ _ _ hB fun c hc v hv hv' => ?_
  have hc' := List.mem_append_right (Protocol.Layout.ramChunks widths) hc
  have h81 := fixedColumns_le_of_addressChunk hc' hv hv'
  rw [readColumn_committedRow_chunk widths k parts (by omega) (by omega)
    (lt_width_of_addressChunk hadm hc' hv hv')]
  have hP := not_mem_chunkColumns' hv hv'
    (fun b hb => hPRB b (List.mem_append_left _ hb) c hc) parts.pos.toNat
  have hR := not_mem_chunkColumns' hv hv'
    (fun b hb => hPRB b (List.mem_append_right _ hb) c hc) parts.ramIndex.toNat
  simp only [List.mem_append]
  tauto

/-- Every chunk of the honest committed row is one-hot, in constraint order. -/
theorem committedRow_oneHot (widths : ChunkWidths) (hadm : Protocol.Layout.Admissible widths)
    (k : ℕ) (parts : SourceParts) :
    ∀ c ∈ Protocol.Layout.constraintChunks widths,
      Protocol.Tables.OneHot (committedRow widths k parts) c.1 c.2 := by
  intro c hc
  simp only [Protocol.Layout.constraintChunks, List.mem_append] at hc
  rcases hc with (hc | hc) | hc
  · exact (encodes_committedRow_bytecode widths hadm k parts).oneHot c hc
  · exact (encodes_committedRow_ram widths hadm k parts).oneHot c hc
  · exact (encodes_committedRow_pos widths k parts).oneHot c hc

/-- The width sum of the RAM chunks is `logKRam`. -/
theorem ramChunks_widths (widths : ChunkWidths) :
    ((Protocol.Layout.ramChunks widths).map Prod.snd).sum = logKRam widths := by
  unfold Protocol.Layout.ramChunks logKRam
  rw [List.map_map]
  congr 1
  exact List.map_getElem_finRange widths.ram

/-- The width sum of the bytecode chunks is `logKBytecode`. -/
theorem bytecodeChunks_widths (widths : ChunkWidths) :
    ((Protocol.Layout.bytecodeChunks widths).map Prod.snd).sum = logKBytecode widths := by
  unfold Protocol.Layout.bytecodeChunks logKBytecode
  rw [List.map_map]
  congr 1
  exact List.map_getElem_finRange widths.bytecode

/-- The bytecode index of the honest committed row is its bytecode row. -/
theorem bytecodeIndex_committedRow (widths : ChunkWidths)
    (hadm : Protocol.Layout.Admissible widths) (k : ℕ) (parts : SourceParts)
    (hk : k < 2 ^ logKBytecode widths) :
    Protocol.Layout.bytecodeIndex widths (committedRow widths k parts) = k :=
  (encodes_committedRow_bytecode widths hadm k parts).indexOf_eq
    (by rw [bytecodeChunks_widths]; exact hk)

/-- The word whose bits are those of `x` is `x`. -/
theorem boolWord_getLsbD (x : BitVec 64) : Protocol.boolWord (fun i => x.getLsbD i) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold Protocol.boolWord
  rw [BitVec.getLsbD_setWidth, BitVec.getLsbD_ofBoolListLE]
  simp [hi, List.getD_eq_getElem?_getD]

/-- `laneParts` reads the honest source parts back from a table whose row at cycle `j` is the
honest committed row, when the RAM index fits the RAM chunks and the position is below 64. -/
theorem laneParts_committedRow {T : ℕ} (widths : ChunkWidths)
    (hadm : Protocol.Layout.Admissible widths) (boolBits : Fin T → Fin 256 → Bool) (j : Fin T)
    (k : ℕ) (parts : SourceParts) (hrow : boolBits j = committedRow widths k parts)
    (hram : parts.ramIndex.toNat < 2 ^ logKRam widths) (hpos : parts.pos.toNat < 64) :
    Protocol.laneParts boolBits widths j = parts := by
  have hflags := readColumn_committedRow_flags widths k parts
  have hr : Protocol.Layout.ramIndex widths (committedRow widths k parts) = parts.ramIndex.toNat :=
    (encodes_committedRow_ram widths hadm k parts).indexOf_eq
      (by rw [ramChunks_widths]; exact hram)
  have hp : indexOf (committedRow widths k parts) Protocol.Layout.posChunks = parts.pos.toNat :=
    (encodes_committedRow_pos widths k parts).indexOf_eq (by simpa [Protocol.Layout.posChunks] using hpos)
  unfold Protocol.laneParts
  simp only [Protocol.Layout.posChunks] at hp
  rw [hrow, hr, hp, hflags.1, hflags.2.1, hflags.2.2]
  simp only [readColumn_committedRow_inc, boolWord_getLsbD, BitVec.ofNat_toNat,
    BitVec.setWidth_eq]

end BinaryJoltQed.Run
