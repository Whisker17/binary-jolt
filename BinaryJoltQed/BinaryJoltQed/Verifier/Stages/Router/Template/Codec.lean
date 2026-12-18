import BinaryJoltQed.Verifier.Stages.Router.Template

/-!
# Decoding the packed route data

`decode` unpacks packed groups into groups, and `PackedPatternGroup.decode` packed pattern groups
into pattern groups. Each undoes its encoder without premises (`decode_encode`,
`PatternGroup.decode_encode`): cells and column offsets are typed `Fin 64`, so every code is
below $2^{12}$ and every packed `Nat` holds five whole codes.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

/-- The first `n` 12-bit codes of a packed `Nat`, lowest first: `n` divisions and `n` remainders
by 4096. -/
def unpackWord : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, w => w % 4096 :: unpackWord n (w / 4096)

/-- The first `count` codes of packed words, five to a word: it unpacks every stored word, five
codes each, before `take`, so $O(5 \cdot |\mathit{words}|)$ divisions. -/
def unpackCodes (count : Nat) (words : List Nat) : List Nat :=
  (words.flatMap (unpackWord 5)).take count

/-- The cell of a 12-bit code `64 · a + f`: one division and two remainders. -/
def Cell.ofCode (c : Nat) : Cell :=
  (⟨c / 64 % 64, Nat.mod_lt _ (by decide)⟩, ⟨c % 64, Nat.mod_lt _ (by decide)⟩)

/-- Unpacks a packed group: $O(5 \cdot |\mathit{words}|)$ `Nat` divisions, which is
$O(\mathit{count})$ for the encoder's output, whose words number $\lceil \mathit{count}/5 \rceil$
(`packCodes`). -/
def Packed.decode (p : Packed) : Group :=
  ⟨p.colBlock, p.srcBlock, p.selector, (unpackCodes p.count p.words).map Cell.ofCode⟩

/-- Unpacks packed groups: one `Packed.decode` per group. -/
def decode (ps : List Packed) : List Group := ps.map Packed.decode

/-- The `Ref` of a code `2 · bit + t`: one remainder and one division. -/
def Ref.ofCode (c : Nat) : Ref := if c % 2 = 0 then .ram (c / 2) else .lowestAddress (c / 2)

/-- Unpacks a packed pattern group: $O(5 \cdot |\mathit{words}|)$ `Nat` divisions, which is
$O(\mathit{count})$ for the encoder's output (`packCodes`), one remainder per offset, and one
`Ref.ofCode` for the group's `Ref`, also when the word list is empty. -/
def PackedPatternGroup.decode (g : PackedPatternGroup) : PatternGroup :=
  ⟨g.colBlock, Ref.ofCode g.ref,
    (unpackCodes g.count g.words).map fun c => ⟨c % 64, Nat.mod_lt _ (by decide)⟩⟩

/-! ## Round trips -/

/-- Unpacking zero gives zero codes. -/
theorem unpackWord_zero (n : Nat) : unpackWord n 0 = List.replicate n 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [unpackWord, ih, List.replicate_succ]

/-- Unpacking a packed word gives its codes, then zeros. -/
theorem unpackWord_packWord {n : Nat} {cs : List Nat} (hcs : ∀ c ∈ cs, c < 4096)
    (hn : cs.length ≤ n) : unpackWord n (packWord cs) = cs ++ List.replicate (n - cs.length) 0 := by
  induction cs generalizing n with
  | nil => simp [packWord, unpackWord_zero]
  | cons c cs ih =>
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by simp at hn; omega⟩
    have hc := hcs c List.mem_cons_self
    have hpack : packWord (c :: cs) = c + 4096 * packWord cs := rfl
    simp only [unpackWord, hpack, List.length_cons, List.cons_append]
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc, Nat.add_mul_div_left _ _ (by decide),
      Nat.div_eq_of_lt hc, Nat.zero_add,
      ih (fun x hx => hcs x (List.mem_cons_of_mem _ hx)) (by simp at hn; omega)]
    simp

/-- Unpacking packed codes gives the codes, then padding. -/
theorem flatMap_unpackWord_packCodes :
    ∀ cs : List Nat, (∀ c ∈ cs, c < 4096) →
      ∃ pad, (packCodes cs).flatMap (unpackWord 5) = cs ++ pad
  | [], _ => ⟨[], by simp [packCodes]⟩
  | c₁ :: c₂ :: c₃ :: c₄ :: c₅ :: rest, h => by
    obtain ⟨pad, hpad⟩ := flatMap_unpackWord_packCodes rest
      (fun x hx => h x (by simp [hx]))
    refine ⟨pad, ?_⟩
    rw [packCodes, List.flatMap_cons, hpad,
      unpackWord_packWord (fun x hx => h x (by simp at hx; rcases hx with h | h | h | h | h <;>
        simp [h])) (by simp)]
    simp
  | [c₁], h | [c₁, c₂], h | [c₁, c₂, c₃], h | [c₁, c₂, c₃, c₄], h => by
    rw [packCodes]
    · simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
      rw [unpackWord_packWord h (by simp)]
      exact ⟨_, rfl⟩
    all_goals simp

/-- Unpacking as many codes as were packed gives the codes. -/
theorem unpackCodes_packCodes {cs : List Nat} (h : ∀ c ∈ cs, c < 4096) :
    unpackCodes cs.length (packCodes cs) = cs := by
  obtain ⟨pad, hpad⟩ := flatMap_unpackWord_packCodes cs h
  simp [unpackCodes, hpad]

/-- A cell's code fits in 12 bits. -/
theorem Cell.code_lt (c : Cell) : c.code < 4096 := by
  have := c.1.isLt; have := c.2.isLt; simp only [Cell.code]; omega

/-- A cell's code determines the cell. -/
theorem Cell.ofCode_code (c : Cell) : Cell.ofCode c.code = c := by
  obtain ⟨⟨a, ha⟩, ⟨f, hf⟩⟩ := c
  simp only [Cell.ofCode, Cell.code, Prod.mk.injEq, Fin.mk.injEq]
  omega

/-- Decoding undoes encoding. -/
theorem decode_encode (gs : List Group) : decode (encode gs) = gs := by
  simp only [decode, encode, List.map_map]
  conv => rhs; rw [← List.map_id gs]
  refine List.map_congr_left fun g _ => ?_
  have h := unpackCodes_packCodes (cs := g.cells.map Cell.code)
    (by simp only [List.mem_map]; rintro _ ⟨c, _, rfl⟩; exact Cell.code_lt c)
  simp only [List.length_map] at h
  have hc : Cell.ofCode ∘ Cell.code = id := funext Cell.ofCode_code
  simp [Packed.decode, h, hc]

/-- A `Ref`'s code determines the `Ref`. -/
theorem Ref.ofCode_code (ρ : Ref) : Ref.ofCode ρ.code = ρ := by
  cases ρ <;> simp [Ref.ofCode, Ref.code]; omega

/-- Decoding a pattern group undoes encoding it. -/
theorem PatternGroup.decode_encode (g : PatternGroup) : g.encode.decode = g := by
  have h := unpackCodes_packCodes (cs := g.offsets.map Fin.val) (by simp; omega)
  simp only [List.length_map] at h
  obtain ⟨b, ρ, os⟩ := g
  simp only [PatternGroup.encode, PackedPatternGroup.decode, Ref.ofCode_code] at h ⊢
  rw [h]
  simp only [List.map_map, PatternGroup.mk.injEq, true_and]
  conv => rhs; rw [← List.map_id os]
  refine List.map_congr_left fun o _ => ?_
  simp [Nat.mod_eq_of_lt o.isLt]

end BinaryJoltQed.Verifier.Stages.Router.Template
