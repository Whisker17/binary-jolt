import BinaryJoltQed.Verifier.Image

/-!
# Public RAM words at a RAM point

`wordsEval words aRam p` evaluates a sparse list of public RAM words, `(index, word)` pairs, at the
address point $a_{\rm ram}$ and the bit point $p$. Over a ring of characteristic two, for $p$ of six
coordinates and $a = |a_{\rm ram}| \le 62$, its value is the sum over the pairs with index $k<2^a$
of $\mathrm{eq}(a_{\rm ram},k)\,\mathrm{lift}(w,p)$. The `memory/value` stage folds directly over
the admitted image. The `memory/read` stage folds over the word indices of both byte segments with
one set of address and lift tables. The fold agreement lemmas relate both kernels to `wordsEval`.

**Supported domain.** `wordsEval` is defined for any type with addition, multiplication, zero, one
and a default element (`Inhabited`, which an out-of-bounds table read returns). The theorems below
guarantee that it computes that sum in characteristic two, for a bit point $p$ of six coordinates
and for $a \le 62$; outside that domain its value can differ.
The theorems that state the kernel's value (`eqTable_split`, `wordsEval_ofFn`, `wordsEval_eq` and
those built on them) assume `CharP R 2` and $a \le 62$, and those that involve the lift take
`p : Fin 6 → R`; `eqTable_split` has no bit point, and `sum_wordTerm`, which rewrites the sum of the
terms as a dense sum, needs only a commutative ring. The bound $a \le 62$ keeps both `eq` tables
indexed below `USize.size`. Two steps need characteristic two and six coordinates:
- the `eq` tables (`Exec.eqTable`) give the low entry of each doubling as $v + v u$, where Rust's
  `equality_table` and `expand_equality_table` (`points.rs::equality_table`,
  `points.rs::expand_equality_table`) give $v - v u$. In characteristic two addition and
  subtraction agree, so the tables agree, and both are the spec's
  $\mathrm{eq}(u,k)=\prod_l(1+u_l+k_l)$ (`Protocol.eq`);
- the byte tables (`Exec.liftTables`) read the first 64 entries of the `eq` table of $p$ as the
  weights of the 64 word bits, which they are only when $p$ has six coordinates.

Outside that domain the value can differ from the documented sum (an empty word list still gives
zero). For example, over `Int`, with an empty address point,
$p$ six ones and the word $2^{63}$ at index 0, the kernel returns 1, while the `Protocol.eq`
formula gives $3^6 = 729$.

Rust evaluates the same sums with the `eq` tables of the two halves of the address point
(`public/ram_init.rs::SplitAddressWeights::new`, through `points.rs::split_eq_tables`): sparse
words in `public/ram_init.rs::InputEvaluation::evaluate`, and the I/O segments in
`public/ram_init.rs::SplitAddressWeights::segment`. `wordsEval` builds the same two tables, so at
$|p| = 6$ it costs $O(2^{\lceil a/2\rceil}+W)$ field operations for $W$ words at $a$ address
coordinates, with a fixed 2048-entry lift-table build even when $W = 0$; `imageSum`
(`Verifier/Image.lean`) costs $O((a+1)W+1)$ plus the same fixed build, since even at $a = 0$ each
in-domain word takes a lift, a product and an addition.

- `wordsEval_ofFn`: `wordsEval` is the sum of the words' terms, `wordTerm`; `eqTable_split`
  is the split `eq` weight it reads.
- `wordsEval_eq`: for indices that strictly increase, `wordsEval` is the multilinear extension
  of the words at $a_{\rm ram}$, with the lift of each word at $p$ (`wordAt` reads a word, zero
  off the list).
- `segmentWords index bytes`: the words of a byte segment from RAM word `index` on, with
  `wordAt_segmentWords`. `Admitted.inputWords` and `Admitted.outputWords` are the statement's
  two segments, and `Admitted.imageWords` the program image.
- `wordsEval_imageWords` shows that the image evaluation is `imageSum`, and
  `imageEval_wordsEval` that it is the spec's `ramInitialImage` opening at $(a_{\rm ram},p)$.
- `inputEval_eq` shows that the input evaluation is the spec's
  `RamValEvaluationDerived.value ctx .ramInitialInput`; `outputEval_eq` gives the output evaluation's
  dense form; and `valIoEval_eq` sums the two to the spec's
  `OutputCheckDerived.value ctx .valIo`, given that the output words vanish inside the input
  segment.

The kernel keeps only the indices below $2^{|a_{\rm ram}|}$, so none of these theorems needs a
bound on the word indices. Rust instead rejects an index at or past $2^{|a_{\rm ram}|}$ with
`PointsError::Index` (`public/ram_init.rs::InputEvaluation::evaluate`,
`public/ram_init.rs::SplitAddressWeights::segment`); on the admitted path no image index reaches
it (`Admitted.image_lt`). The theorems bound the number of address coordinates by 62, so that
both `eq` tables are indexed below `USize.size`; admission bounds it by 32 (`Admitted.logKRam_le`).
-/

namespace BinaryJoltQed.Verifier

open Protocol Tables Exec Transcript

/-! ## The kernel -/

section Kernel

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- Split address weights and byte lift tables shared by public RAM word evaluations. -/
structure WordEvaluation (α : Type) where
  low : Array α
  high : Array α
  tables : Array α
  size : Nat
  half : Nat

/-- Build one set of split address and byte lift tables for
`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::new` and
`crates/binary-jolt-verifier/src/public/io.rs::val_io_with_first_segment`.
For $a$ address coordinates and $b$ bit coordinates, the build takes
$O(2^{\lceil a/2\rceil}+2^b+2048)$ time and space. -/
def WordEvaluation.new (aRam p : Array α) : WordEvaluation α :=
  let n := aRam.size
  let s := n / 2
  ⟨eqTable (aRam.extract 0 s), eqTable (aRam.extract s n), liftTables p, 2 ^ n, 2 ^ s⟩

/-- Add an in-domain word's contribution using two address lookups and eight byte lookups.
Each word costs $O(1)$ field operations and $O(1)$ extra space. -/
@[inline] def WordEvaluation.addWord (eval : WordEvaluation α) (acc : α) (k : Nat)
    (word : UInt64) : α :=
  if k < eval.size then
    acc + eval.low[k % eval.half]! * eval.high[k / eval.half]! * liftFast eval.tables word
  else acc

/-- Fold directly over the $W$ image words, converting each index in the fold. With the
tables built, this costs $O(W)$ time and $O(1)$ extra space. -/
def WordEvaluation.image (eval : WordEvaluation α) (words : Array (UInt64 × UInt64)) : α :=
  words.foldl (fun acc e => eval.addWord acc e.1.toNat e.2) 0

/-- Read and evaluate the words of a byte segment starting at RAM word `index`. With the
tables built, this costs $O(W)$ time and $O(1)$ extra space for $W$ words, including a
zero-padded read for a partial final word. -/
def WordEvaluation.segment (eval : WordEvaluation α) (index : Nat) (bytes : ByteArray) : α :=
  (wordCount bytes).fold (fun j _ acc => eval.addWord acc (index + j) (wordLE bytes j)) 0

/-- The sum over the pairs `(k, w)` of `words` with $k<2^{|a_{\rm ram}|}$ of
$\mathrm{eq}(a_{\rm ram},k)\,\mathrm{lift}(w,p)$. With $s=\lfloor|a_{\rm ram}|/2\rfloor$ it builds
the `eq` tables of the low $s$ and the high $|a_{\rm ram}|-s$ address coordinates, as Rust's
`SplitAddressWeights::new` does
(`crates/binary-jolt-verifier/src/public/ram_init.rs::SplitAddressWeights::new`,
`crates/binary-jolt-verifier/src/points.rs::split_eq_tables`), and reads
$\mathrm{eq}(a_{\rm ram},k)$ as the low entry at $k \bmod 2^s$ times the high entry at
$\lfloor k/2^s\rfloor$, as `InputEvaluation::evaluate` does
(`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::evaluate`). The lift is
eight lookups in the byte tables of `p` (`Exec.liftTables`, `Exec.liftFast`). Rust multiplies
each block of words with one high index by its high entry once; this kernel multiplies per word.

The theorems guarantee that the value is that sum in characteristic two, for `p` of six coordinates
and for $|a_{\rm ram}| \le 62$; outside that domain it can differ ("Supported domain" in the module
summary). Its Rust counterparts are
`crates/binary-jolt-verifier/src/public/io.rs::val_io_with_first_segment` and
`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::evaluate`. The domain matters
because the tables add $v u$ where Rust's `equality_table`
(`crates/binary-jolt-verifier/src/points.rs::equality_table`,
`crates/binary-jolt-verifier/src/points.rs::expand_equality_table`) subtracts it, and the byte
tables take the first 64 `eq` weights of `p` as the bit weights.

Cost, for $W$ words, $a = |a_{\rm ram}|$ and $|p| = 6$: $O(a)$ to split the point,
$O(2^{\lceil a/2\rceil})$ field operations for the two tables, a fixed 2048-entry build for the
byte tables (also when $W = 0$), and $O(1)$ field operations per word, so
$O(2^{\lceil a/2\rceil}+W)$ in all. For another $|p|$ the `eq` table of `p` adds
$O(2^{|p|})$. -/
def wordsEval (words : Array (Nat × UInt64)) (aRam p : Array α) : α :=
  let eval := WordEvaluation.new aRam p
  words.foldl (fun acc e => eval.addWord acc e.1 e.2) 0

/-- Converting image indices in the fold gives the same evaluation as converting them first. -/
theorem WordEvaluation.image_eq_wordsEval (words : Array (UInt64 × UInt64))
    (aRam p : Array α) :
    (WordEvaluation.new aRam p).image words =
      wordsEval (words.map fun e => (e.1.toNat, e.2)) aRam p := by
  simp only [WordEvaluation.image, wordsEval, Array.foldl_map]

end Kernel

/-! ## The sum of the terms -/

section Terms

variable {R : Type} [CommRing R] [Inhabited R] [CharP R 2]

/-- The term of the pair `(k, w)` at the address point `u` and the bit point `p`:
$\mathrm{eq}(u,k)\,\mathrm{lift}(w,p)$ for $k<2^n$, zero otherwise. $O(n+1)$ field operations:
the $n$ factors of `eq` and the fixed 64-term sum of `lift`. Only the proofs use it. -/
def wordTerm {n : Nat} (u : Fin n → R) (p : Fin 6 → R) (e : Nat × UInt64) : R :=
  if h : e.1 < 2 ^ n then eq u (bits ⟨e.1, h⟩) * lift e.2.toBitVec p else 0

theorem ofFn_getElem! {α : Type} [Inhabited α] {n : Nat} (f : Fin n → α) (k : Nat)
    (hk : k < n) : (Array.ofFn f)[k]! = f ⟨k, hk⟩ :=
  getElem!_ofFn f ⟨k, hk⟩

/-- Coordinates `i` to `j` of an `ofFn` array. -/
theorem extract_ofFn {α : Type} {n : Nat} (u : Fin n → α) {i j : Nat} (hij : i ≤ j)
    (hj : j ≤ n) :
    (Array.ofFn u).extract i j = Array.ofFn (n := j - i) fun l => u ⟨i + l.val, by omega⟩ :=
  Array.ext (by simp; omega) fun l _ _ => by simp [Array.getElem_extract]

/-- Entry `k` of the `eq` table of `u` is the product over its coordinates, below
`USize.size`. -/
theorem eqTable_getElem_prefix {n : Nat} (hn : 2 ^ n < USize.size) (u : Fin n → R) (k : Nat)
    (hk : k < 2 ^ n) : (eqTable (Array.ofFn u))[k]! = eqPrefix (Array.ofFn u) n k := by
  have h := eqTable_getElem hn u ⟨k, hk⟩
  rw [← eqPrefix_ofFn] at h
  exact h

/-- **The split `eq` weight.** With $s=\lfloor n/2\rfloor$, the low table at $k \bmod 2^s$ times
the high table at $\lfloor k/2^s\rfloor$ is $\mathrm{eq}(u,k)$. -/
theorem eqTable_split {n : Nat} (hn : n ≤ 62) (u : Fin n → R) (k : Nat) (hk : k < 2 ^ n) :
    (eqTable ((Array.ofFn u).extract 0 (n / 2)))[k % 2 ^ (n / 2)]! *
        (eqTable ((Array.ofFn u).extract (n / 2) n))[k / 2 ^ (n / 2)]! =
      eq u (bits ⟨k, hk⟩) := by
  rw [extract_ofFn u (Nat.zero_le _) (Nat.div_le_self n 2),
    extract_ofFn u (Nat.div_le_self n 2) le_rfl]
  have hU : 2 ^ 32 ≤ USize.size := USize.le_size
  have hs : 2 ^ (n / 2) < USize.size :=
    lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide) (by omega)) hU
  have hr : 2 ^ (n - n / 2) < USize.size :=
    lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide) (by omega)) hU
  have hsplit : 2 ^ n = 2 ^ (n - n / 2) * 2 ^ (n / 2) := by
    rw [← pow_add]; congr 1; omega
  have hhi : k / 2 ^ (n / 2) < 2 ^ (n - n / 2) :=
    (Nat.div_lt_iff_lt_mul (by positivity)).mpr (hsplit ▸ hk)
  rw [eqTable_getElem_prefix hs _ _ (Nat.mod_lt _ (by positivity)),
    eqTable_getElem_prefix hr _ _ hhi, ← eqPrefix_ofFn u ⟨k, hk⟩]
  unfold eqPrefix
  rw [show Finset.range n = Finset.range (n / 2 + (n - n / 2)) by congr 1; omega,
    Finset.prod_range_add]
  congr 1
  · refine Finset.prod_congr rfl fun l hl => ?_
    have hl : l < n / 2 := Finset.mem_range.mp hl
    rw [ofFn_getElem! _ l (by omega), ofFn_getElem! _ l (by omega), Nat.testBit_mod_two_pow]
    simp [hl]
  · refine Finset.prod_congr rfl fun l hl => ?_
    have hl : l < n - n / 2 := Finset.mem_range.mp hl
    rw [ofFn_getElem! _ l hl, ofFn_getElem! _ (n / 2 + l) (by omega), Nat.testBit_div_two_pow,
      Nat.add_comm l]

/-- The fold of `wordsEval`, for any tables whose split product is the `eq` weight, adds the
words' terms. -/
theorem foldl_wordTerm {n : Nat} (u : Fin n → R) (p : Fin 6 → R) (low high : Array R)
    (half : Nat) (hw : ∀ k (hk : k < 2 ^ n), low[k % half]! * high[k / half]! = eq u (bits ⟨k, hk⟩)) :
    ∀ (l : List (Nat × UInt64)) (acc : R),
      l.foldl (fun acc e =>
          if e.1 < 2 ^ n then acc + low[e.1 % half]! * high[e.1 / half]! *
            liftFast (liftTables (Array.ofFn p)) e.2
          else acc) acc =
        acc + (l.map (wordTerm u p)).sum
  | [], acc => by simp
  | e :: l, acc => by
    rw [List.foldl_cons, foldl_wordTerm u p low high half hw l, List.map_cons, List.sum_cons,
      wordTerm]
    by_cases he : e.1 < 2 ^ n
    · simp only [he, ↓reduceIte, ↓reduceDIte, hw e.1 he, liftFast_eq, add_assoc]
    · simp only [he, ↓reduceIte, ↓reduceDIte, zero_add]

/-- `wordsEval` at `ofFn` points is the sum of the words' terms. -/
theorem wordsEval_ofFn {n : Nat} (hn : n ≤ 62) (u : Fin n → R) (p : Fin 6 → R)
    (words : Array (Nat × UInt64)) :
    wordsEval words (Array.ofFn u) (Array.ofFn p) = (words.toList.map (wordTerm u p)).sum := by
  have h := foldl_wordTerm u p _ _ _ (eqTable_split hn u) words.toList 0
  rw [zero_add] at h
  rw [← h, Array.foldl_toList]
  simp only [wordsEval, WordEvaluation.new, WordEvaluation.addWord, Array.size_ofFn]

end Terms

/-! ## The dense sum -/

/-- The word of a list of `(index, word)` pairs at index `k`, zero off it: one `find?`, $O(W)$
comparisons in the worst case for $W$ pairs. Only the proofs use it. -/
def wordAt (l : List (Nat × UInt64)) (k : Nat) : UInt64 :=
  match l.find? (·.1 = k) with
  | some e => e.2
  | none => 0

theorem wordAt_cons (e : Nat × UInt64) (l : List (Nat × UInt64)) (k : Nat) :
    wordAt (e :: l) k = if e.1 = k then e.2 else wordAt l k := by
  unfold wordAt
  by_cases h : e.1 = k <;> simp [h]

/-- In a list with strictly increasing indices, the word at the index of a pair is its word. -/
theorem wordAt_of_mem : ∀ {l : List (Nat × UInt64)}, l.Pairwise (fun x y => x.1 < y.1) →
    ∀ {k : Nat} {w : UInt64}, (k, w) ∈ l → wordAt l k = w
  | [], _, _, _, h => absurd h List.not_mem_nil
  | e :: l, hp, k, w, h => by
    rw [List.pairwise_cons] at hp
    rw [wordAt_cons]
    rcases List.mem_cons.mp h with rfl | h
    · simp
    · simp only [Nat.ne_of_lt (hp.1 _ h), ↓reduceIte, wordAt_of_mem hp.2 h]

/-- The word at an index that no pair has is zero. -/
theorem wordAt_of_forall_ne : ∀ {l : List (Nat × UInt64)} {k : Nat}, (∀ e ∈ l, e.1 ≠ k) →
    wordAt l k = 0
  | [], _, _ => rfl
  | e :: l, k, h => by
    simp only [wordAt_cons, h e List.mem_cons_self, ↓reduceIte,
      wordAt_of_forall_ne fun x hx => h x (List.mem_cons_of_mem e hx)]

section Dense

variable {R : Type} [CommRing R]

/-- The terms of a list with strictly increasing indices sum to the dense sum over every index
below $2^n$ of $\mathrm{eq}(u,k)\,\mathrm{lift}(M_k,p)$, with $M_k$ the word at `k`. -/
theorem sum_wordTerm {n : Nat} (u : Fin n → R) (p : Fin 6 → R) :
    ∀ l : List (Nat × UInt64), l.Pairwise (fun x y => x.1 < y.1) →
      (l.map (wordTerm u p)).sum =
        ∑ k : Fin (2 ^ n), eq u (bits k) * lift (wordAt l k.val).toBitVec p
  | [], _ => by simp [wordAt, lift]
  | e :: l, hp => by
    rw [List.pairwise_cons] at hp
    have hk : ∀ k : Fin (2 ^ n), eq u (bits k) * lift (wordAt (e :: l) k.val).toBitVec p =
        eq u (bits k) * lift (wordAt l k.val).toBitVec p +
          if k.val = e.1 then eq u (bits k) * lift e.2.toBitVec p else 0 := by
      intro k
      rw [wordAt_cons]
      by_cases hc : k.val = e.1
      · have hz : wordAt l e.1 = 0 := wordAt_of_forall_ne fun x hx => Nat.ne_of_gt (hp.1 x hx)
        simp [hc, hz, lift]
      · simp only [Ne.symm hc, hc, ↓reduceIte, add_zero]
    rw [Finset.sum_congr rfl fun k _ => hk k, Finset.sum_add_distrib, ← sum_wordTerm u p l hp.2,
      sum_ite_val (fun k => eq u (bits k) * lift e.2.toBitVec p), List.map_cons, List.sum_cons,
      add_comm, wordTerm]

/-- **The dense form.** For strictly increasing indices, `wordsEval` is the multilinear extension
at $a_{\rm ram}$ of the lifted words at $p$. -/
theorem wordsEval_eq [Inhabited R] [CharP R 2] {n : Nat} (hn : n ≤ 62) (u : Fin n → R)
    (p : Fin 6 → R) (words : Array (Nat × UInt64))
    (hinc : words.toList.Pairwise (fun x y => x.1 < y.1)) :
    wordsEval words (Array.ofFn u) (Array.ofFn p) =
      EvalContext.mleAt u fun k => lift (wordAt words.toList k.val).toBitVec p := by
  rw [wordsEval_ofFn hn, sum_wordTerm u p _ hinc]
  rfl

end Dense

/-! ## Segments of bytes -/

/-- The words of `bytes` as `(index, word)` pairs from RAM word `index` on: word `j`, read
little-endian with zero padding (`wordLE`), at index `index + j`. $O(W)$ for $W$ words. -/
def segmentWords (index : Nat) (bytes : ByteArray) : Array (Nat × UInt64) :=
  Array.ofFn (n := wordCount bytes) fun j => (index + j.val, wordLE bytes j.val)

/-- Folding over the word indices agrees with evaluating the array of indexed segment words. -/
theorem WordEvaluation.segment_eq_wordsEval {α : Type} [Add α] [Mul α] [Zero α] [One α]
    [Inhabited α] (index : Nat) (bytes : ByteArray) (aRam p : Array α) :
    (WordEvaluation.new aRam p).segment index bytes = wordsEval (segmentWords index bytes) aRam p := by
  rw [WordEvaluation.segment, Nat.fold_eq_finRange_foldl, wordsEval, ← Array.foldl_toList,
    segmentWords, Array.toList_ofFn]
  have h : List.ofFn (fun j : Fin (wordCount bytes) => (index + j.val, wordLE bytes j.val)) =
      (List.finRange (wordCount bytes)).map (fun j => (index + j.val, wordLE bytes j.val)) :=
    (List.map_ofFn (f := fun j : Fin (wordCount bytes) => j)
      (g := fun j => (index + j.val, wordLE bytes j.val))).symm
  rw [h, List.foldl_map]

theorem segmentWords_pairwise (index : Nat) (bytes : ByteArray) :
    (segmentWords index bytes).toList.Pairwise (fun x y => x.1 < y.1) := by
  unfold segmentWords
  rw [Array.toList_ofFn, List.pairwise_ofFn]
  intro i j hij
  simp only
  omega

/-- The word of a segment at RAM word `k`: its word `k - index` inside the segment, zero
outside. -/
theorem wordAt_segmentWords (index : Nat) (bytes : ByteArray) (k : Nat) :
    wordAt (segmentWords index bytes).toList k =
      if index ≤ k ∧ k < index + wordCount bytes then wordLE bytes (k - index) else 0 := by
  split_ifs with h
  · refine wordAt_of_mem (segmentWords_pairwise index bytes) ?_
    unfold segmentWords
    rw [Array.toList_ofFn, List.mem_ofFn]
    exact ⟨⟨k - index, by omega⟩, Prod.ext (by dsimp only; omega) rfl⟩
  · refine wordAt_of_forall_ne fun e he => ?_
    unfold segmentWords at he
    rw [Array.toList_ofFn, List.mem_ofFn] at he
    obtain ⟨j, rfl⟩ := he
    simp only
    omega

/-! ## The image, input and output words of an admitted statement -/

/-- The program image as `(index, word)` pairs, indices strictly increasing
(`TrustedProgram.imageOk`): $O(n)$ for $n$ image words. -/
def Admitted.imageWords (adm : Admitted) : Array (Nat × UInt64) :=
  adm.program.image.map fun e => (e.1.toNat, e.2)

/-- The input words as `(index, word)` pairs, from RAM word `inputIndex` on: the words
`Admitted.inputWord` reads. Rust's `CheckedInputs::input_words`
(`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`) keeps only the
nonzero ones; a zero word lifts to zero, so the evaluations agree. $O(W)$ for $W$ input words. -/
def Admitted.inputWords (adm : Admitted) : Array (Nat × UInt64) :=
  segmentWords adm.io.inputIndex adm.statement.inputs

/-- The output words as `(index, word)` pairs, from RAM word `outputIndex` on: the words
`Admitted.outputWord` reads. $O(W)$ for $W$ output words. -/
def Admitted.outputWords (adm : Admitted) : Array (Nat × UInt64) :=
  segmentWords adm.io.outputIndex adm.statement.outputs

theorem Admitted.imageWords_pairwise (adm : Admitted) :
    adm.imageWords.toList.Pairwise (fun x y => x.1 < y.1) := by
  unfold Admitted.imageWords
  rw [Array.toList_map, List.pairwise_map]
  exact adm.program.imageOk.1.imp fun h => UInt64.lt_iff_toNat_lt.mp h

theorem Admitted.wordAt_imageWords (adm : Admitted) (k : Nat) :
    wordAt adm.imageWords.toList k = adm.imageWord k := by
  unfold Admitted.imageWords Admitted.imageWord wordAt
  rw [Array.toList_map, List.find?_map, ← Array.find?_toList]
  have hf : ((fun x : Nat × UInt64 => decide (x.1 = k)) ∘ fun e : UInt64 × UInt64 =>
      (e.1.toNat, e.2)) = fun e => decide (e.1.toNat = k) := rfl
  rw [hf]
  cases List.find? (fun e : UInt64 × UInt64 => decide (e.1.toNat = k)) adm.program.image.toList <;>
    rfl

theorem Admitted.wordAt_inputWords (adm : Admitted) (k : Nat) :
    wordAt adm.inputWords.toList k = adm.inputWord k :=
  wordAt_segmentWords _ _ k

theorem Admitted.wordAt_outputWords (adm : Admitted) (k : Nat) :
    wordAt adm.outputWords.toList k = adm.outputWord k :=
  wordAt_segmentWords _ _ k

/-- The image evaluation through the split tables is `imageSum`. -/
theorem wordsEval_imageWords (adm : Admitted) {n : Nat} (hn : n ≤ 62) (u : Fin n → F128)
    (p : Fin 6 → F128) :
    wordsEval adm.imageWords (Array.ofFn u) (Array.ofFn p) =
      imageSum adm.program.image (Array.ofFn u) (Array.ofFn p) := by
  rw [wordsEval_eq hn u p _ adm.imageWords_pairwise, imageSum_ofFn]
  simp only [EvalContext.mleAt, Admitted.wordAt_imageWords]

theorem Admitted.logKRam_le (adm : Admitted) : adm.logKRam ≤ 62 := by
  have := adm.dims.ram.2
  show Tables.logKRam adm.widths ≤ 62
  omega

/-- **The image opening.** For a context that takes its public data from `adm`, the spec's
`ramInitialImage` table read at $(a_{\rm ram},p)$ is `wordsEval` of the image words there. -/
theorem imageEval_wordsEval (adm : Admitted) (ctx : EvalContext F128)
    (hpub : ctx.PublicAgrees adm) (B : Fin (2 ^ ctx.logT) → Fin 256 → F128) :
    specOpening (VirtualPolynomial.table ctx B .ramInitialImage)
        (Array.ofFn ctx.aRam ++ Array.ofFn ctx.p) =
      some (wordsEval adm.imageWords (Array.ofFn ctx.aRam) (Array.ofFn ctx.p)) := by
  have hn : Tables.logKRam ctx.widths = adm.logKRam := by rw [hpub.widths]
  rw [imageEvalPublic_eq adm ctx hpub B, imageEvalPublic_ofFn adm hn,
    wordsEval_imageWords adm (hn ▸ adm.logKRam_le)]
  rfl

/-- **The input evaluation.** For a context that takes its public data from `adm`, `wordsEval`
of the input words at $(a_{\rm ram},p)$ is the spec's input term
`RamValEvaluationDerived.value ctx .ramInitialInput`. -/
theorem inputEval_eq (adm : Admitted) (ctx : EvalContext F128) (hpub : ctx.PublicAgrees adm) :
    wordsEval adm.inputWords (Array.ofFn ctx.aRam) (Array.ofFn ctx.p) =
      RamValEvaluationDerived.value ctx .ramInitialInput := by
  have hle : Tables.logKRam ctx.widths ≤ 62 := by rw [hpub.widths]; exact adm.logKRam_le
  rw [wordsEval_eq hle _ _ adm.inputWords (segmentWords_pairwise _ _)]
  simp only [RamValEvaluationDerived.value, Admitted.wordAt_inputWords]
  obtain ⟨-, hw, -, -, hi⟩ := hpub
  cases ctx
  dsimp only at hw hi ⊢
  subst hw
  cases eq_of_heq hi
  rfl

/-- **The output evaluation.** At an address point of `log_K_ram` coordinates, `wordsEval` of
the output words is the multilinear extension of the lifted output words. -/
theorem outputEval_eq (adm : Admitted) (u : Fin adm.logKRam → F128) (p : Fin 6 → F128) :
    wordsEval adm.outputWords (Array.ofFn u) (Array.ofFn p) =
      EvalContext.mleAt u fun k => lift (adm.outputWord k.val).toBitVec p := by
  rw [wordsEval_eq adm.logKRam_le _ _ adm.outputWords (segmentWords_pairwise _ _)]
  simp only [Admitted.wordAt_outputWords]

/-- **The I/O evaluation.** For a context that takes its public data from `adm`, and output
words that vanish inside the input segment, the input and output evaluations sum to the spec's
`valIo` term `OutputCheckDerived.value ctx .valIo`, as Rust's `val_io_with_first_segment` sums
its segments (`crates/binary-jolt-verifier/src/public/io.rs::val_io_with_first_segment`). The
premise `hdisj` holds when the two segments are disjoint, as admission's memory layout places
them; this module does not prove that. -/
theorem valIoEval_eq (adm : Admitted) (ctx : EvalContext F128) (hpub : ctx.PublicAgrees adm)
    (hdisj : ∀ k, adm.io.inputIndex ≤ k ∧ k < adm.io.inputIndex + wordCount adm.statement.inputs →
      adm.outputWord k = 0) :
    wordsEval adm.inputWords (Array.ofFn ctx.aRam) (Array.ofFn ctx.p) +
        wordsEval adm.outputWords (Array.ofFn ctx.aRam) (Array.ofFn ctx.p) =
      OutputCheckDerived.value ctx .valIo := by
  have key : ∀ (k : Nat) (q : Fin 6 → F128),
      lift (adm.inputWord k).toBitVec q + lift (adm.outputWord k).toBitVec q =
        lift (if adm.io.inputIndex ≤ k ∧ k < adm.io.inputIndex + wordCount adm.statement.inputs
          then adm.inputWord k else adm.outputWord k).toBitVec q := by
    intro k q
    have h0 : lift (0 : UInt64).toBitVec q = 0 := lift_zero q
    by_cases h : adm.io.inputIndex ≤ k ∧ k < adm.io.inputIndex + wordCount adm.statement.inputs
    · simp only [h, hdisj k h, and_self, ↓reduceIte, h0, add_zero]
    · have hz : adm.inputWord k = 0 := by
        simp only [Admitted.inputWord, h, ↓reduceIte]
      simp only [h, ↓reduceIte, hz, h0, zero_add]
  have hle : Tables.logKRam ctx.widths ≤ 62 := by rw [hpub.widths]; exact adm.logKRam_le
  rw [wordsEval_eq hle _ _ adm.inputWords (segmentWords_pairwise _ _),
    wordsEval_eq hle _ _ adm.outputWords (segmentWords_pairwise _ _)]
  simp only [OutputCheckDerived.value, EvalContext.mleAt, Admitted.wordAt_inputWords,
    Admitted.wordAt_outputWords, ← Finset.sum_add_distrib, ← mul_add]
  obtain ⟨-, hw, -, hp, -⟩ := hpub
  cases ctx
  dsimp only at hw hp ⊢
  subst hw
  cases eq_of_heq hp
  exact Finset.sum_congr rfl fun k _ => congrArg _ (key k.val _)

end BinaryJoltQed.Verifier
