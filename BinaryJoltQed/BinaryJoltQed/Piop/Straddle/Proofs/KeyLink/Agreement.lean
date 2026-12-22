import BinaryJoltQed.Cycle.Access.Decode
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Tiles
import BinaryJoltQed.Piop.Straddle.Proofs.Link
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank

/-!
# The pair link

The key link holds at every coefficient pair, bit point and record point exactly when every live
record's cycle carries the record's kind code and relative address. Reading the identity at the
Boolean point of a rank isolates that rank. The kind coefficient alone then forces its cycle into
the trace, because every class has a nonzero kind code, and compares the codes. The address
coefficient alone compares the lifted addresses at every bit point, which separates the words.

The key words name the class and, below $2^{61}$, the base word: two records of any families
whose base words are below $2^{61}$ and that agree with the same cycle have the same family, the
same class and the same base word. Without that bound the 64-bit address wraps and the base word
is not determined. The key words say nothing about the old pairs, so they do not determine an
update.

## Main results

* `keyLink_agrees`: the key link over a ring gives rankwise agreement of codes and addresses.
* `tableKey_agrees`: **the pair link** for a decoded table.
* `KeyAgrees.unique`: the key words of a cycle determine the family, class and base word.
* `keyAgreement_of_keyAgrees`: the key words of a decoded row recover its kind, word and offset.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Verifier.Transcript (F128)

open private decode_kind address_xor lift_injective lift_bitvec_xor
  from BinaryJoltQed.Piop.Straddle.Proofs.Link

/-- At a live Boolean rank the trace contributes just the named cycle, or zero if it is absent. -/
private theorem key_at_rank {F : Type} [CommRing F] {logT g : ℕ} {T : RecordTable}
    {traceCode traceAddress recordCode recordAddress : ℕ → F} {α : KeyCoefficients F}
    (fits : T.live ≤ 2 ^ T.logRecords) (hg : g < T.live)
    (link : KeyLinkAt logT T traceCode traceAddress recordCode recordAddress α
      (rankPoint T.logRecords g)) :
    (if T.pointer g < 2 ^ logT then α.combine (traceCode (T.pointer g)) (traceAddress (T.pointer g))
      else 0) = α.combine (recordCode g) (recordAddress g) := by
  have pick (f : ℕ → F) :
      ∑ h ∈ Finset.range T.live, cubeWeight (rankPoint T.logRecords g) h * f h = f g := by
    rw [Finset.sum_eq_single_of_mem g (Finset.mem_range.mpr hg)]
    · rw [cubeWeight_rankPoint (hg.trans_le fits) (hg.trans_le fits), if_pos rfl, one_mul]
    · intro h hh ne
      rw [cubeWeight_rankPoint (hg.trans_le fits) ((Finset.mem_range.mp hh).trans_le fits),
        if_neg (Ne.symm ne), zero_mul]
  have pushed (j : ℕ) :
      pushWeight T (cubeWeight (rankPoint T.logRecords g)) j =
        if T.pointer g = j then (1 : F) else 0 := by
    simpa only [pushWeight, RecordTable.push, mul_ite, mul_one, mul_zero] using
      pick (fun h => if T.pointer h = j then 1 else 0)
  simpa only [KeyLinkAt, keyCycleSum, keyRecordSum, pick, pushed, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_range] using link

/-- **Rankwise agreement.** If the key link holds at every coefficient pair and record point, then
the trace code and address at each live record's cycle are the record's. -/
theorem keyLink_agrees {F : Type} [CommRing F] (logT : ℕ) (T : RecordTable)
    {traceCode traceAddress recordCode recordAddress : ℕ → F}
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) (fits : T.live ≤ 2 ^ T.logRecords)
    (identity : ∀ α u, KeyLinkAt logT T traceCode traceAddress recordCode recordAddress α u) :
    ∀ g < T.live,
      traceCode (T.pointer g) = recordCode g ∧ traceAddress (T.pointer g) = recordAddress g := by
  intro g hg
  have atRank (α : KeyCoefficients F) :=
    key_at_rank fits hg (identity α (rankPoint T.logRecords g))
  constructor
  · simpa [inside g hg, KeyCoefficients.combine] using atRank ⟨1, 0⟩
  · simpa [inside g hg, KeyCoefficients.combine] using atRank ⟨0, 1⟩

variable {family : Family}

/-- A catalogue pair has a kind from its family and an offset within the first word. -/
private theorem pair_fields {pair : StraddlePair} (member : pair ∈ family.pairs) :
    pair.kind ∈ family.kinds ∧ pair.offset < 8 := by
  simp only [Family.pairs, List.mem_flatMap, List.mem_map, List.mem_filter,
    List.mem_range] at member
  obtain ⟨_, hk, _, ⟨ho, _⟩, rfl⟩ := member
  exact ⟨hk, ho⟩

/-- **The pair link.** If a valid table's key link holds at every coefficient pair, bit point
and record point, then every live record points inside the trace and its cycle's key words agree
with its class and base word. -/
theorem tableKey_agrees (logT : ℕ) (table : Table family) (valid : table.Valid)
    (cycles : ℕ → KeyCycle)
    (identity : ∀ α b u, TableKeyLinkAt logT table cycles α b u) :
    ∀ g < table.census.live, (table.row g).cycle < 2 ^ logT ∧
      ∀ pair, table.pairAt g = some pair →
        KeyAgrees (cycles (table.row g).cycle) pair (table.row g).baseWord := by
  intro g hg
  obtain ⟨⟨h, i⟩, unrank⟩ :=
    Option.isSome_iff_exists.mp ((table.census.unrank_isSome_iff g).mpr hg)
  have pair : table.pairAt g = some (family.pair h) := by simp [Table.pairAt, unrank]
  obtain ⟨kind, offset⟩ := pair_fields (family := family)
    (pair := family.pair h) (List.get_mem _ _)
  unfold TableKeyLinkAt at identity
  have atRank (α : KeyCoefficients F128) (b : Fin 6 → F128) :=
    key_at_rank (T := table.records) (g := g) (valid.1.trans valid.2) hg
      (identity α b (rankPoint table.logRecords g))
  have code := atRank ⟨1, 0⟩ 0
  simp [Table.records, KeyCoefficients.combine, Table.recordCode, pair] at code
  have inside : (table.row g).cycle < 2 ^ logT := by
    by_contra miss
    rw [if_neg miss] at code
    exact nomatch decode_kind kind none code
  refine ⟨inside, fun p hp => ?_⟩
  have same := Option.some.inj (hp.symm.trans pair)
  subst p
  refine ⟨(if_pos inside).symm.trans code, ?_⟩
  rw [← address_xor _ _ offset]
  apply lift_injective
  intro b
  rw [lift_bitvec_xor]
  simpa [Table.records, inside, KeyCoefficients.combine, Table.recordAddress, pair] using
    atRank ⟨0, 1⟩ b

/-- The word bound prevents the 64-bit byte address from wrapping. -/
private theorem address_toNat {A o : ℕ} (word : A < 2 ^ 61) (offset : o < 8) :
    (BitVec.ofNat 64 (8 * A + o)).toNat = 8 * A + o := by
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]

/-- **The key words name the record.** Two classes of any families that agree with the same key
words, with base words below $2^{61}$, are the same class of the same family with the same base
word. -/
theorem KeyAgrees.unique {cycle : KeyCycle} {f f' : Family} {p q : StraddlePair} {A B : ℕ}
    (hp : p ∈ f.pairs) (hq : q ∈ f'.pairs) (hA : A < 2 ^ 61) (hB : B < 2 ^ 61)
    (ap : KeyAgrees cycle p A) (aq : KeyAgrees cycle q B) : f = f' ∧ p = q ∧ A = B := by
  obtain ⟨kp, op⟩ := pair_fields hp
  obtain ⟨kq, oq⟩ := pair_fields hq
  have kind := Option.some.inj (decode_kind kq (some p.kind) (ap.code.symm.trans aq.code))
  have disjoint : ∀ k ∈ f.kinds, ∀ l ∈ f'.kinds, k = l → f = f' := by
    cases f <;> cases f' <;> decide
  have address := congrArg BitVec.toNat (ap.address.symm.trans aq.address)
  rw [address_toNat hA op, address_toNat hB oq] at address
  have offset : p.offset = q.offset := by omega
  refine ⟨disjoint _ kp _ kq kind, ?_, by omega⟩
  exact congrArg₂ StraddlePair.mk kind offset

/-- The key words of a decoded row recover the row's access kind, RAM word and byte offset, when
the row's RAM word and the base word are below $2^{61}$. The value part is
`straddleLink_gives_agreement`'s. -/
theorem keyAgreement_of_keyAgrees {config : Configuration} {row : BytecodeRow} {base : BaseWords}
    {parts : SourceParts} {pair : StraddlePair} {baseWord : ℕ} (member : pair ∈ family.pairs)
    (ram : parts.ramIndex.toNat < 2 ^ 61) (word : baseWord < 2 ^ 61)
    (agree : KeyAgrees (linkCycleOf config row base parts).key pair baseWord) :
    KeyAgreement config row parts pair baseWord := by
  obtain ⟨kind, offset⟩ := pair_fields member
  have decoded : (linkCycleOf config row base parts).key.address.toNat =
      8 * parts.ramIndex.toNat + parts.pos.toNat % 8 := ramAddress_toNat row base parts 0 ram
  rw [agree.address, address_toNat word offset] at decoded
  exact ⟨decode_kind kind _ agree.code, by omega, by omega⟩

end BinaryJoltQed.Piop.Straddle
