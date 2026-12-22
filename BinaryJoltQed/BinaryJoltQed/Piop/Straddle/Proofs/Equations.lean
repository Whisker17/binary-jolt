import BinaryJoltQed.Piop.Straddle.ValueCheck
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank
import Batteries.Data.BitVec.Lemmas
import Mathlib.Algebra.CharP.Two
import Mathlib.Algebra.Field.Defs

/-!
# The bit equations of crossing records

The forward word maps agree with the record semantics of `Rv64i.StraddleRecord`. Over a field of
characteristic two with Boolean inputs, the output equations of a record vanish exactly when the
trace word is the load result, or when the committed increment is the store increment. The value
check's residual at a rank is that record's equations, so a vanishing residual at every Boolean
rank recovers the record equations of every live rank and a zero increment on every stored
inactive rank.

## Main results

* `resultWord_eq_loadResult`, `deltaWord_eq_increment`: agreement with the record semantics.
* `load_equations_iff`, `store_equations_iff`: the Boolean equations in characteristic two.
* `residual_load_iff`, `residual_store_iff`, `residual_store_inactive_iff`: the residual of one
  rank.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Bytecode
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Piop.VirtualOperands
open BinaryJoltQed.Records.PublicTiles

/-- The forward load map is the record's load result. -/
theorem resultWord_eq_loadResult (r : Rv64i.StraddleRecord) :
    resultWord ⟨r.kind, r.offset⟩ r.oldPair = r.loadResult := by
  apply BitVec.eq_of_getLsbD_eq
  intro z hz
  rw [resultWord, BitVec.getLsbD_ofFnLE, dite_eq_left hz, resultBit,
    Rv64i.StraddleRecord.loadResult]
  by_cases discard : r.kind.discards
  · simp only [ite_eq_left discard]
    exact (BitVec.getLsbD_zero (w := 64) (i := z)).symm
  simp only [ite_eq_right discard, BitVec.getLsbD_ofFnLE, dite_eq_left hz]
  split_ifs <;> rfl

/-- The forward store map is the record's increment on both lanes. -/
theorem deltaWord_eq_increment (r : Rv64i.StraddleRecord) (store : r.kind.isStore = true)
    (lane : Fin 2) : deltaWord ⟨r.kind, r.offset⟩ r.oldPair r.source lane = r.increment lane := by
  rw [deltaWord, Rv64i.StraddleRecord.increment, ite_eq_left store]
  apply congrArg BitVec.ofFnLE
  funext z
  have mask (i : ℕ) : (8 * r.offset ≤ i ∧ i - 8 * r.offset < 8 * r.kind.width) ↔
      (8 * r.offset ≤ i ∧ i < 8 * r.offset + 8 * r.kind.width) := by omega
  simp only [deltaBit, mask]
  split <;> rfl

/-- In characteristic two, the ring image of an exclusive or is the sum of the images. -/
theorem boolF_xor {F : Type} [CommRing F] [CharP F 2] (a b : Bool) :
    (boolF (a ^^ b) : F) = boolF a + boolF b := by
  cases a <;> cases b <;> simp [boolF, CharTwo.add_self_eq_zero]

/-- **The load equations.** In characteristic two, the output equations of a load class vanish on
all 64 bits exactly when the output word is the load result of the old pair. -/
theorem load_equations_iff {F : Type} [Field F] [CharP F 2] (pair : StraddlePair)
    (out : BitVec 64) (old : BitVec 128) :
    (∀ z < 64, forward .load pair (wordBits out : ℕ → F) (pairBits old) z = 0) ↔
      out = resultWord pair old := by
  have bits (a b : Bool) : (boolF a : F) = boolF b ↔ a = b := by
    cases a <;> cases b <;> simp [boolF]
  rw [BitVec.eq_of_getLsbD_eq_iff]
  refine forall_congr' fun z => forall_congr' fun hz => ?_
  rw [forward, ite_eq_left hz, CharTwo.add_eq_zero, resultWord, BitVec.getLsbD_ofFnLE, dite_eq_left hz]
  cases resultBit pair z with
  | none => exact bits _ false
  | some j =>
    simp only [Option.elim, wordBits, pairBits, Nat.div_add_mod, bits]

/-- **The store equations.** In characteristic two, the committed increment bits `D` plus the
masked parts vanish on all 128 bits exactly when `D` holds the store increment of the old pair
and the source, lane by lane. Outside the mask this forces `D` to zero. -/
theorem store_equations_iff {F : Type} [Field F] [CharP F 2] (pair : StraddlePair)
    (source : BitVec 64) (old : BitVec 128) (D : ℕ → F) :
    (∀ i < 128, D i + forward .store pair (wordBits source) (pairBits old) i = 0) ↔
      ∀ lane < 2, ∀ z < 64, D (64 * lane + z) = boolF ((deltaWord pair old source lane).getLsbD z) := by
  have bit (lane z : ℕ) (hl : lane < 2) (hz : z < 64) :
      D (64 * lane + z) + forward .store pair (wordBits source) (pairBits old) (64 * lane + z) = 0 ↔
        D (64 * lane + z) = boolF ((deltaWord pair old source lane).getLsbD z) := by
    rw [CharTwo.add_eq_zero, forward, ite_eq_left (by omega : 64 * lane + z < 128),
      show (64 * lane + z) / 64 = lane by omega, show (64 * lane + z) % 64 = z by omega,
      deltaWord, BitVec.getLsbD_ofFnLE, dite_eq_left hz]
    cases deltaBit pair lane z with
    | none => rfl
    | some v => simp only [Option.elim, pairBits, wordBits, boolF_xor]
  constructor
  · intro h lane hl z hz
    exact (bit lane z hl hz).mp (h _ (by omega))
  · intro h i hi
    have hl : i / 64 < 2 := by omega
    have hz : i % 64 < 64 := by omega
    simpa only [Nat.div_add_mod] using (bit _ _ hl hz).mpr (h _ hl _ hz)

variable {F : Type} [Field F] [CharP F 2]

/-- **The residual of a live load rank.** When the record's cycle holds the output word `out` and
its old words are the bits of `old`, the residual vanishes on all 64 output bits exactly when
`out` is the load result of the rank's class. -/
theorem residual_load_iff (shape : ValueShape .load) (w : ValueWitness F) {g : ℕ}
    {h : Fin Family.load.flagCount} {j : ℕ} (hu : shape.census.unrank g = some (h, j))
    (out : BitVec 64) (old : BitVec 128)
    (hout : w.sources .rdOut (w.pointer g) = wordBits out) (hold : w.oldWords g = pairBits old) :
    (∀ i < 64, w.residual shape g i = 0) ↔ out = resultWord (Family.load.pair h) old := by
  simp only [ValueWitness.residual, hu, Family.valueSource, hout, hold, reduceCtorEq,
    false_and, ↓reduceIte, zero_add]
  exact load_equations_iff (F := F) _ _ _

/-- **The residual of a live store rank.** When the record's cycle holds the source word `source`
and its old words are the bits of `old`, the residual vanishes on all 128 output bits exactly
when the committed increment of the rank holds the store increment of its class, lane by lane. -/
theorem residual_store_iff (shape : ValueShape .store) (valid : shape.Valid) (w : ValueWitness F)
    {g : ℕ} {h : Fin Family.store.flagCount} {j : ℕ} (hu : shape.census.unrank g = some (h, j))
    (source : BitVec 64) (old : BitVec 128)
    (hsource : w.sources .rdPreValue (w.pointer g) = wordBits source)
    (hold : w.oldWords g = pairBits old) :
    (∀ i < 128, w.residual shape g i = 0) ↔
      ∀ lane < 2, ∀ z < 64, w.committed shape.deltaView g (64 * lane + z) =
        boolF ((deltaWord (Family.store.pair h) old source lane).getLsbD z) := by
  have live : g < shape.census.live := (shape.census.unrank_isSome_iff g).mp (by simp [hu])
  have stored : g < shape.ranks := lt_of_lt_of_le live valid.1
  simp only [ValueWitness.residual, hu, Family.valueSource, hsource, hold, stored,
    and_self, ↓reduceIte]
  exact store_equations_iff _ _ _ _

/-- **The residual of a stored inactive store rank** is its committed increment, so it vanishes
on all 128 bits exactly when that increment is zero. -/
theorem residual_store_inactive_iff (shape : ValueShape .store) (w : ValueWitness F) {g : ℕ}
    (hu : shape.census.unrank g = none) (stored : g < shape.ranks) :
    (∀ i < 128, w.residual shape g i = 0) ↔ ∀ i < 128, w.committed shape.deltaView g i = 0 := by
  simp only [ValueWitness.residual, hu, stored, and_self, ↓reduceIte, CharTwo.add_eq_zero]

end BinaryJoltQed.Piop.Straddle
