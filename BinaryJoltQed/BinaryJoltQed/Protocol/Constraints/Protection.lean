import BinaryJoltQed.Protocol.Constraints.Entries
import Mathlib.Data.ZMod.Basic

/-!
# Constraint entries: RAM protection

`ProtectedStoresKeep` states an ideal table property over the domain `ProtectedWord`.
Rust's `memory.read` and `memory.value` batches use sampled protection claims
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`).
Lean proves the entry for honest runs that keep the protected words and assumes it in the
protected Sail lift. The probabilistic argument from acceptance to the entry remains open.

The protected words are given by the word intervals `ws` of
`common/src/protected_words.rs::ProtectedWords::ranges`, the list `EvalContext.protectedWords`
carries. `Tables.protectedMask ws` is the mask $C$ that the verifier evaluates. Over a field of
characteristic two it is the image of its value over $\mathbb F_2$, so `ProtectedWord` reads it
there and needs no hypothesis that the intervals are disjoint.

The conventions are those of `Protocol/Constraints.lean`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)
open Tables (PublicRows logKRam logKBytecode)

/-- Word `k` is protected: the mask $C$ of the intervals `ws` (`Tables.protectedMask`) is 1 at
`k` over $\mathbb F_2$. On the sorted, disjoint intervals of `ProtectedWords::ranges` this says
that `k` lies in one of them, which by `ProtectedWords::new` holds exactly when the word
overlaps the code hull $[\mathrm{pc}_{\rm base},\mathrm{pc}_{\rm base}+4\cdot\mathrm{extent})$,
the stack canary, the input region or an advice region. -/
def ProtectedWord {n : ℕ} (ws : List (ℕ × ℕ)) (k : Fin (2 ^ n)) : Prop :=
  Tables.protectedMask (R := ZMod 2) ws k = 1

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}

/-- **Protected stores keep.** No store changes a protected word: for every cycle `j` and bit
`i`, $\sum_k \mathrm{RamRa}[k,j]\,C[k]\,\mathrm{Store}[j]\,\mathrm{Inc}[i,j]=0$, with $C$ the
mask `Tables.protectedMask ws`. With one-hot RAM chunks (`RamAccess`) the sum is
$C[k_j]\,\mathrm{Store}[j]\,\mathrm{Inc}[i,j]$ at the word $k_j$ the cycle accesses, so a store
may write a protected word only with its existing value.

This is the Boolean form of the coefficient of $\gamma$ in the read relation
$Z(k,p,j)=\mathrm{RamVal}(k,p,j)+\gamma\,C(k)\,\mathrm{Store}(j)\,\mathrm{Inc}(p,j)$
(`Tables.protectedRamVal`, `docs/book/src/03-execution.md`). The informal soundness argument
fixes the native read discrepancy before $\gamma$.
A nonzero protected increment table can evaluate to zero at the sampled bit and cycle points, which is the multilinear
identity-test error. Conditional on a nonzero evaluation there, the independent $\gamma$ fold
masks it with probability at most $1/|\mathbb F|$. Batches: `memory.read` (`RamReadChecking`
with the protection of `RamProtection::draw`) and `memory.value` (`RamValEvaluation`, which
removes the term from the history). Rust:
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::output`,
`crates/binary-jolt-kernels/src/ram/protection.rs::Protection::new`. -/
def ProtectedStoresKeep (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (ws : List (ℕ × ℕ)) : Prop :=
  ∀ (i : Fin 64) (j : Fin T),
    (∑ k, Tables.ramRa widths bits k j * Tables.protectedMask ws k) *
      Tables.store widths bits pub j * Tables.incTable bits i j = 0

end BinaryJoltQed.Protocol
