import BinaryJoltQed.Refinement.Relation

/-!
# The words a store must keep

The words a store must keep: `wordHolds`, `CodeWord`, `KeepsWords` and `RunKeeps`, and the
words a store writes: `storeWords` and the frame `store_frame`.

A machine store may change a byte of a listed instruction, while `Represents.intact` requires
Sail's copy of that byte to keep its image value. A store refines Sail when it keeps every word
that holds a listed instruction byte (`KeepsWords (CodeWord prog w)`). `KeepsWords` ranges over
every word of the window, so it covers a store that changes one word and a misaligned store that
changes two. `store_frame` shows that a store changes no other word, so a store keeps a set
of words exactly when it keeps the members of that set among its one or two written words.

## Main definitions

* `CodeWord`: the window doublewords that hold a byte of a listed instruction.
* `KeepsWords`: a step leaves every doubleword of a given set unchanged.
* `storeWords`: the one or two doublewords a store writes.
* `StoreFrame`: a store leaves every doubleword outside `storeWords` unchanged.

## Main results

* `store_frame`: the machine satisfies `StoreFrame`.
-/

namespace BinaryJoltQed.Rv64i

variable {K : Nat}

/-- RAM word `k` above `lowestAddress` holds the byte at address `addr`. -/
def wordHolds (lowestAddress : Word) (k addr : Nat) : Prop :=
  lowestAddress.toNat + 8 * k ≤ addr ∧ addr < lowestAddress.toNat + 8 * k + 8

/-- Word `k` of the window holds a byte of an instruction that `prog` lists. -/
def CodeWord (prog : Program) (w : Window K) (k : Fin K) : Prop :=
  ∃ pc i, prog pc = some i ∧ ∃ b < 4, wordHolds w.lowestAddress k.val (pc.toNat + b)

/-- From `σ` to `σ'`, every word in `keep` keeps its value. -/
def KeepsWords (keep : Fin K → Prop) (σ σ' : State K) : Prop :=
  ∀ k, keep k → σ'.ram k = σ.ram k

/-- Each of the first `n` steps of the run of `prog` from `σ₀` keeps every word in `keep`. -/
def RunKeeps (prog : Program) (w : Window K) (n : Nat) (σ₀ : State K) (keep : Fin K → Prop) :
    Prop :=
  ∀ m < n, ∀ σ σ', run prog w m σ₀ = some σ → step prog w σ = some σ' → KeepsWords keep σ σ'

/-- `storeWords first offset width index` says that a store of `width` bytes starting at byte
`offset` of doubleword `first` writes doubleword `index`. It writes `first`, and also
`first + 1` exactly when the store spans two doublewords ($\mathrm{offset} + \mathrm{width} > 8$).
`crates/binary-jolt-tracer/src/source_trace/ram.rs::AccessWidth::store_records` -/
def storeWords {wordCount : Nat} (first : Fin wordCount) (offset width : Nat)
    (index : Fin wordCount) : Prop :=
  index = first ∨ (8 < offset + width ∧ index.val = first.val + 1)

/-- **Store frame.** A store changes no doubleword outside the one or two it writes. If
`Window.locate` places the store at doubleword `first` and byte offset `offset`, and the machine
executes it from `before` to `after`, then every doubleword outside
`storeWords first offset operation.width` has the same value in `after` as in `before`.

A consequence is that a store that must keep a set of protected doublewords (`KeepsWords`)
needs checking only at its first doubleword and, when it spans two, at the second. The
location premise names `first` and `offset`; it is the location `exec` computes. -/
def StoreFrame : Prop :=
  ∀ {wordCount : Nat} (window : Window wordCount) (before after : State wordCount)
    (operation : StoreOp) (source base : Reg) (immediate : BitVec 12)
    (first : Fin wordCount) (offset : Nat),
    window.locate (before.read base + sext immediate) operation.width = some (first, offset) →
    exec window (.store operation source base immediate) before = some after →
    ∀ index, ¬ storeWords first offset operation.width index → after.ram index = before.ram index

/-- A store changes no doubleword outside the one or two it writes. -/
theorem store_frame : StoreFrame := by
  intro wordCount window before after operation source base immediate first offset
    hLocation hExecute index hOutside
  have hOther : index ≠ first := fun hEqual => hOutside (.inl hEqual)
  simp only [exec, hLocation, Option.bind_eq_bind, Option.bind_some] at hExecute
  split at hExecute
  · cases hExecute
    exact ite_eq_right hOther
  · rename_i hCrosses
    have hNext : index.val ≠ first.val + 1 :=
      fun hEqual => hOutside (.inr ⟨by omega, hEqual⟩)
    cases hExecute
    simp only [ite_eq_right hOther, ite_eq_right hNext]

end BinaryJoltQed.Rv64i
