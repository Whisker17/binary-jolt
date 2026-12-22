import BinaryJoltQed.Piop.VirtualOperands.Source
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Ring.Defs

/-!
# Weights of virtual-operand claims

A weight gives a coefficient to bit `b` of record `i` of one record table. Rust sends it as an
ordered list of tensors, each a public table on an aligned window of records. Before it draws
any coefficient, the verifier checks every tensor against the source shape and the record
dimension of the table. A record table points each live record at one trace cycle, and the
verifier pushes a record weight to the common trace domain through these pointers. Tables of
different dimensions therefore meet only on the trace domain.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [CommRing F]

variable (F) in
/-- A function of a record or cycle index and a bit index. -/
abbrev Weight := ℕ → ℕ → F

/-- The most tensors in one translated list.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::MAX_TERMS` -/
def maxTerms : ℕ := 64

variable (F) in
/-- One tensor of a weight: a coefficient times a public table on the aligned window of
$2^k$ records at `start`, where $k$ is `localLog`. Rust factors the table into a low table and
an equality tensor on the remaining window coordinates. The model keeps their product.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor` -/
structure Tensor where
  /-- The coefficient. -/
  coefficient : F
  /-- The first record of the window. -/
  start : ℕ
  /-- The window exponent $k$. -/
  localLog : ℕ
  /-- The bit positions of the table: 64 for a word and bit zero for a scalar. -/
  bits : Shape
  /-- The entry at window record `i` and bit `b`. -/
  table : Weight F

/-- The tensor's value at record `i` and bit `b`, zero outside its window and bit positions. -/
def Tensor.eval (τ : Tensor F) (i b : ℕ) : F :=
  if τ.start ≤ i ∧ i < τ.start + 2 ^ τ.localLog ∧ b < τ.bits.width then
    τ.coefficient * τ.table (i - τ.start) b
  else 0

/-- The tensor fits a record table of $2^d$ records: its window is aligned and lies below $2^d$.
The constructor checks the alignment, and `fits` the rest.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor::fits`,
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor::new` -/
def Tensor.fits (τ : Tensor F) (d : ℕ) : Bool :=
  τ.start % 2 ^ τ.localLog == 0 && τ.localLog ≤ d &&
    τ.start / 2 ^ τ.localLog < 2 ^ (d - τ.localLog)

variable (F) in
/-- A weight as Rust sends it: an ordered list of tensors.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega` -/
abbrev Omega := List (Tensor F)

/-- The weight that the tensors sum to. -/
def Omega.eval (ω : Omega F) : Weight F :=
  fun i b => (ω.map (·.eval i b)).sum

/-- The weight passes the shape check: every tensor has the source's shape and fits $2^d$
records. A tensor of the wrong shape fails even when its table is zero.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::fits` -/
def Omega.fits (ω : Omega F) (shape : Shape) (d : ℕ) : Bool :=
  ω.all fun τ => τ.bits == shape && τ.fits d

/-- The weighted sum $\sum_{c < 2^{\log T}} \sum_{b < 64} W(c, b)\, S(c, b)$ over the trace
domain. -/
def pair (logT : ℕ) (W S : Weight F) : F :=
  ∑ c ∈ Finset.range (2 ^ logT), ∑ b ∈ Finset.range 64, W c b * S c b

/-- A record table: $2^d$ records, of which the first `live` are live, each pointing at one
trace cycle. `crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordShape` -/
structure RecordTable where
  /-- The record dimension $d$. -/
  logRecords : ℕ
  /-- The live prefix. -/
  live : ℕ
  /-- The cycle of each record. -/
  pointer : ℕ → ℕ

/-- The table fits a trace of $2^{\log T}$ cycles: at most one record per cycle, at most
$2^d$ live records, and every live pointer inside the trace.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordShape::new` -/
def RecordTable.Valid (T : RecordTable) (logT : ℕ) : Prop :=
  T.logRecords ≤ logT ∧ T.live ≤ 2 ^ T.logRecords ∧ ∀ i < T.live, T.pointer i < 2 ^ logT

/-- The push of a record weight to the trace domain: cycle `c` receives the weights of the live
records that point at it.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordCheck` -/
def RecordTable.push (T : RecordTable) (w : Weight F) : Weight F :=
  fun c b => ∑ i ∈ Finset.range T.live, if T.pointer i = c then w i b else 0

end BinaryJoltQed.Piop.VirtualOperands
