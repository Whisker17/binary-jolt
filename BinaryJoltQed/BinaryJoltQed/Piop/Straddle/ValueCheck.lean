import BinaryJoltQed.Piop.Straddle.BitMap
import BinaryJoltQed.Piop.VirtualOperands.Registration
import Mathlib.Data.Fin.VecNotation

/-!
# The crossing value check

Before slot routing, the verifier tests the bit equations of every occupied crossing family at
one random point, loads before stores. It draws $\upsilon$ of length $m$ over the records,
followed by $\theta$ of length 6 for loads or 7 for stores over the output bits, whose seventh
coordinate selects a store lane. Write $E_g = \mathrm{eq}(\upsilon, g)$, $t_i = \mathrm{eq}(\theta, i)$
and $s(g)$ for the live selector. The identity tested is

* load: $\sum_{g,z} E_g\, s(g)\, t_z\, (O(\sigma(g), z) + R_h[z]) = 0$,
* store: $\sum_{g,\ell,z} E_g\, t_{64\ell+z}\, (D_\ell(g)[z] + s(g)\,[0 \le v < 8w]\,(M_\ell[z] + S[v])) = 0$,

where $O$ is `RdOut` and $S$ is `RdPreValue` at the record's cycle $\sigma(g)$, and $M_0, M_1$ are
the words at $A, A + 1$ before that cycle. The store increment $D$ is unmasked, so the test
forces it to zero outside the write interval and on every unused rank.

The verifier never sees these words. It sends the transposed bit weights of each class through
the public tiles as three record weights, on the trace word and on the two old words, and the
prover answers with one value per weight, plus the store increment's value. The verifier rejects
a wrong count or a nonzero sum before it absorbs the values. It then registers the trace value as
a mixed claim under one coefficient $\lambda$, the two old-word values as RAM endpoints under the
lane coefficients, and the increment value as a committed functional over the whole increment
segment, without a coefficient.

A false bit equation makes the value polynomial nonzero, which vanishes at the random point with
probability at most $(m + 6)/|F|$ or $(m + 7)/|F|$. After that, the four true values sum to a
nonzero field element while the sent ones sum to zero, so some sent value is false. A false
increment value is left to the reduction. A false trace or old-word value survives the
registration for at most $|F|^2$ of the $|F|^3$ coefficient vectors.

## Main definitions

* `Family.valueSource`: the trace source of each family.
* `tileWeights`: the three record weights, one tensor per public tile.
* `ValueShape`, `ValueWitness`: the public table and the values the identity reads.
* `ValueWitness.residual`, `valuePoly`: the per-bit equations and their tested combination.
* `ValueFields`, `readValues`: the sent values and the check before absorbing them.
* `trueFields`: the true value of each weight.
* `traceClaim`, `RamEndpoint`, `registeredResidual`: the registration of the values.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands
open BinaryJoltQed.Records.PublicTiles

/-- The trace source that a family's value identity reads: the result `RdOut` of a load and the
source word `RdPreValue` of a store.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def Family.valueSource : Family → SourceId
  | .load => .rdOut
  | .store => .rdPreValue

/-- The three record weights of the value check, in the order the prover answers them: the
trace word, then the old words at $A$ and $A + 1$.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint` -/
inductive Component
  /-- The trace word of the family's source. -/
  | trace
  /-- The old word at $A$. -/
  | low
  /-- The old word at $A + 1$. -/
  | high
  deriving DecidableEq, Repr

variable {F : Type} [CommRing F]

/-- The transposed table of one component.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::backwards` -/
def backward (family : Family) (pair : Reduce.Ports.StraddlePair) (bits : ℕ → F) :
    Component → ℕ → F
  | .trace => backTrace family pair bits
  | .low => backWord family pair bits 0
  | .high => backWord family pair bits 1

/-- The tensor of one tile: the equality weight of the tile's fixed high record coordinates times,
on each record of the tile window, the equality weight of its low coordinates and the class's
bit table. -/
def tileTensor {α : Type} {m : ℕ} (υ : Fin m → F) (t : Tile α) (table : ℕ → F) : Tensor F where
  coefficient := t.highWeight υ
  start := t.offset
  localLog := t.logSize
  bits := .word
  table := fun i b => cubeWeight (subPoint υ 0 t.logSize) i * table b

/-- **The value-check weights**: for each component, one tensor per public tile, in tile order,
each with the transposed table of the tile's class at the bit point $\theta$.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::tile_weights` -/
def tileWeights (family : Family) (census : Census (Fin family.flagCount)) {m : ℕ}
    (υ : Fin m → F) (θ : Fin family.valueBits → F) (k : Component) : Omega F :=
  census.tiles.map fun t => tileTensor υ t (backward family (family.pair t.classId) (cubeWeight θ) k)

/-- The public table of one crossing family: its class census, its record dimension $m$, its
physical rank count and the committed view of the store increment.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortGeometry` -/
structure ValueShape (family : Family) where
  /-- The live count of each class. -/
  census : Census (Fin family.flagCount)
  /-- The record dimension $m$. -/
  logRecords : ℕ
  /-- The physical ranks of the record segments, which the increment read covers. -/
  ranks : ℕ
  /-- The committed view of the store increment. -/
  deltaView : ℕ

/-- The table holds its live records and its physical ranks: $L \le R \le 2^m$. -/
def ValueShape.Valid {family : Family} (shape : ValueShape family) : Prop :=
  shape.census.live ≤ shape.ranks ∧ shape.ranks ≤ 2 ^ shape.logRecords

variable (F) in
/-- What the value identity reads: the record pointers, the trace sources on the trace domain,
the two old words of every rank as ring elements, and the committed tables. -/
structure ValueWitness where
  /-- The cycle of each record. -/
  pointer : ℕ → ℕ
  /-- The trace sources, by cycle and bit. -/
  sources : SourceId → Weight F
  /-- The bits of the words at $A + \ell$ before the record's cycle, by rank, lane and bit. -/
  oldWords : ℕ → ℕ → ℕ → F
  /-- The committed tables, by view, rank and column. -/
  committed : Committed F

/-- The record table of a family under a witness's pointers. -/
def ValueShape.table {family : Family} (shape : ValueShape family) (w : ValueWitness F) :
    RecordTable :=
  ⟨shape.logRecords, shape.census.live, w.pointer⟩

/-- The equation of output bit `i` at rank `g`: the store increment bit on a physical rank, plus,
on a live rank of class $h$, the forward value of $h$ on the trace word at the record's cycle and
the two old words. The bit equations hold when every residual vanishes. -/
def ValueWitness.residual {family : Family} (w : ValueWitness F) (shape : ValueShape family)
    (g i : ℕ) : F :=
  (if family = .store ∧ g < shape.ranks then w.committed shape.deltaView g i else 0) +
  match shape.census.unrank g with
  | some (h, _) =>
    forward family (family.pair h) (w.sources family.valueSource (w.pointer g)) (w.oldWords g) i
  | none => 0

/-- **The value polynomial**: the residuals weighted by $\mathrm{eq}(\upsilon, g)\,\mathrm{eq}(\theta, i)$
over the $2^m$ ranks and the output bits. -/
def valuePoly {family : Family} (shape : ValueShape family) (w : ValueWitness F)
    (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F) : F :=
  ∑ g ∈ Finset.range (2 ^ shape.logRecords), ∑ i ∈ Finset.range family.outputWidth,
    cubeWeight υ g * cubeWeight θ i * w.residual shape g i

variable (F) in
/-- The values of the three weights, and of the store increment for a store.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
structure ValueFields where
  /-- The trace value. -/
  trace : F
  /-- The value on the old word at $A$. -/
  low : F
  /-- The value on the old word at $A + 1$. -/
  high : F
  /-- The value of the store increment, absent for a load. -/
  delta : Option F

/-- The sum of the values. -/
def ValueFields.total (v : ValueFields F) : F :=
  v.trace + v.low + v.high + v.delta.getD 0

/-- The discrepancies of the three registered values: the true value minus the sent one. -/
def ValueFields.discrepancy (sent truth : ValueFields F) : Fin 3 → F :=
  ![truth.trace - sent.trace, truth.low - sent.low, truth.high - sent.high]

/-- **The check before absorbing**: three values for a load and four for a store, summing to zero.
Anything else rejects before the transcript absorbs the values or draws a coefficient.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def readValues [DecidableEq F] (family : Family) (values : List F) : Option (ValueFields F) :=
  match family, values with
  | .load, [t, l, h] => if t + l + h = 0 then some ⟨t, l, h, none⟩ else none
  | .store, [t, l, h, d] => if t + l + h + d = 0 then some ⟨t, l, h, some d⟩ else none
  | _, _ => none

/-- The true value of a weight on one old word: the weight on each rank paired with that rank's
old word. -/
def ramValue {family : Family} (shape : ValueShape family) (w : ValueWitness F) (lane : ℕ)
    (ω : Omega F) : F :=
  ∑ g ∈ Finset.range (2 ^ shape.logRecords), ∑ z ∈ Finset.range 64,
    Omega.eval ω g z * w.oldWords g lane z

/-- The read of the store increment: every physical rank weighted by $\mathrm{eq}(\upsilon, g)$,
times the equality table of $\theta$ over both lanes. A load has none.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
def deltaReads : (family : Family) → ValueShape family → (ℕ → F) →
    (Fin family.valueBits → F) → List (TensorRead F)
  | .load, _, _, _ => []
  | .store, shape, record, θ => [deltaRead shape.deltaView shape.ranks record θ]

/-- **The true values** of the three weights and of the store increment. The trace value pushes
the trace weight through the record pointers to the trace domain of $2^{\log T}$ cycles. -/
def trueFields {family : Family} (logT : ℕ) (shape : ValueShape family) (w : ValueWitness F)
    (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F) : ValueFields F where
  trace := pair logT ((shape.table w).push (Omega.eval (tileWeights family shape.census υ θ .trace)))
    (w.sources family.valueSource)
  low := ramValue shape w 0 (tileWeights family shape.census υ θ .low)
  high := ramValue shape w 1 (tileWeights family shape.census υ θ .high)
  delta := if family = .store then
    some ((deltaReads family shape (cubeWeight υ) θ).map (·.eval w.committed)).sum else none

/-- The trace terms of a weight: consecutive chunks of at most `maxTerms` tensors on the family's
source, or one empty term when the weight has no tensor.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def traceTerms (source : SourceId) (ω : Omega F) : List (Term F) :=
  if ω.isEmpty then [⟨source, []⟩]
  else (List.range ((ω.length + maxTerms - 1) / maxTerms)).map fun k =>
    ⟨source, (ω.drop (maxTerms * k)).take maxTerms⟩

/-- **The trace claim**: the chunked trace weight with the sent trace value, and for a store the
increment read with the sent increment value as its committed functional.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def traceClaim {family : Family} (shape : ValueShape family) (υ : Fin shape.logRecords → F)
    (θ : Fin family.valueBits → F) (sent : ValueFields F) : MixedClaim F where
  trace := traceTerms family.valueSource (tileWeights family shape.census υ θ .trace)
  traceValue := sent.trace
  committed := match sent.delta with
    | some d => [⟨deltaReads family shape (cubeWeight υ) θ, d⟩]
    | none => []

variable (F) in
/-- One old-word endpoint: the lane it reads, its weight and its sent value. Port registration
scales it by its lane coefficient. This is the smallest local form of the port gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortGatherEndpoint` -/
structure RamEndpoint where
  /-- The old word, $A$ for lane zero and $A + 1$ for lane one. -/
  lane : ℕ
  /-- The weight on the records. -/
  weight : Omega F
  /-- The sent value. -/
  value : F

/-- The two old-word endpoints of a family's value check, low lane first.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def ramEndpoints {family : Family} (shape : ValueShape family) (υ : Fin shape.logRecords → F)
    (θ : Fin family.valueBits → F) (sent : ValueFields F) : List (RamEndpoint F) :=
  [⟨0, tileWeights family shape.census υ θ .low, sent.low⟩,
    ⟨1, tileWeights family shape.census υ θ .high, sent.high⟩]

/-- The residual of an endpoint under its coefficient: the coefficient times its true value minus
its sent value. -/
def RamEndpoint.residual {family : Family} (shape : ValueShape family) (w : ValueWitness F)
    (e : RamEndpoint F) (coefficient : F) : F :=
  coefficient * (ramValue shape w e.lane e.weight - e.value)

/-- **The registered residual** of a family's value check under the coefficients
$(\lambda, \lambda_{\mathrm{low}}, \lambda_{\mathrm{high}})$, drawn together after the values: the
trace claim's gather residual under $\lambda$ plus both endpoint residuals under their lane
coefficients. The increment's functional passes to the reduction unscaled.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def registeredResidual {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (υ : Fin shape.logRecords → F) (θ : Fin family.valueBits → F)
    (sent : ValueFields F)
    (checked : validate shape.logRecords [traceClaim shape υ θ sent] = .ok ())
    (χ : Fin 3 → F) : F :=
  residual logT w.sources
      ((register (d := shape.logRecords) ⟨[traceClaim shape υ θ sent], checked⟩
        fun _ => χ 0).1.map (shape.table w, ·)) +
    (List.zipWith (fun e c => RamEndpoint.residual shape w e c) (ramEndpoints shape υ θ sent)
      [χ 1, χ 2]).sum

end BinaryJoltQed.Piop.Straddle
