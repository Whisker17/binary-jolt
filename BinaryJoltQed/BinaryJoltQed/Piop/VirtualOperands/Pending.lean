import BinaryJoltQed.Piop.VirtualOperands.Exit

/-!
# The pending cycle claim of the slot prefix

The slot prefix leaves one pending claim: the word-bit point $r_{\mathrm{bit}}$, the common
gather coefficient $\alpha$ and the gather residual. The cycle batch joins it as a single trace
residual $c_{\mathrm{trace}}$, the gather residual plus the port fields. Rust keeps $\alpha$
once per gather, in gather order M, binary products, Xbigint, Keccak, then two per occupied
crossing family, and splits the pending claim among the providers that join the cycle batch.

The split gives the whole trace residual to one provider, in the priority Xbigint, the last
binary product, M, the crossings, and zero to every other one. Only the sum of the shares
matters to the cycle join. With no provider to receive it, the trace residual must be zero.
The split checks that the coefficient vector has exactly one entry per gather of the providers.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

variable {F : Type}

variable (F) in
/-- The claim that the slot prefix leaves for the cycle batch: the word-bit point, Rust's
coefficient vector, one copy of $\alpha$ per gather that entered the prefix, and the gather
residual.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::PendingCycleClaim` -/
structure PendingClaim where
  /-- The word-bit point $r_{\mathrm{bit}}$, the first six slot coordinates. -/
  bitPoint : Fin 6 → F
  /-- The coefficients of the gathers, in gather order. -/
  alphas : List F
  /-- The gather residual, the last prefix claim minus $c_{\mathrm{native}}$. -/
  residual : F

/-- The trace residual of the cycle join: the gather residual plus every port field.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit::trace` -/
def PendingClaim.trace [Add F] (p : PendingClaim F) (e : PortExit F) : F :=
  e.trace p.residual

/-- The gather counts of the providers of the slot prefix, in gather order.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
structure Providers where
  /-- The M gathers. -/
  integer : ℕ
  /-- The gathers of each occupied binary product, Xgf128 then Zbc. -/
  products : List ℕ
  /-- The Xbigint gathers. -/
  bigint : ℕ
  /-- The Keccak gathers. -/
  hash : ℕ
  /-- The occupied crossing families, load then store, each with a trace and a RAM gather. -/
  crossings : ℕ

/-- The number of gathers that the providers put into the prefix. -/
def Providers.gatherCount (p : Providers) : ℕ :=
  p.integer + p.products.sum + p.bigint + p.hash + 2 * p.crossings

/-- Some provider receives the trace residual: an M, binary or Xbigint gather, or a crossing. -/
def Providers.HasOwner (p : Providers) : Prop :=
  p.integer + p.products.sum + p.bigint ≠ 0 ∨ p.crossings ≠ 0

variable (F) in
/-- One provider's part of the pending claim: the shared word-bit point, its slice of the
coefficient vector and its residual share.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::PendingCycleClaim` -/
structure Part where
  /-- The word-bit point, copied from the pending claim. -/
  bitPoint : Fin 6 → F
  /-- The coefficients of the provider's gathers. -/
  alphas : List F
  /-- The provider's share of the trace residual. -/
  residual : F

/-- The part with the coefficients `alphas`, absent when there are none. -/
def part (bitPoint : Fin 6 → F) (alphas : List F) (residual : F) : Option (Part F) :=
  if alphas.isEmpty then none else some ⟨bitPoint, alphas, residual⟩

/-- Consecutive slices of the given lengths. -/
def slices : List ℕ → List F → List (List F)
  | [], _ => []
  | count :: counts, xs => xs.take count :: slices counts (xs.drop count)

/-- Every other entry, from the first: Rust's `step_by(2)`. -/
def everyOther : List F → List F
  | [] => []
  | [x] => [x]
  | x :: _ :: rest => x :: everyOther rest

variable (F) in
/-- The pending parts of the providers.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending` -/
structure Split where
  /-- The M part. -/
  integer : Option (Part F)
  /-- One part per binary product. -/
  products : List (Part F)
  /-- The Xbigint part. -/
  bigint : Option (Part F)
  /-- The Keccak part, which never receives the residual. -/
  hash : Option (Part F)
  /-- The crossing part, one coefficient per occupied family. -/
  scalar : Option (Part F)

/-- The split without a prefix: no part.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending` -/
def Split.empty : Split F :=
  ⟨none, [], none, none, none⟩

/-- Every part of a split, in provider order. -/
def Split.parts (s : Split F) : List (Part F) :=
  s.integer.toList ++ s.products ++ s.bigint.toList ++ s.hash.toList ++ s.scalar.toList

/-- The residual share of an optional part, zero when absent. -/
def Part.share [Zero F] : Option (Part F) → F
  | none => 0
  | some part => part.residual

/-- The sum of all residual shares. -/
def Split.total [AddCommMonoid F] (s : Split F) : F :=
  Part.share s.integer + (s.products.map (·.residual)).sum + Part.share s.bigint +
    Part.share s.hash + Part.share s.scalar

/-- **The split of the pending claim among the providers.** It cuts the coefficient vector into
the M, binary, Xbigint and Keccak slices and fails when the vector is too short. The remainder
must hold exactly two coefficients per crossing family, and every other one goes to the crossing
part. A binary product without a coefficient fails. With no provider to receive a nonzero trace
residual, the split fails. The trace residual goes to Xbigint if present, else to the last binary
product, else to M, else to the crossings. Every part keeps the word-bit point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
def Providers.split [AddCommMonoid F] [DecidableEq F] (p : Providers) (pending : PendingClaim F)
    (exit : PortExit F) : Option (Split F) :=
  let residual := pending.trace exit
  let n := p.integer
  let g := p.products.sum
  let b := p.bigint
  let h := p.hash
  let alphas := pending.alphas
  let scalar := alphas.drop (n + g + b + h)
  if alphas.length < n + g + b + h then none
  else if scalar.length ≠ 2 * p.crossings ∨ (scalar = [] ∧ n + g + b = 0 ∧ residual ≠ 0) then
    none
  else if 0 ∈ p.products then none
  else some
    { integer := part pending.bitPoint (alphas.take n) (if b + g = 0 then residual else 0)
      products := (slices p.products ((alphas.drop n).take g)).mapIdx fun index slice =>
        ⟨pending.bitPoint, slice,
          if b = 0 ∧ index + 1 = p.products.length then residual else 0⟩
      bigint := part pending.bitPoint ((alphas.drop (n + g)).take b) residual
      hash := part pending.bitPoint ((alphas.drop (n + g + b)).take h) 0
      scalar := part pending.bitPoint (everyOther scalar)
        (if n + g + b = 0 then residual else 0) }

end BinaryJoltQed.Piop.VirtualOperands
