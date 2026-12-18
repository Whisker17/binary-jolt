import BinaryJoltQed.Protocol.Tables.Public
import BinaryJoltQed.Verifier.Commitment.Interface

/-!
# Direct trace opening after the native phases

The input columns have already been absorbed. Each scalar draw halves the table,
starting at the highest sheet bit. The eight column coordinates come last.
The program stops at the trace request, before the commitment proof.
-/

namespace BinaryJoltQed.Piop.Openings.SheetFold

open Protocol Verifier Verifier.Transcript

variable {s t : ℕ}

/-- Bind the highest bit of a flat table. The two indices differ by the half length.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
def halve {n : ℕ} (x : F128) (values : Fin (2 ^ (n + 1)) → F128) (i : Fin (2 ^ n)) : F128 :=
  (1 + x) * values (Tables.concat i (0 : Fin (2 ^ 1))) +
    x * values (Tables.concat i (1 : Fin (2 ^ 1)))

/-- Fold in draw order, leaving the eight low column bits free.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
def fold : {s : ℕ} → (Fin s → F128) → (Fin (2 ^ (8 + s)) → F128) → Fin (2 ^ 8) → F128
  | 0, _, values => values
  | s + 1, π, values => fold (s := s) (Fin.tail π) (halve (π 0) values)

/-- The commitment reads the cycle bits first, then the sheet bits, both low first.
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening` -/
def request (cycle : Fin t → F128) (sheet : Fin s → F128) (ρ : Fin 8 → F128)
    (columns : Fin (2 ^ 8) → F128) : BitsOpening :=
  ⟨⟨t + s⟩, Array.ofFn ρ, Array.ofFn (Fin.append cycle sheet), Array.ofFn columns⟩

/-- The stream cursor must have reached the end of the plan without a failed phase.
`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseCursor::finish` -/
structure Cursor where
  failed : Bool
  next : ℕ
  planned : ℕ

/-- The two failures before the first opening draw.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
inductive Error where
  /-- Rust's `BinaryJoltVerifierError::Grinding(GrindingError::PlanNotExhausted)`.
  `crates/binary-jolt-verifier/src/grinding/vector.rs::GrindingError` -/
  | planNotExhausted
  /-- Rust's `BinaryJoltVerifierError::ProofDecode(ProofDecodeError::ProofShape)`, through the
  `From` conversion, not the outer `BinaryJoltVerifierError::ProofShape` variant.
  `crates/binary-jolt-verifier/src/error.rs::ProofDecodeError` -/
  | columnCount

/-- Draw a scalar and bind its sheet bit before the next round. The continuation
receives the challenges in draw order and the 256 remaining columns.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
def rounds : (s : ℕ) → (Fin (2 ^ (8 + s)) → F128) →
    ((Fin s → F128) → (Fin (2 ^ 8) → F128) → FS Error BitsOpening) → FS Error BitsOpening
  | 0, values, k => k Fin.elim0 values
  | s + 1, values, k => .draw 1 fun v =>
      rounds s (halve v[0] values) fun π => k (Fin.cons v[0] π)

/-- Rust's no-growth branch. The phase check precedes the length check. There is
no Open tag before the scalar draws or the final vector draw.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new` -/
def run (cursor : Cursor) (s : ℕ) (cycle : Fin t → F128) (columns : Array F128) :
    FS Error BitsOpening :=
  if cursor.failed || cursor.next != cursor.planned then .fail .planNotExhausted
  else if h : columns.size = 2 ^ (8 + s) then
    rounds s (fun i => columns[i.val]'(h.symm ▸ i.isLt)) fun π folded =>
      .draw 8 fun ρ => .pure (request cycle (π ∘ Fin.rev) ρ.get folded)
  else .fail .columnCount

end BinaryJoltQed.Piop.Openings.SheetFold
