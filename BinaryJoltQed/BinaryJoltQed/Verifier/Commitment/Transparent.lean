import VCVio.Algorithms.Keccak
import CompPoly.Fields.Binary.BF128Ghash.Impl
import BinaryJoltQed.Exec.Committed
import BinaryJoltQed.Verifier.Commitment.Interface

/-!
# The `TransparentBits` commitment

Rust's test commitment scheme, which the fixture proofs use (`TransparentBits`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits::read_opening`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits::verify_commit`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits::verify_opening`, over the
verifier half of `TransparentCore::<20>`: the digest, decoders and opening checks at
`transparent.rs::TransparentCore::digest`, `transparent.rs::TransparentCore::read_commitment`,
`transparent.rs::TransparentCore::read_rows`, `transparent.rs::TransparentCore::read_opening`,
`transparent.rs::TransparentCore::verify_commit` and
`transparent.rs::TransparentCore::verify_opening`). The commitment is a 32-byte digest of the table,
under the default `DIGEST_HASH` selection SHA3-256
(`crates/jolt-transcript/src/digest_hash.rs::DigestHash::Sha3_256`), and the opening proof is the
whole table, 32 bytes per row in Rust's `BitsRow` layout, which is the layout of `Exec.Committed`.
This module gives the wire decoders; `verifyCommit`, which checks the 20-bit row bound and then absorbs the digest
raw; and `checkOpening`, which makes the checks of `verify_opening` in Rust's order with Rust's
errors, ending with the 128 folded partials $(1+c)S_b+c\,S_{b+128}$ from the column sums.
`runDuplex_transparentBits_verifyCommit` and `runDuplex_transparentBits_verifyOpening` give the
transcript effect of the scheme fields, and `checkOpening_ok` gives the consequences of an accepted
opening. The last list of this note gives the three places where Lean differs from Rust.

- `verifyCommit` checks the geometry (`logRows ≤ 20`, `transparent.rs::TransparentCore::rows`)
  and absorbs the digest raw (`transparent.rs::TransparentCore::verify_commit`).
- `verifyOpening` has no transcript effect. `checkOpening` checks the geometry bound, retained
  geometry, row count, and digest in Rust's order with Rust's errors
  (`transparent.rs::TransparentCore::verify_opening`). The digest hashes `logRows` as a
  little-endian word followed by the rows (`transparent.rs::TransparentCore::digest`). Lean
  models the default `DIGEST_HASH` selection of SHA3-256
  (`crates/jolt-transcript/src/digest_hash.rs::DigestHash::Sha3_256`). The last checks cover the
  request dimensions (`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`,
  `crates/binary-jolt-verifier/src/commitment.rs::BitsClaim::validate_geometry`) and then the 128
  folded partials.

The partial claim $b<128$ is $v_b + c\,(v_b + v_{b+128})$ for the claimed column values $v$ and
the last column coordinate $c$ (`slice_claims`, `bridge.rs::slice_claims`, with `add_product`
$a + l\,r$, `crates/binary-jolt-verifier/src/whir/field.rs::OpeningField::add_product`). The
expected value is $(1+c)S[b] + c\,S[b+128]$ with $S$ the column sums at the row point. Lean
computes the weights as it visits the rows, with one product per split of the row index range.
Rust adds the folded weights $(1+c)\,\mathrm{eq}(r,j)$ and $c\,\mathrm{eq}(r,j)$ during its row pass
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`).
Distributivity gives `checkOpening_ok` in Rust's form.

`checkOpening_ok` is the theorem of an accepted opening: the digest of the opened table is the
retained commitment, and for every $b<128$ the claimed partial is
$\sum_j \mathrm{eq}(r,j)\big((1+c)\,B[j,b] + c\,B[j,b+128]\big)$ with $B$ the opened table. The
check is on the folded partials: they imply that the claimed scalar extension is right, but two
column claims can differ from the table while their folded partials agree, so the theorem does
not state one equality per column.

Lean differs from Rust in three places, none observable on the admitted path:
- `TransparentCore::rows` also rejects `log_rows > 32` and `log_rows ≥ usize::BITS`; both are
  implied by `log_rows ≤ 20`.
- `eq_index` can fail with `PointsError` for a point longer than the platform word; the shape
  check has already bounded the row point by 20 coordinates, so Lean has no such error.
- The wire decoders `readCommitment` and `readOpening` return `Option`, as Rust's `BitsWire::read`
  does (`transparent.rs::read_commitment`, `transparent.rs::read_rows`,
  `transparent.rs::TransparentCore::read_opening`); a proof whose opening has the wrong length fails
  to decode, and `checkOpening` checks the row count again, as `digest` does in Rust.
-/

namespace BinaryJoltQed.Verifier.Transparent

open Transcript Protocol Exec

/-- The rejections of `TransparentBits` (`TransparentError`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentError`), without the `Points`
variant, which the admitted path cannot reach. -/
inductive TransparentError where
  /-- `Dimension`: the row exponent exceeds the scheme's bound. -/
  | dimension (logRows : Nat)
  /-- `RowCount`: the opened table does not have `2^logRows` rows. -/
  | rowCount
  /-- `OpeningShape`: a point or the column vector has the wrong length, or the exponent is
  outside `1..=32`. -/
  | openingShape
  /-- `Geometry`: the opening's exponent differs from the retained one. -/
  | geometry
  /-- `Digest`: the opened table is not the committed one. -/
  | digest
  /-- `Evaluation`: a claimed partial differs from the table's. -/
  | evaluation
  deriving DecidableEq, Repr

/-- The largest admitted row exponent, the `LIMIT` of `TransparentCore::<20>`
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits::verify_commit`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits::verify_opening`). -/
def maxLogRows : Nat := 20

/-- The retained state: the geometry and the digest (`VerifierState`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::VerifierState`). -/
abbrev State := BitsGeometry × Vector UInt8 32

/-- `TransparentCore::rows` (`crates/binary-jolt-prover/src/commitment/transparent.rs::rows`):
reject an exponent above the bound. -/
def checkRows (g : BitsGeometry) : Except TransparentError Unit :=
  if g.logRows ≤ maxLogRows then .ok () else .error (.dimension g.logRows)

/-- Read one byte of the virtual concatenation. The lookup uses constant time and space
beyond the call to `b` for an index past `a`. -/
private def appendByte (a : ByteArray) (b : Nat → UInt8) (i : Nat) : UInt8 :=
  if i < a.size then a[i]! else b (i - a.size)

private theorem appendByte_eq (a b : ByteArray) (i : Nat) :
    appendByte a (fun j => b[j]!) i = (a ++ b)[i]! := by
  by_cases ha : i < a.size
  · have hab : i < (a ++ b).size := by rw [ByteArray.size_append]; omega
    rw [appendByte, ite_eq_left ha, getElem!_pos (a ++ b) i hab, ByteArray.getElem_append_left ha,
      getElem!_pos a i ha]
  · rw [appendByte, ite_eq_right ha]
    by_cases hb : i - a.size < b.size
    · have hab : i < (a ++ b).size := by rw [ByteArray.size_append]; omega
      rw [getElem!_pos (a ++ b) i hab, ByteArray.getElem_append_right (by omega),
        getElem!_pos b (i - a.size) hb]
    · have hab : ¬i < (a ++ b).size := by rw [ByteArray.size_append]; omega
      rw [getElem!_neg (a ++ b) i hab, getElem!_neg b (i - a.size) hb]

open VCVio.Algorithms.Keccak in
/-- Absorb `blocks` of 136 bytes from an indexed source. Each block costs one Keccak
permutation and 136 calls to `byte`, with $O(1)$ auxiliary space beyond the calls. -/
private def absorbBytes (blocks : Nat) (byte : Nat → UInt8) : Array UInt64 := Id.run do
  let mut s : Array UInt64 := Array.replicate 25 0
  for b in [0:blocks] do
    for i in [0:136] do
      let bv : UInt64 := (byte (b * 136 + i)).toNat.toUInt64
      s := s.set! (i / 8) (s[i / 8]! ^^^ (bv <<< ((i % 8) * 8).toUInt64))
    s := f1600 s
  return s

open VCVio.Algorithms.Keccak in
/-- SHA3-256 of `logRows` as a little-endian `u64` followed by the row bytes
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::digest`).
Reads the header, rows and SHA3 padding through separate byte sources. Takes linear
time in the number of row bytes and constant auxiliary space. -/
def digest (g : BitsGeometry) (rows : Committed) : ByteArray :=
  let header := le64 g.logRows.toUInt64
  let len := header.size + rows.words.size
  let padTotal := 136 - len % 136
  let pad : ByteArray := ⟨(if padTotal = 1 then [(0x06 : UInt8) ||| 0x80]
    else 0x06 :: (List.replicate (padTotal - 2) 0 ++ [0x80])).toArray⟩
  squeeze (absorbBytes ((len + pad.size) / 136)
    (appendByte header (appendByte rows.words fun i => pad[i]!))) 32

/-- The streamed digest is SHA3-256 of the concatenated wire bytes. -/
theorem digest_eq (g : BitsGeometry) (rows : Committed) :
    digest g rows = VCVio.Algorithms.Keccak.sha3Digest256 (le64 g.logRows.toUInt64 ++ rows.words) := by
  unfold digest
  simp only [← ByteArray.size_append]
  have happend (header table pad : ByteArray) :
      appendByte header (appendByte table fun i => pad[i]!) =
        fun i => ((header ++ table) ++ pad)[i]! := by
    funext i
    rw [show appendByte table (fun i => pad[i]!) = (fun i => (table ++ pad)[i]!) from
      funext (appendByte_eq table pad), appendByte_eq, ByteArray.append_assoc]
  rw [happend]
  rfl

/-- Decode a commitment: exactly 32 bytes, at an admitted geometry
(`read_commitment`, `crates/binary-jolt-prover/src/commitment/transparent.rs::read_commitment`). -/
def readCommitment (bytes : ByteArray) (g : BitsGeometry) : Option (Vector UInt8 32) :=
  if h : g.logRows ≤ maxLogRows ∧ bytes.size = 32 then some ⟨bytes.data, h.2⟩ else none

/-- Decode an opening: exactly `32 · 2^logRows` bytes, at an admitted geometry
(`read_rows` and `read_opening`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::read_rows`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::read_opening`). -/
def readOpening (bytes : ByteArray) (g : BitsGeometry) : Option Committed :=
  if g.logRows ≤ maxLogRows ∧ bytes.size = 32 * 2 ^ g.logRows then some ⟨bytes⟩ else none

/-- The claimed partial $b$: $v_b + c\,(v_b + v_{b+128})$ (`slice_claims`,
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`). -/
def claimedPartial (columns : Array F128) (c : F128) (b : Nat) : F128 :=
  columns[b]! + c * (columns[b]! + columns[b + 128]!)

/-- The table's partial $b$ from the column sums `S`: $(1+c)S[b] + c\,S[b+128]$. -/
def expectedPartial (S : Array F128) (c : F128) (b : Nat) : F128 :=
  (1 + c) * S[b]! + c * S[b + 128]!

/-- Visit the rows of a subcube with `n` free low bits, starting at row `j`.
The high bits contribute the weight `w`. Splitting the range uses one multiplication
and one addition, and each leaf adds its weight to at most 256 columns. The traversal
needs at most `n + 1` stack frames and one array of column sums. -/
private def sumEqRows (proof : Committed) (u : Array F128) :
    Nat → Nat → Nat → F128 → Array F128 → Array F128
  | 0, _, j, w, S => addBits (proof.row j) w 256 0 S
  | n + 1, span, j, w, S =>
    let half := span / 2
    let high := w * u[n]!
    let S := sumEqRows proof u n half j (w + high) S
    sumEqRows proof u n half (j + half) high S

/-- All 256 column sums at `u`, with the equality weights evaluated during the
row pass. For `T = 2 ^ u.size`, uses `T - 1` multiplications and at most
`256 * T + T - 1` additions, with `O(256 + log T)` auxiliary space. -/
private def openingColumnSums (proof : Committed) (u : Array F128) : Array F128 :=
  sumEqRows proof u u.size (2 ^ u.size) 0 1 (Array.replicate 256 0)

/-- The checks of `TransparentCore::verify_opening`
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`), in
Rust's order, on the retained state `st`, the request `op` and the opened table `proof`.
For `T` opened rows of 32 bytes, takes `O(256 * T)` time and `O(256 + log T)` auxiliary space. -/
def checkOpening (st : State) (op : BitsOpening) (proof : Committed) :
    Except TransparentError Unit :=
  let n := op.geometry.logRows
  if maxLogRows < n then .error (.dimension n)
  else if st.1.logRows ≠ n then .error .geometry
  else if proof.words.size ≠ 32 * 2 ^ n then .error .rowCount
  else if (digest op.geometry proof).data ≠ st.2.toArray then .error .digest
  else if ¬(1 ≤ n ∧ op.columnPoint.size = 8 ∧ op.rowPoint.size = n ∧
      op.columns.size = 256) then
    .error .openingShape
  else
    let S := openingColumnSums proof op.rowPoint
    let c := op.columnPoint[7]!
    if (List.range 128).all fun b => claimedPartial op.columns c b == expectedPartial S c b then
      .ok ()
    else .error .evaluation

/-- `verify_commit`
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_commit`): check
the geometry, absorb the digest. -/
def verifyCommit (_ : Unit) (g : BitsGeometry) (_ : TraceOpening) (commitment : Vector UInt8 32) :
    FS TransparentError State :=
  match checkRows g with
  | .error e => .fail e
  | .ok () => .absorb (.digest commitment) (.pure (g, commitment))

/-- `verify_opening`
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`):
`checkOpening`, with no transcript effect. -/
def verifyOpening (_ : Unit) (st : State) (op : BitsOpening) (proof : Committed) :
    FS TransparentError Unit :=
  match checkOpening st op proof with
  | .error e => .fail e
  | .ok () => .pure ()

/-- `TransparentBits` as a bit-table scheme. -/
def transparentBits : BitsScheme where
  Setup := Unit
  Commitment := Vector UInt8 32
  State := State
  OpeningProof := Committed
  Error := TransparentError
  verifyCommit := verifyCommit
  verifyOpening := verifyOpening

/-! ## Theorems -/

/-- The commit program on the duplex: reject an exponent above 20, otherwise absorb the 32
digest bytes and draw nothing. -/
theorem runDuplex_verifyCommit (g : BitsGeometry) (o : TraceOpening) (cm : Vector UInt8 32)
    (d : Duplex) :
    (verifyCommit () g o cm).runDuplex d =
      if g.logRows ≤ maxLogRows then .ok ((g, cm), d.absorb (Msg.digest cm).encode, #[])
      else .error (.stage (.dimension g.logRows)) := by
  unfold verifyCommit checkRows
  by_cases h : g.logRows ≤ maxLogRows
  · simp only [h, ↓reduceIte]; rfl
  · simp only [h, ↓reduceIte]; rfl

/-- The opening program on the duplex leaves the state unchanged and draws nothing. -/
theorem runDuplex_verifyOpening (st : State) (op : BitsOpening) (proof : Committed) (d : Duplex) :
    (verifyOpening () st op proof).runDuplex d =
      match checkOpening st op proof with
      | .error e => .error (.stage e)
      | .ok () => .ok ((), d, #[]) := by
  unfold verifyOpening
  cases checkOpening st op proof <;> rfl

/-- The scheme's commit field rejects an exponent above 20, otherwise absorbs the 32 digest
bytes and draws nothing. -/
theorem runDuplex_transparentBits_verifyCommit (g : BitsGeometry) (o : TraceOpening)
    (cm : Vector UInt8 32) (d : Duplex) :
    (transparentBits.verifyCommit () g o cm).runDuplex d =
      if g.logRows ≤ maxLogRows then .ok ((g, cm), d.absorb (Msg.digest cm).encode, #[])
      else .error (.stage (.dimension g.logRows)) :=
  runDuplex_verifyCommit g o cm d

/-- The scheme's opening field returns the opening check's verdict, preserving the duplex
state and drawing nothing on success. -/
theorem runDuplex_transparentBits_verifyOpening (st : State) (op : BitsOpening)
    (proof : Committed) (d : Duplex) :
    (transparentBits.verifyOpening () st op proof).runDuplex d =
      match checkOpening st op proof with
      | .error e => .error (.stage e)
      | .ok () => .ok ((), d, #[]) :=
  runDuplex_verifyOpening st op proof d

@[simp] private theorem size_sumEqRows (proof : Committed) (u : Array F128) :
    ∀ n span j w S, (sumEqRows proof u n span j w S).size = S.size
  | 0, _, _, _, _ => by simp [sumEqRows]
  | n + 1, span, j, w, S => by
    rw [sumEqRows, size_sumEqRows proof u n, size_sumEqRows proof u n]

private theorem sumEqRows_getElem (proof : Committed) (u : Array F128) :
    ∀ n j w (S : Array F128), S.size = 256 → ∀ z, z < 256 →
      (sumEqRows proof u n (2 ^ n) j w S)[z]! =
        S[z]! + ∑ k ∈ Finset.range (2 ^ n), if proof.bit (j + k) z then w * eqPrefix u n k else 0
  | 0, j, w, S, hS, z, hz => by
    rw [sumEqRows, addBits_getElem _ _ _ _ _ (by omega) z (by omega), Committed.bitOf_row _ _ _ hz]
    simp [hz, eqPrefix]
  | n + 1, j, w, S, hS, z, hz => by
    have hn : (2 ^ (n + 1) : Nat) / 2 = 2 ^ n := by rw [pow_succ]; omega
    have hs : (2 ^ (n + 1) : Nat) = 2 ^ n + 2 ^ n := by rw [pow_succ]; omega
    simp only [sumEqRows, hn]
    rw [sumEqRows_getElem proof u n _ _ _ (by simpa using hS) z hz,
      sumEqRows_getElem proof u n _ _ _ hS z hz, hs, Finset.sum_range_add]
    have hlow : (∑ k ∈ Finset.range (2 ^ n), if proof.bit (j + k) z then
          (w + w * u[n]!) * eqPrefix u n k else 0) =
        ∑ k ∈ Finset.range (2 ^ n), if proof.bit (j + k) z then w * eqPrefix u (n + 1) k else 0 := by
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [eqPrefix_low _ _ _ (Finset.mem_range.mp hk)]
      split <;> ring
    have hhigh : (∑ k ∈ Finset.range (2 ^ n), if proof.bit (j + 2 ^ n + k) z then
          w * u[n]! * eqPrefix u n k else 0) =
        ∑ k ∈ Finset.range (2 ^ n), if proof.bit (j + (2 ^ n + k)) z then
          w * eqPrefix u (n + 1) (2 ^ n + k) else 0 := by
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [add_assoc, add_comm (2 ^ n) k, eqPrefix_high _ _ _ (Finset.mem_range.mp hk)]
      rw [add_comm k (2 ^ n)]
      split <;> ring
    rw [hlow, hhigh, add_assoc]

private theorem openingColumnSums_getElem {n : Nat} (proof : Committed) (u : Fin n → F128)
    (z : Nat) (hz : z < 256) :
    (openingColumnSums proof (Array.ofFn u))[z]! =
      ∑ k : Fin (2 ^ n), eq u (bits k) * Tables.column (proof.toBits n) k z := by
  simp only [openingColumnSums, Array.size_ofFn]
  rw [sumEqRows_getElem _ _ _ _ _ _ (by simp) z hz,
    getElem!_pos _ _ (by simpa using hz), Array.getElem_replicate]
  simp only [zero_add, one_mul]
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [eqPrefix_ofFn, Committed.column_toBits]
  cases proof.bit (↑k) z <;> simp [Tables.ofBool]

/-- An accepted opening: the geometry is the retained one and at most 20, the opened table has
`2^logRows` rows and the retained digest, the request has Rust's dimensions, and every claimed
partial $b<128$ is $\sum_j\mathrm{eq}(r,j)\big((1+c)B[j,b]+c\,B[j,b+128]\big)$, with $r$ the row
point, $c$ the last column coordinate and $B$ the opened table. -/
theorem checkOpening_ok {st : State} {op : BitsOpening} {proof : Committed}
    (h : checkOpening st op proof = .ok ()) :
    st.1 = op.geometry ∧ op.geometry.logRows ≤ maxLogRows ∧ 1 ≤ op.geometry.logRows ∧
      proof.words.size = 32 * 2 ^ op.geometry.logRows ∧
      (digest op.geometry proof).data = st.2.toArray ∧
      op.columnPoint.size = 8 ∧ op.rowPoint.size = op.geometry.logRows ∧
      op.columns.size = 256 ∧
      ∀ b < 128, claimedPartial op.columns op.columnPoint[7]! b =
        ∑ j : Fin (2 ^ op.geometry.logRows),
          eq (fun i => op.rowPoint[i.val]!) (bits j) *
            (((1 : F128) + op.columnPoint[7]!) *
                Tables.column (proof.toBits op.geometry.logRows) j b +
              op.columnPoint[7]! *
                Tables.column (proof.toBits op.geometry.logRows) j (b + 128)) := by
  unfold checkOpening at h
  simp only at h
  split_ifs at h with h1 h2 h3 h4 h5 h6
  refine ⟨?_, by unfold maxLogRows at h1 ⊢; omega, ?_⟩
  · cases hst : st.1
    rw [hst] at h2
    simp only [ne_eq, Decidable.not_not] at h2
    rw [h2]
  refine ⟨h5.1, by simpa using h3, by simpa using h4, h5.2.1, h5.2.2.1, h5.2.2.2, ?_⟩
  intro b hb
  have hall := List.all_eq_true.mp h6 b (List.mem_range.mpr hb)
  rw [beq_iff_eq] at hall
  rw [hall, expectedPartial]
  set n := op.geometry.logRows
  have hr : op.rowPoint = Array.ofFn fun i : Fin n => op.rowPoint[i.val]! := by
    apply Array.ext (by simp [h5.2.2.1])
    intro k h1 h2
    simp [getElem!_pos op.rowPoint k h1]
  conv_lhs => rw [hr]
  rw [openingColumnSums_getElem _ _ b (by omega),
    openingColumnSums_getElem _ _ (b + 128) (by omega), Finset.mul_sum, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

end BinaryJoltQed.Verifier.Transparent
