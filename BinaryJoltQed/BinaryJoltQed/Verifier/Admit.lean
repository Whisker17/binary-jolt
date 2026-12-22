import BinaryJoltQed.Verifier.Memory

/-!
# Admission

The checks on the trusted program, statement and proof header for public `RV64I` programs with
one sheet, no continuation, no advice and no families. Lean's `Decode.fixtureHeader` reads through the
commitment frame before these checks. Rust verifies the fixture bytes in one pass
(`crates/binary-jolt-verifier/src/verifier/entry.rs::Encoded::run_stream`).
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::admit_request` first calls
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header`, which reads the
proof kind, prefix, frame and header fields and checks the body padding.
It then checks the pending header
(`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::NativeExecutionHeader::admit_stream`):
the statement against the RAM exponent, records and final PC
(`crates/binary-jolt-verifier/src/statement/registration/native.rs::CheckedInputs::admit_native_records`),
the public I/O packing (`pack_admitted_header`) and the byte budget. `run_stream` passes the
checked inputs to `crates/binary-jolt-verifier/src/verifier.rs::verify_stream`, which reads the
commitment and replays the stages.
`rowsEncodedCheck` decides `RowsEncoded` (`rowsEncodedCheck_iff`), and
`sourceRowsCheck` establishes `Run.SourceRows` (`sourceRowsCheck_sound`); `Verifier/SourceRows.lean`
proves that it accepts exactly the public rows that satisfy `Run.SourceRows`.
`TrustedProgram.ofRows` runs these two with the placement checks of Rust's lowering and the
checks of `describe`. `chunkCounts` and `layoutOf` are Rust's `chunk_counts` and the widths of
`Layout::new_with_configuration`. `admit : Statement → Header → Except VerifierError Admitted` is
`CheckedInputs::of_header` on this path. `Admitted` derives the public rows (`pub`), `imageRam`,
`inputRam`, $M_0$ (`initialRam_xor_inputRam`), the I/O mask and values from the checked
statement; it carries `RowsEncoded`, `PcRangeFits`, `ExponentRange`, the source rows
(`sourceRows`), the RAM window (`window`), the image region inside RAM (`imageInRam`) and the
present final row (`finalRow_isSome`); and it builds the preamble under parameter set 1.
`EvalContext.PublicAgrees` says that a context takes its public data from `Admitted`, and
`PublicAgrees.image` recovers the image table there. `Tests/Verifier/Initialized.lean` runs the
fixture family 2 gate. Paths are under `crates/binary-jolt-verifier/src/` unless they say
otherwise.

- `rowsEncodedCheck` decides `Protocol.RowsEncoded` row by row (`rowsEncodedCheck_iff`).
  `sourceRowsCheck` establishes `Run.SourceRows`, that every valid row is the row of a source
  instruction with an even offset (`sourceRowsCheck_sound`, and `sourceRowsCheck_iff` in
  `SourceRows.lean`): Rust's lowering
  (`BytecodeRow::from_source`, `crates/binary-jolt-arith/src/bytecode/row.rs::from_source`) rejects
  the rows that have no such instruction. `TrustedProgram.ofRows` builds a `TrustedProgram` with
  these two, the placement checks of lowering and the checks of `describe`
  (`crates/binary-jolt-verifier/src/program.rs::image_bounds`,
  `crates/binary-jolt-verifier/src/program.rs::describe`).
- `chunkCounts` is Rust's `chunk_counts` (`crates/binary-jolt-arith/src/layout.rs::chunk_counts`,
  `crates/binary-jolt-arith/src/layout.rs::ChunkCountCandidate`,
  `crates/binary-jolt-arith/src/layout.rs::chunk_count_candidates`), which picks the read-address
  chunk counts of an exponent pair.
- `admit` is `CheckedInputs::of_header` (`statement/registration/native.rs::of_header`, with its
  checks in `statement/registration/native.rs::admit_header`, `statement.rs::check_header_geometry`,
  `statement.rs::check_finish`) on this path, with Rust's errors in Rust's order. Its result
  `Admitted` holds the statement, the header's `final_pc`, the chunk widths and the I/O word
  indices, with proofs of the premises `EvalContext` needs and of the facts the whole-run statements
  take: the RAM window (`Admitted.window`), the present final row (`Admitted.finalRow_isSome`) and
  the source rows (`Admitted.sourceRows`). It also records that its I/O record is the one
  `PublicIo.of` builds (`Admitted.ioOf`) and that the mask ends within RAM (`Admitted.maskEnd_le`,
  Rust's `IoRangeTooLarge`). From `ioOf`, `PublicIo.of_facts` gives the layout facts behind
  `Admitted.maskStart_le_maskEnd`, `Admitted.outputWord_eq_zero` (the input
  and output segments are disjoint) and `Admitted.word_inMask` (every nonzero public word lies in
  the mask).
- `Admitted.pub` is the spec's `PublicRows` of the admitted statement: the program's rows, and
  RAM data derived from the statement. `Admitted.imageRam` and `Admitted.inputRam` are the image
  and input words, `initialRam` is their XOR ($M_0$), and `Admitted.initialRam_xor_inputRam`
  recovers the image.
- `EvalContext.PublicAgrees ctx adm` says that `ctx` takes its public data from `adm`.
- `Admitted.preamble` is the initial transcript, from the admitted values only.
-/

namespace BinaryJoltQed.Verifier

open Exec Protocol Tables Transcript Decode
open Layout (ChunkWidths balancedWidths)
open BinaryJoltQed.Bytecode (BytecodeRow Variant)
open BinaryJoltQed.Rv64i (rowOf)

/-! ## The packed-row identities, row by row -/

section Rows

variable {a b : Nat} (la : BitVec 64) (pub : PublicRows a b) (k : Fin (2 ^ b))

/-- The `kinds` clause of `RowsEncoded` at row `k` for selector index `q`: `q` names a variant
`v`, the variant selector is the indicator of `q`, and the kind fields, flags and immediate
agree with `v`. -/
def KindsAt (q : Fin (2 ^ 6)) : Prop :=
  match variantAt q.val with
  | none => False
  | some v =>
    (∀ q', pub.variant k q' = decide (q' = q)) ∧
    (∀ s, pub.shiftKind k s = decide (shiftDigit v = some s.val)) ∧
    (∀ s, pub.accessKind k s = decide (accessDigit v = some s.val)) ∧
    (∀ s, pub.keyKind k s = decide (keyDigit v = some s.val)) ∧
    pub.branch k = isBranch v ∧ pub.store k = isStore v ∧
    (hasAccess v = true → (pub.imm k + la + 2048#64).toNat < 4096 ∧
      (highWord (pub.imm k) = upperWord la ∨ highWord (pub.imm k) = upperWord la + 1#32)) ∧
    (hasAccess v = false → pub.imm k = ((pub.imm k).setWidth 32).signExtend 64)

instance (q : Fin (2 ^ 6)) : Decidable (KindsAt la pub k q) := by
  unfold KindsAt; split <;> infer_instance

/-- A register selector is the indicator of one register. The witness bit comes first so that
deciding the existential tests the full indicator only at a set bit. -/
def OneHot (f : Fin (2 ^ 5) → Bool) : Prop := ∃ r, f r = true ∧ ∀ u, f u = decide (u = r)

instance (f : Fin (2 ^ 5) → Bool) : Decidable (OneHot f) := by unfold OneHot; infer_instance

/-- The clauses of `RowsEncoded` at row `k`, with each existential led by a cheap test. -/
def RowEncoded : Prop :=
  (pub.valid k = false →
    (∀ q, pub.variant k q = false) ∧ (∀ s, pub.shiftKind k s = false) ∧
    (∀ s, pub.accessKind k s = false) ∧ (∀ s, pub.keyKind k s = false) ∧
    pub.branch k = false ∧ pub.store k = false ∧ (∀ u, pub.rs1Ra k u = false) ∧
    (∀ u, pub.rs2Ra k u = false) ∧ (∀ u, pub.rdWa k u = false) ∧ pub.imm k = 0 ∧
    pub.pcImm k = 0) ∧
  (pub.valid k = true →
    (∃ q, pub.variant k q = true ∧ KindsAt la pub k q) ∧
    OneHot (pub.rs1Ra k) ∧ OneHot (pub.rs2Ra k) ∧ OneHot (pub.rdWa k) ∧
    (∀ q, pub.variant k q = true →
      pub.pcImm k = if (variantAt q.val).any readsTarget then pub.pc k + pub.imm k else pub.pc k) ∧
    ∃ d : Fin 4, highWord (pub.pcImm k) = pcWindow pub.pcBase d.val)

instance : Decidable (RowEncoded la pub k) := by unfold RowEncoded; infer_instance

/-- `RowsEncoded` holds exactly when every row is encoded (`RowEncoded`). -/
theorem rowsEncoded_iff : RowsEncoded la pub ↔ ∀ k, RowEncoded la pub k := by
  constructor
  · intro h k
    refine ⟨h.invalid k, fun hv => ?_⟩
    obtain ⟨q, v, hqv, hvar, hrest⟩ := h.kinds k hv
    obtain ⟨r₁, r₂, rd, h₁, h₂, h₃⟩ := h.registers k hv
    refine ⟨⟨q, by simp [hvar], ?_⟩, ⟨r₁, by simp [h₁], h₁⟩, ⟨r₂, by simp [h₂], h₂⟩,
      ⟨rd, by simp [h₃], h₃⟩, fun q hq => h.target k q hv hq, h.window k hv⟩
    unfold KindsAt
    rw [hqv]
    exact ⟨hvar, hrest⟩
  · intro h
    refine ⟨fun k hv => (h k).1 hv, fun k hv => ?_, fun k hv => ?_, fun k q hv hq => ?_,
      fun k hv => ?_⟩
    · obtain ⟨⟨q, -, hq⟩, -⟩ := (h k).2 hv
      unfold KindsAt at hq
      split at hq
      · exact hq.elim
      · rename_i v hqv
        exact ⟨q, v, hqv, hq⟩
    · obtain ⟨-, ⟨r₁, -, h₁⟩, ⟨r₂, -, h₂⟩, ⟨rd, -, h₃⟩, -⟩ := (h k).2 hv
      exact ⟨r₁, r₂, rd, h₁, h₂, h₃⟩
    · exact ((h k).2 hv).2.2.2.2.1 q hq
    · exact ((h k).2 hv).2.2.2.2.2

/-- The Boolean checker of `RowsEncoded`: one pass over the $2^b$ rows. -/
def rowsEncodedCheck : Bool := Nat.all (2 ^ b) fun i h => decide (RowEncoded la pub ⟨i, h⟩)

/-- The Boolean check `rowsEncodedCheck` accepts exactly when `RowsEncoded` holds. -/
theorem rowsEncodedCheck_iff : rowsEncodedCheck la pub = true ↔ RowsEncoded la pub := by
  rw [rowsEncoded_iff, rowsEncodedCheck, Nat.all_eq_finRange_all, List.all_eq_true]
  simp only [List.mem_finRange, decide_eq_true_eq, true_implies, Fin.eta]

/-- An accepting `rowsEncodedCheck` gives `RowsEncoded`. -/
theorem rowsEncodedCheck_sound (h : rowsEncodedCheck la pub = true) : RowsEncoded la pub :=
  (rowsEncodedCheck_iff la pub).1 h

/-- `StoresRow` with the variant read off the row, a form whose existential is over the 64
selector positions only. -/
def StoresRowAt (row : BytecodeRow) : Prop :=
  pub.valid k = true ∧
    (match row.variant with
      | some v => ∃ q : Fin (2 ^ 6), pub.variant k q = true ∧ variantAt q.val = some v ∧
          ∀ q', pub.variant k q' = decide (q' = q)
      | none => False) ∧
    (∀ s : Fin (2 ^ 3), pub.shiftKind k s = decide (row.variant.bind shiftDigit = some s.val)) ∧
    (∀ s : Fin (2 ^ 4), pub.accessKind k s = decide (row.variant.bind accessDigit = some s.val)) ∧
    (∀ s : Fin (2 ^ 3), pub.keyKind k s = decide (row.variant.bind keyDigit = some s.val)) ∧
    pub.branch k = row.variant.any isBranch ∧ pub.store k = row.variant.any isStore ∧
    row.rs1.toNat < 32 ∧ row.rs2.toNat < 32 ∧ row.rd.toNat < 32 ∧
    (∀ u : Fin (2 ^ 5), pub.rs1Ra k u = decide (u.val = row.rs1.toNat)) ∧
    (∀ u : Fin (2 ^ 5), pub.rs2Ra k u = decide (u.val = row.rs2.toNat)) ∧
    (∀ u : Fin (2 ^ 5), pub.rdWa k u = decide (u.val = row.rd.toNat)) ∧
    pub.imm k = row.imm ∧ pub.pcImm k = row.pcPlusImm

instance (row : BytecodeRow) : Decidable (StoresRowAt pub k row) := by
  unfold StoresRowAt; split <;> infer_instance

/-- `StoresRowAt`, with the variant read off the row, is equivalent to `StoresRow`. -/
theorem storesRowAt_iff (row : BytecodeRow) : StoresRowAt pub k row ↔ StoresRow pub k row := by
  constructor
  · rintro ⟨hv, hq, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩
    refine ⟨hv, ?_, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩
    split at hq
    · rename_i v hrv
      obtain ⟨q, -, hqv, hall⟩ := hq
      exact ⟨q, v, hqv, hrv, hall⟩
    · exact hq.elim
  · intro h
    refine ⟨h.valid, ?_, h.shiftKind, h.accessKind, h.keyKind, h.branch, h.store, h.rs1_lt,
      h.rs2_lt, h.rd_lt, h.rs1, h.rs2, h.rd, h.imm, h.pcImm⟩
    obtain ⟨q, v, hqv, hrv, hall⟩ := h.variant
    rw [hrv]
    exact ⟨q, by simp [hall], hqv, hall⟩

/-- Row `k` is invalid, or it is the row of the instruction that `Run.decodeRow` reads from it,
which has an even offset. -/
def sourceRowAt : Bool :=
  !pub.valid k ||
    match Run.decodeRow la (pub.pc k) (Run.storedRow pub k) with
    | some i => Run.evenOffset i && decide (StoresRowAt pub k (rowOf la (pub.pc k) i))
    | none => false

/-- The source-row checker: one pass over the $2^b$ rows. It is sound for `Run.SourceRows`
(`sourceRowsCheck_sound`) and complete (`sourceRowsCheck_iff` in `Verifier/SourceRows.lean`);
the fixture family 2 programs pass it (`Tests/Verifier/Initialized.lean`). -/
def sourceRowsCheck : Bool := Nat.all (2 ^ b) fun i h => sourceRowAt la pub ⟨i, h⟩

/-- An accepting `sourceRowsCheck` gives `Run.SourceRows`. -/
theorem sourceRowsCheck_sound (h : sourceRowsCheck la pub = true) : Run.SourceRows la pub := by
  intro k hv
  rw [sourceRowsCheck, Nat.all_eq_finRange_all, List.all_eq_true] at h
  have hk := h k (List.mem_finRange k)
  simp only [Fin.eta, sourceRowAt, hv, Bool.not_true, Bool.false_or] at hk
  split at hk
  · rename_i i hd
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hk
    exact ⟨i, Run.decodeRow_inM hd, hk.1, (storesRowAt_iff pub k _).1 hk.2⟩
  · exact absurd hk Bool.false_ne_true

end Rows

/-! ## The trusted program -/

/-- The image loop of `image_bounds!` (`crates/binary-jolt-verifier/src/program.rs::image_bounds`),
for its error: per word, the index order, then a zero word, then the byte address; then an empty
image above the RAM start. -/
def imageCheck (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) :
    Except ProgramError Unit := do
  let mut previous : Option UInt64 := none
  for (index, value) in image do
    if previous.any (index ≤ ·) then throw .imageOrder
    if value = 0 then throw .imageZero
    if 2 ^ 64 ≤ lowestAddress.toNat + 8 * index.toNat then throw .imageAddressOverflow
    previous := some index
  if image.size = 0 ∧ ramStart < lowestAddress.toNat then throw .imageStart

/-- The first valid row that `sourceRowAt` rejects, for the error of `TrustedProgram.ofRows`. -/
def firstSourceError {a b : Nat} (la : BitVec 64) (pub : PublicRows a b) : Nat :=
  ((List.finRange (2 ^ b)).find? fun k => !sourceRowAt la pub k).elim 0 (·.val)

/-- `StaticGeometry::MAX_SCHEDULED_LOG_ROWS`
(`crates/binary-jolt-verifier/src/commitment.rs::MAX_SCHEDULED_LOG_ROWS`): the static table has at
most $2^{29}$ scheduled rows. -/
def maxScheduledLogRows : Nat := 29

/-- The bytecode exponent check of `StaticGeometry::configured`
(`crates/binary-jolt-verifier/src/commitment.rs::configured`): the exponent is at least 1 and
$b+1\le29$. The static table's row exponent is $1+\max(b, m-2)$ for the image exponent $m$
(`commitment.rs::log_rows`), so $b+1$ is a lower bound on it. -/
def bytecodeGeometryOk (b : Nat) : Bool := 1 ≤ b && b + 1 ≤ maxScheduledLogRows

/-- The error of rows whose PC base is not 4-aligned, as lowering reports it
(`Bytecode::lower`, `crates/binary-jolt-arith/src/bytecode/lower.rs::lower`). Lowering lowers
each instruction's row, skips a row without a variant, and then checks its PC. Every valid row's
PC is the PC base plus a multiple of 4, so the first valid row decides: its source-row error if
it has one, else the alignment error. With no valid row `place` finds no first PC and returns
`EmptyProgram` (`lower.rs::place`). Lean visits the rows in order of row index. -/
def misalignedError {a b : Nat} (la : BitVec 64) (pub : PublicRows a b) : ProgramError :=
  match (List.finRange (2 ^ b)).find? fun k => pub.valid k with
  | none => .emptyProgram
  | some k => if sourceRowAt la pub k then .pcAlignment else .sourceRow k.val

-- CHECK: crates/binary-jolt-verifier/src/program.rs::PublicProgram::new hashes the
-- validated metadata, including the entry PC, together with the program digest.
/-- Builds the trusted program from its rows, image and entry PC in Rust's order. First the bytecode
exponent, which Rust checks when it builds the `Layout`, and the row count (Lean only). Then
lowering (`PublicProgram::lower`, `crates/binary-jolt-verifier/src/program.rs::lower`, through
`Bytecode::lower`, `crates/binary-jolt-arith/src/bytecode/lower.rs::lower`, and `place`,
`lower.rs::place`): the rows of source instructions (`sourceRowsCheck`, `BytecodeRow::from_source`)
and the PC alignment, in the order of `misalignedError`; at least one valid row (`EmptyProgram`);
row 0 valid, since Rust places the row of the lowest valid PC there (Lean only); and the PC range of
`Bytecode::check_aperture` (`crates/binary-jolt-arith/src/bytecode/table.rs::check_aperture`, at
`lower.rs::place`). Then `describe` (`crates/binary-jolt-verifier/src/program.rs::describe`): the
image loop (`imageCheck`), the bytecode exponent and the image region exponent
(`StaticGeometry::for_image_words`, `crates/binary-jolt-verifier/src/commitment.rs::configured`,
`crates/binary-jolt-verifier/src/commitment.rs::check_image_words`,
`crates/binary-jolt-verifier/src/commitment.rs::for_image_words`), then the entry alignment.
Lean then runs `rowsEncodedCheck`. The linear-time `ImageScan` checks `ImageOk`, which restates
the image loop and the image region bound. Once `imageCheck` passes, only the region bound
can fail. Preprocessing stores the extent and computes the digest once from the valid rows,
the image and the eight metadata words.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def TrustedProgram.ofRows (logKBytecode : Nat) (pcBase entryPc lowestAddress : UInt64)
    (rows : BytecodeRows) (image : Array (UInt64 × UInt64)) :
    Except ProgramError TrustedProgram :=
  let pub := rows.toRows pcBase logKBytecode
  let la := lowestAddress.toBitVec
  if 1 ≤ logKBytecode ∧ logKBytecode ≤ 28 then
    if hs : rows.Sized logKBytecode then
      if ha : pcBase.toNat % 4 = 0 then
        if hsrc : sourceRowsCheck la pub = true then
          if h0 : pub.valid ⟨0, Nat.two_pow_pos _⟩ = true then
            if hf : pcBase.toNat + 4 * 2 ^ logKBytecode ≤ 2 ^ 64 then
              match imageCheck lowestAddress image with
              | .error e => .error e
              | .ok () =>
                if hd : bytecodeGeometryOk logKBytecode = true then
                  if hi : ImageOk lowestAddress image then
                    if aligned : entryPc.toNat % 4 = 0 then
                      if he : rowsEncodedCheck la pub = true then
                        .ok ⟨logKBytecode, pcBase, entryPc, lowestAddress, rows, image,
                          rows.publicDigest logKBytecode pcBase entryPc lowestAddress image, rfl,
                          by simp [bytecodeGeometryOk, maxScheduledLogRows] at hd; omega, hs, hi,
                          ⟨ha, hf⟩, aligned, rowsEncodedCheck_sound _ _ he,
                          sourceRowsCheck_sound _ _ hsrc, h0, rows.extent, rfl⟩
                      else .error .encoding
                    else .error .pcAlignment
                  else .error .imageDimension
                else .error .bytecodeDimension
            else .error .baseOverflow
          else if Nat.any (2 ^ logKBytecode) fun i h => pub.valid ⟨i, h⟩ then
            .error .firstRowInvalid
          else .error .emptyProgram
        else .error (.sourceRow (firstSourceError la pub))
      else .error (misalignedError la pub)
    else .error .rowCount
  else .error .bytecodeExponent

/-! ## Chunk counts -/

/-- `ceil(bits / count) ≤ MAX_CHUNK_BITS = 5`
(`crates/binary-jolt-arith/src/layout.rs::MAX_CHUNK_BITS`,
`crates/binary-jolt-arith/src/layout.rs::chunk_count_candidates`). -/
def chunksFit (bits count : Nat) : Bool := (bits + count - 1) / count ≤ 5

/-- `width_columns`: the stored indicator columns of a chunk list. -/
def widthColumns (widths : List Nat) : Nat := (widths.map Layout.indicators).sum

/-- The lexicographic order of the candidate keys. -/
def keyLt : Nat × Nat × Nat × Nat → Nat × Nat × Nat × Nat → Bool
  | (x₁, x₂, x₃, x₄), (y₁, y₂, y₃, y₄) =>
    x₁ < y₁ || (x₁ == y₁ && (x₂ < y₂ || (x₂ == y₂ && (x₃ < y₃ || (x₃ == y₃ && x₄ < y₄)))))

/-- `chunk_count_candidates` (`crates/binary-jolt-arith/src/layout.rs::chunk_count_candidates`): the
pairs `(d_b, d_r)` of at most 12 chunks of at most 5 bits whose indicators fit one sheet after the
fixed columns, each with its key `(d_b + d_r, max d_b d_r, columns, d_r)`. -/
def chunkCandidates (logKBytecode logKRam : Nat) :
    List ((Nat × Nat × Nat × Nat) × Nat × Nat) :=
  ((List.range' 1 (min 12 logKBytecode)).filter (chunksFit logKBytecode)).flatMap fun dB =>
    ((List.range' 1 (min 12 logKRam)).filter (chunksFit logKRam)).filterMap fun dR =>
      let used := widthColumns (balancedWidths logKBytecode dB) +
        widthColumns (balancedWidths logKRam dR)
      if Layout.width < Layout.fixedColumns + used then none
      else some ((dB + dR, max dB dR, used, dR), dB, dR)

/-- `chunk_counts` (`crates/binary-jolt-arith/src/layout.rs::chunk_counts`): the candidate of least
key, as `(d_b, d_r)`. -/
def chunkCounts (logKBytecode logKRam : Nat) : Option (Nat × Nat) :=
  ((chunkCandidates logKBytecode logKRam).foldl
    (fun best c => match best with
      | none => some c
      | some x => if keyLt c.1 x.1 then some c else best) none).map (·.2)

/-- The chunk widths of `Layout::new_with_configuration`
(`crates/binary-jolt-arith/src/layout.rs::new_with_configuration`): balanced widths of the chosen
counts, RAM first. -/
def layoutOf (logKBytecode logKRam : Nat) : Option ChunkWidths :=
  (chunkCounts logKBytecode logKRam).map fun (dB, dR) =>
    ⟨balancedWidths logKRam dR, balancedWidths logKBytecode dB⟩

/-- The facts about the chunk widths that `EvalContext` and `Exec.Inputs.Represents` take as
premises and Rust does not check after `chunk_counts`: Rust's per-width checks, one sheet, and
the widths sum to the exponents. -/
def LayoutFacts (logKBytecode logKRam : Nat) (w : ChunkWidths) : Prop :=
  WidthsChecked w ∧ Layout.Admissible w ∧ Tables.logKRam w = logKRam ∧
    Tables.logKBytecode w = logKBytecode

instance (logKBytecode logKRam : Nat) (w : ChunkWidths) :
    Decidable (LayoutFacts logKBytecode logKRam w) := by
  unfold LayoutFacts; infer_instance

/-! ## The admitted context -/

/-- The final PC passes `check_final_pc`
(`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`) for `RV64I`: it is 4-aligned, at or
above `pcBase`, and its row lies below $2^b$. -/
def FinalPcChecked (pcBase : UInt64) (logKBytecode : Nat) (finalPc : UInt64) : Prop :=
  finalPc.toNat % 4 = 0 ∧ pcBase.toNat ≤ finalPc.toNat ∧
    (finalPc.toNat - pcBase.toNat) / 4 < 2 ^ logKBytecode

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::log_T reads
-- the trace exponent checked for this proof.
/-- The result of admission: the statement, the header, the chunk widths and the I/O word
indices, with the premises `EvalContext` takes about them. -/
structure Admitted where
  /-- The admitted statement. -/
  statement : Statement
  /-- The admitted header. -/
  header : Header
  /-- The chunk widths of `Layout::new_with_configuration`. -/
  widths : ChunkWidths
  /-- The RAM widths give the header's `log_K_ram`. -/
  ram : Tables.logKRam widths = header.logKRam.toNat
  /-- The I/O mask and segment word indices. -/
  io : PublicIo
  /-- `io` is the record `PublicIoMemory::new` builds from the statement (`PublicIo.of`). -/
  ioOf : PublicIo.of statement.memoryLayout statement.inputs statement.outputs = .ok io
  /-- `IoRangeTooLarge` passed: the mask ends by $2^{\mathrm{log\_K\_ram}}$ words. -/
  maskEnd_le : io.maskEnd ≤ 2 ^ Tables.logKRam widths
  /-- `log_T`, `log_K_ram` and `log_K_bytecode` lie in Rust's ranges. -/
  dims : ExponentRange header.logT.toNat widths
  /-- Rust's per-width checks hold. -/
  widthsChecked : WidthsChecked widths
  /-- The layout has one sheet. -/
  admissible : Layout.Admissible widths
  /-- The widths give the program's bytecode exponent. -/
  bytecode : Tables.logKBytecode widths = statement.program.logKBytecode
  /-- `LowestAddressNotAligned` passed: the lowest address is a multiple of 8. -/
  ramAligned : statement.program.lowestAddress.toNat % 8 = 0
  /-- `RamRangeOverflow` passed: the $2^{\mathrm{log\_K\_ram}}$ words end by $2^{64}$. -/
  ramFits : statement.program.lowestAddress.toNat + 8 * 2 ^ Tables.logKRam widths ≤ 2 ^ 64
  /-- `ImageOutsideRam` passed: the image region ends by $2^{\mathrm{log\_K\_ram}}$ words. -/
  imageInRam : statement.program.imageStart + 2 ^ statement.program.logImageWords ≤
    2 ^ Tables.logKRam widths
  /-- `check_final_pc` passed. -/
  finalChecked : FinalPcChecked statement.program.pcBase statement.program.logKBytecode
    header.finalPc
  /-- The protected RAM word intervals $[s,e)$ that `memory.read` weights
  (`common/src/protected_words.rs::ProtectedWords::ranges`). -/
  protectedWords : List (Nat × Nat)
  /-- `protectedWords` is the result of `ProtectedWords::new` on the statement's layout, the
  program's PC base and extent and the $2^{\mathrm{log\_K\_ram}}$ words. -/
  protectedOf : protectedWordsOf statement.memoryLayout statement.program.pcBase.toNat
    statement.program.rows.extent (2 ^ Tables.logKRam widths) = .ok protectedWords

namespace Admitted

variable (adm : Admitted)

/-- The trusted program. -/
abbrev program : TrustedProgram := adm.statement.program

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::log_T supplies `log_T`.
/-- The proof's trace exponent, checked before constructing the layout.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::log_T` -/
abbrev logT : Nat := adm.header.logT.toNat

/-- `log_K_ram`, the sum of the RAM widths, which is the header's value (`Admitted.ram`). -/
abbrev logKRam : Nat := Tables.logKRam adm.widths

/-- The header's `final_pc`, checked by `check_final_pc`. -/
abbrev finalPc : UInt64 := adm.header.finalPc

/-- `log_K_bytecode`, the sum of the bytecode widths. -/
abbrev logKBytecode : Nat := Tables.logKBytecode adm.widths

/-- The lowest RAM byte address. -/
abbrev lowestAddress : UInt64 := adm.program.lowestAddress

/-- The image word at RAM word `k`, zero off the image. -/
def imageWord (k : Nat) : UInt64 :=
  match adm.program.image.find? (·.1.toNat = k) with
  | some (_, v) => v
  | none => 0

/-- The input word at RAM word `k`, zero outside the input segment: Rust's `input_words`
(`crates/binary-jolt-verifier/src/statement.rs::input_words`) with its zero words. -/
def inputWord (k : Nat) : UInt64 :=
  if adm.io.inputIndex ≤ k ∧ k < adm.io.inputIndex + wordCount adm.statement.inputs then
    wordLE adm.statement.inputs (k - adm.io.inputIndex)
  else 0

/-- The output word at RAM word `k`, zero outside the output segment. -/
def outputWord (k : Nat) : UInt64 :=
  if adm.io.outputIndex ≤ k ∧ k < adm.io.outputIndex + wordCount adm.statement.outputs then
    wordLE adm.statement.outputs (k - adm.io.outputIndex)
  else 0

/-- `imageRam`: the program's image words at their RAM word indices. -/
def imageRam (k : Fin (2 ^ adm.logKRam)) : BitVec 64 := (adm.imageWord k.val).toBitVec

/-- `inputRam`: the admitted input words at their RAM word indices. -/
def inputRam (k : Fin (2 ^ adm.logKRam)) : BitVec 64 := (adm.inputWord k.val).toBitVec

/-- $M_0 = \mathrm{imageRam} \oplus \mathrm{inputRam}$. Admission keeps the image at or above
the RAM start's word and the inputs below it (`ImageInsideIo`), so the supports are disjoint
and the XOR is the sum of the input and image evaluations in Rust's RAM genesis term
(`RamValEvaluationSymbolic::input_expression`,
`claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression`). -/
def initialRam (k : Fin (2 ^ adm.logKRam)) : BitVec 64 := adm.imageRam k ^^^ adm.inputRam k

/-- $\mathrm{IoMask}[k] = [\mathrm{maskStart} \le k < \mathrm{maskEnd}]$
(`io_mask`, `public/io.rs::io_mask`). -/
def ioMask (k : Fin (2 ^ adm.logKRam)) : Bool :=
  decide (adm.io.maskStart ≤ k.val ∧ k.val < adm.io.maskEnd)

/-- $\mathrm{ValIo}[k]$: the input and output words of the statement at their indices, zero
elsewhere (`PublicIoMemory::segments`). -/
def valIo (k : Fin (2 ^ adm.logKRam)) : BitVec 64 :=
  (if adm.io.inputIndex ≤ k.val ∧ k.val < adm.io.inputIndex + wordCount adm.statement.inputs then
    adm.inputWord k.val else adm.outputWord k.val).toBitVec

/-- The admitted mask start is at most its end, the premise of `Exec.ioMaskEval_eq`. -/
theorem maskStart_le_maskEnd : adm.io.maskStart ≤ adm.io.maskEnd := (PublicIo.of_facts adm.ioOf).1

/-- **The I/O segments are disjoint.** Every output word inside the input segment is zero, so
each index of `valIo` holds one segment's word: the premise of `valIoEval_eq`. -/
theorem outputWord_eq_zero {k : Nat}
    (hk : adm.io.inputIndex ≤ k ∧ k < adm.io.inputIndex + wordCount adm.statement.inputs) :
    adm.outputWord k = 0 := by
  obtain ⟨-, hin, hout, -, -⟩ := PublicIo.of_facts adm.ioOf
  unfold outputWord
  by_cases hi : adm.statement.inputs.size = 0
  · simp only [wordCount, hi] at hk
    omega
  by_cases ho : adm.statement.outputs.size = 0
  · simp only [wordCount, ho]
    split_ifs <;> first | rfl | omega
  have := (hin hi).2
  have := (hout ho).1
  split_ifs <;> first | rfl | omega

/-- **The public words lie inside the mask.** A nonzero input or output word is at an index of
$[\mathrm{maskStart}, \mathrm{maskEnd})$, so Rust's `PublicWordOutsideMask`
(`public/io.rs::validate_output_io`) does not fire on an admitted statement. -/
theorem word_inMask {k : Nat} (hk : adm.inputWord k ≠ 0 ∨ adm.outputWord k ≠ 0) :
    adm.io.maskStart ≤ k ∧ k < adm.io.maskEnd := by
  obtain ⟨-, hin, hout, hlo, hmid⟩ := PublicIo.of_facts adm.ioOf
  unfold inputWord outputWord at hk
  rcases hk with hk | hk <;> split_ifs at hk with hs
  · by_cases hi : adm.statement.inputs.size = 0
    · simp only [wordCount, hi] at hs
      omega
    have := hin hi
    omega
  · exact absurd rfl hk
  · by_cases ho : adm.statement.outputs.size = 0
    · simp only [wordCount, ho] at hs
      omega
    have := hout ho
    omega
  · exact absurd rfl hk

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc takes
-- the initial PC of a single execution from the program metadata.
/-- The public rows at bytecode exponent `b'`; `Admitted.pub` takes `b' = logKBytecode`. Cost:
building the record is $O(1)$. A bytecode field read is one array read; `initialRam k` searches
the program image, $O(|\mathrm{image}|)$; `ioMask k` is two comparisons and `valIo k` one
eight-byte read. -/
def pubAt (b' : Nat) : PublicRows adm.logKRam b' :=
  { (adm.program.rows.withRam adm.program.pcBase #[] default adm.program.entryPc
      adm.finalPc).toRows adm.logKRam b' with
    initialRam := adm.initialRam, ioMask := adm.ioMask, valIo := adm.valIo }

/-- The admitted public rows: the program's rows and the RAM data derived from the statement.
-/
def pub : PublicRows adm.logKRam adm.logKBytecode := adm.pubAt adm.logKBytecode

/-- The initial RAM XOR the input RAM is the image RAM at every word. -/
theorem initialRam_xor_inputRam (k : Fin (2 ^ adm.logKRam)) :
    adm.pub.initialRam k ^^^ adm.inputRam k = adm.imageRam k := by
  simp only [pub, pubAt, initialRam, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- The admitted rows satisfy the packed-row identities. -/
theorem encoded : RowsEncoded adm.lowestAddress.toBitVec adm.pub := by
  have key : ∀ b', b' = adm.program.logKBytecode → RowsEncoded adm.lowestAddress.toBitVec
      (adm.pubAt b') := by
    rintro _ rfl
    have h := adm.program.encoded
    exact ⟨h.invalid, h.kinds, h.registers, h.target, h.window⟩
  exact key _ adm.bytecode

/-- The admitted rows pass the PC range check. -/
theorem pcRange : adm.pub.PcRangeFits := by
  have key : ∀ b', b' = adm.program.logKBytecode → (adm.pubAt b').PcRangeFits := by
    rintro _ rfl
    exact ⟨adm.program.pcRange.aligned, adm.program.pcRange.fits⟩
  exact key _ adm.bytecode

/-- Every valid admitted row is the row of a source instruction with an even offset: the premise
`Run.SourceRows` of `Run.ProgramOfEncodes`. -/
theorem sourceRows : Run.SourceRows adm.lowestAddress.toBitVec adm.pub := by
  have key : ∀ b', b' = adm.program.logKBytecode →
      Run.SourceRows adm.lowestAddress.toBitVec (adm.pubAt b') := by
    rintro _ rfl k hv
    obtain ⟨i, hm, he, hs⟩ := adm.program.source k hv
    exact ⟨i, hm, he, ⟨hs.valid, hs.variant, hs.shiftKind, hs.accessKind, hs.keyKind, hs.branch,
      hs.store, hs.rs1_lt, hs.rs2_lt, hs.rd_lt, hs.rs1, hs.rs2, hs.rd, hs.imm, hs.pcImm⟩⟩
  exact key _ adm.bytecode

/-- The admitted RAM window, at the lowest address: the window of `Run.ExtractSound`, whose
alignment and no-wrap hypotheses admission checked (`Layout::check_domain`). -/
def window : Rv64i.Window (2 ^ adm.logKRam) :=
  Run.windowOf _ adm.lowestAddress.toBitVec adm.ramAligned adm.ramFits

/-- The checked final row of the admitted rows is present, so `eqFinal` reads a row rather than
the zero of an absent index (`BytecodeAddressDerived.value`). -/
theorem finalRow_isSome : adm.pub.finalRow.isSome = true := by
  have key : ∀ b', b' = adm.program.logKBytecode → (adm.pubAt b').finalRow.isSome = true := by
    rintro _ rfl
    obtain ⟨h₁, h₂, h₃⟩ := adm.finalChecked
    unfold PublicRows.finalRow
    split
    · rfl
    · rename_i hn
      exact absurd ⟨h₁, h₂, h₃⟩ hn
  exact key _ adm.bytecode

/-- The session identity of a public `RV64I` proof with `TransparentBits`, parameter set 1. -/
def identity : Identity := ⟨rv64iProfileWord, .public, 1⟩

-- CHECK: crates/binary-jolt-verifier/src/transcript.rs::statement_instance absorbs
-- the checked trace exponent first and the program's entry PC after the lowest address.
/-- The public instance of a single execution. Admission checks the trace and RAM
exponents and the final PC. Trusted preprocessing supplies the entry PC and digest.
`crates/binary-jolt-verifier/src/transcript.rs::statement_instance` -/
def «instance» : PublicInstance where
  logT := adm.logT.toUInt64
  logKBytecode := adm.logKBytecode.toUInt64
  logKRam := adm.logKRam.toUInt64
  lowestAddress := adm.lowestAddress
  entryPc := adm.program.entryPc
  memoryLayout := adm.statement.memoryLayout
  inputs := adm.statement.inputs
  outputs := adm.statement.outputs
  panic := adm.statement.panic
  programDigest := adm.program.digest
  finalPc := adm.finalPc
  registrationDigest := some transparentRegistration
  records := []

/-- The initial transcript of the proof. -/
def preamble : Except VerifierError Duplex :=
  (Transcript.preamble identity adm.instance).mapError .payload

end Admitted

/-! ## Admission -/

/-- The checks of `check_layout` (`crates/binary-jolt-verifier/src/statement.rs::check_layout`) and
`Layout::check_domain` (`crates/binary-jolt-arith/src/layout.rs::check_domain`), then the widths of
`layoutOf`, which must satisfy `LayoutFacts` and the exponent range. `check_domain` also rejects
`log_K_ram = 0`, which the `min_log_ram` check before it already excludes. -/
def admitLayout (logT logKBytecode logKRam lowestAddress : Nat) :
    Except AdmissionError
      {w : ChunkWidths // ExponentRange logT w ∧ LayoutFacts logKBytecode logKRam w ∧
        lowestAddress % 8 = 0 ∧ lowestAddress + 8 * 2 ^ logKRam ≤ 2 ^ 64} := do
  if logKRam < 5 then throw .ramExponentTooSmall
  if logKBytecode = 0 ∨ 28 < logKBytecode then throw (.layout .logSizeOutOfRange)
  if 32 < logKRam then throw (.layout .ramExponentTooLarge)
  if ha : lowestAddress % 8 ≠ 0 then throw (.layout .lowestAddressNotAligned)
  else if hf : 2 ^ 64 < lowestAddress + 8 * 2 ^ logKRam then throw .ramRangeOverflow
  else
    let some w := layoutOf logKBytecode logKRam | throw (.layout .noChunkLayout)
    if h : ExponentRange logT w ∧ LayoutFacts logKBytecode logKRam w then
      pure ⟨w, h.1, h.2, Decidable.of_not_not ha, Nat.le_of_not_lt hf⟩
    else throw .layoutFacts

/-- `check_public_memory_bounds`
(`crates/binary-jolt-verifier/src/statement.rs::check_public_memory_bounds`) without advice. -/
def checkMemoryBounds (s : Statement) (logKRam : Nat) : Except AdmissionError Unit := do
  let m := s.memoryLayout
  let canonical ← m.canonical.mapError .memoryLayout
  -- `words` lists all 18 fields, so this is Rust's `canonical != *m`.
  if canonical.words ≠ m.words then throw .nonCanonicalMemoryLayout
  if s.program.lowestAddress.toNat ≠ m.lowestAddress then throw .lowestAddressMismatch
  let maxRamK ← m.maxRamK.mapError .ramBound
  if Nat.log2 maxRamK < logKRam then throw .ramTooLarge
  if m.maxInputSize.toNat < s.inputs.size then throw .inputsTooLong
  if m.maxOutputSize.toNat < s.outputs.size then throw .outputsTooLong

/-- `check_final_pc` (`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`) for `RV64I`,
where the extent check does not apply. -/
def checkFinalPc (pcBase : UInt64) (logKBytecode : Nat) (finalPc : UInt64) :
    Except AdmissionError (PLift (FinalPcChecked pcBase logKBytecode finalPc)) :=
  if h₁ : finalPc.toNat % 4 ≠ 0 then .error .finalPcMisaligned
  else if h₂ : finalPc.toNat < pcBase.toNat then .error .finalPcBelowBase
  else if h₃ : 2 ^ logKBytecode ≤ (finalPc.toNat - pcBase.toNat) / 4 then .error .finalPcPastRange
  else .ok ⟨Decidable.of_not_not h₁, Nat.le_of_not_lt h₂, Nat.lt_of_not_le h₃⟩

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent and
-- crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent bound the
-- proof's trace exponent before any trace-dependent layout check.
/-- `CheckedInputs::of_header` (`statement/registration/native.rs::of_header`, with its checks in
`crates/binary-jolt-verifier/src/statement.rs::check_header_geometry`,
`crates/binary-jolt-verifier/src/statement.rs::check_finish`) on the admitted path: the trace
exponent, the layout, the memory bounds, the public I/O against $2^{\mathrm{log\_K\_ram}}$, the
image region, the code region (`CodeOutsideRam`,
`crates/binary-jolt-verifier/src/statement/code_end.rs::code_ram_end`) and the final PC, in Rust's
order. It then runs the advice check and `ProtectedWords::new` of `RamProtection::draw`
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`), which Rust
runs in `memory.read`: a statement they reject is rejected here instead. `check_row_exponent` cannot
fail on one sheet. Cost: $O(1)$ steps. `layoutOf` scans at most $12 \times 12$ chunk-count pairs.
`checkMemoryBounds` builds the canonical layout,
compares its 18 words, computes the RAM bound and its logarithm, and makes four more comparisons;
`PublicIo.of` checks a fixed set of segments; `adviceRegionsCheck` checks two regions and
`protectedWordsOf` sorts and merges at most five intervals; `CodeOutsideRam` and
`protectedWordsOf` read the extent that `TrustedProgram.ofRows` stored, so admission does not scan
the $2^b$ rows; and each other check is one comparison or one arithmetic operation. -/
def admitChecks (s : Statement) (h : Header) :
    Except AdmissionError Admitted := do
  let p := s.program
  let logT := h.logT.toNat
  if logT = 0 then throw .traceExponentZero
  if logTMax < logT then throw .traceExponentTooLarge
  if fixtureTraceMax < logT then throw .traceOutsideRegistration
  let logKRam := h.logKRam.toNat
  let ⟨w, hw⟩ ← admitLayout logT p.logKBytecode logKRam p.lowestAddress.toNat
  checkMemoryBounds s logKRam
  let floor ← (s.memoryLayout.remapped ramStart).mapError .publicIo
  match hio : PublicIo.of s.memoryLayout s.inputs s.outputs with
  | .error e => throw (.publicIo e)
  | .ok io =>
  if hm : 2 ^ logKRam < io.maskEnd then throw .ioRangeTooLarge
  else if p.imageStart < floor then throw .imageInsideIo
  else if him : 2 ^ logKRam < p.imageStart + 2 ^ p.logImageWords then throw .imageOutsideRam
  else if p.pcBase.toNat < s.memoryLayout.lowestAddress ∨
      2 ^ logKRam < (p.pcBase.toNat - s.memoryLayout.lowestAddress + 4 * p.extent + 7) / 8
    then throw .codeOutsideRam
  else
    let ⟨hfin⟩ ← checkFinalPc p.pcBase p.logKBytecode h.finalPc
    match adviceRegionsCheck s.memoryLayout (2 ^ logKRam) with
    | some (some e) => throw (.protectionLayout e)
    | some none => throw .adviceRegion
    | none =>
    match hpw : protectedWordsOf s.memoryLayout p.pcBase.toNat p.extent (2 ^ logKRam) with
    | .error e => throw (.protectionLayout e)
    | .ok pw =>
    pure ⟨s, h, w, hw.2.1.2.2.1, io, hio, hw.2.1.2.2.1 ▸ Nat.le_of_not_lt hm, hw.1, hw.2.1.1,
      hw.2.1.2.1, hw.2.1.2.2.2, hw.2.2.1, hw.2.1.2.2.1 ▸ hw.2.2.2,
      hw.2.1.2.2.1 ▸ Nat.le_of_not_lt him, hfin, pw,
      by rw [hw.2.1.2.2.1, ← p.extent_eq]; exact hpw⟩

/-- Admission retains the decoded header and statement and checks memory bounds at the
RAM exponent of that header. -/
theorem admitChecks_fields {statement : Statement} {header : Header} {adm : Admitted}
    (accepted : admitChecks statement header = .ok adm) :
    adm.header = header ∧ adm.statement = statement ∧
      checkMemoryBounds statement header.logKRam.toNat = .ok () := by
  unfold admitChecks at accepted
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at accepted
  cases memory : checkMemoryBounds statement header.logKRam.toNat <;>
    rw [memory] at accepted <;> repeat' first | contradiction | split at accepted
  cases accepted
  exact ⟨rfl, rfl, rfl⟩

-- CHECK: crates/binary-jolt-verifier/src/transcript.rs::statement_instance takes the
-- trace exponent and the entry PC from the same checked inputs as the public rows.
/-- Successful admission preserves the decoded header. The transcript takes its cycle
bound from the header and its entry PC from the trusted program. -/
theorem admitChecks_header {statement : Statement} {header : Header} {adm : Admitted}
    (accepted : admitChecks statement header = .ok adm) :
    adm.header = header ∧ adm.statement = statement ∧
      adm.instance.logT = header.logT.toNat.toUInt64 ∧
      adm.instance.entryPc = statement.program.entryPc := by
  obtain ⟨rfl, rfl, _⟩ := admitChecks_fields accepted
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- Admission with the verifier's error type. -/
def admit (s : Statement) (h : Header) : Except VerifierError Admitted :=
  (admitChecks s h).mapError .admission

end BinaryJoltQed.Verifier

namespace BinaryJoltQed.Protocol

open Verifier

/-- `ctx` takes its public data from the admitted context: `log_T`, the widths, the lowest
address, the public rows (with $M_0$, the I/O mask and values), the input words and the protected
words. -/
structure EvalContext.PublicAgrees {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)
    (adm : Admitted) : Prop where
  /-- The trace exponent. -/
  logT : ctx.logT = adm.logT
  /-- The chunk widths, hence $a$ and $b$. -/
  widths : ctx.widths = adm.widths
  /-- The lowest RAM byte address. -/
  lowestAddress : ctx.lowestAddress = adm.lowestAddress.toBitVec
  /-- The public rows, equal once the widths are. -/
  pub : HEq ctx.pub adm.pub
  /-- The input words, equal once the widths are. -/
  inputRam : HEq ctx.inputRam adm.inputRam
  /-- The protected RAM word intervals. -/
  protectedWords : ctx.protectedWords = adm.protectedWords

/-- Under `PublicAgrees`, the image table that `ramInitialImage` reads
(`pub.initialRam k ^^^ inputRam k`, `Protocol/Catalogue/Semantics.lean:411-412`) is the
admitted image. -/
theorem EvalContext.PublicAgrees.image {F : Type} [Field F] [CharP F 2] {ctx : EvalContext F}
    {adm : Admitted} (h : ctx.PublicAgrees adm) (k : Fin (2 ^ Tables.logKRam ctx.widths)) :
    ctx.pub.initialRam k ^^^ ctx.inputRam k =
      adm.imageRam (Fin.cast (by rw [h.widths]) k) := by
  obtain ⟨-, hw, -, hp, hi, -⟩ := h
  cases ctx
  dsimp only at hw hp hi k ⊢
  subst hw
  cases eq_of_heq hp
  cases eq_of_heq hi
  exact adm.initialRam_xor_inputRam k

end BinaryJoltQed.Protocol
