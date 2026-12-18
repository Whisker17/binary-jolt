import BinaryJoltQed.Verifier.Stages.Batch

/-!
# The halt check of the `memory/bytecode` stage

Rust rejects a public proof whose final row is not the halt that the statement's panic bit
claims, before the stage's first draw (`check_public_halt`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`, which
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`
calls after building the inputs and before `draw_challenges`). On the
admitted path the program is public and the role has no output, so the check always runs. It
reads row $f = (\mathrm{final} - \mathrm{pc}_{\rm base})/4$ of the packed rows and requires
`HaltSuccessor::matches_encoded`
(`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor::matches_encoded`):
the XOR of $[\mathrm{halt}]$, $2 \cdot \mathrm{imm}_{<32}$ and $2^{33}(\mathrm{rs1} \oplus
\mathrm{rs2})$ over the set lanes is 1. A mismatch is `BinaryJoltVerifierError::FinalPcNotHalt`
(`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError`), here
`StageError.finalPcNotHalt`.

`haltCheck` reads the same three parts off the admitted rows: the halt variant's selector, the
low 32 immediate bits and the XORs of the two source register indicators. `haltCheck_iff` shows
that it holds exactly when `FinalRowHalts` does. The spec's `FinalRowHalts` also asks that the
row be valid; `haltCheck` does not read the valid flag, as Rust does not, and the packed-row
identities supply it (`Admitted.encoded`: an invalid row sets no variant selector).
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.Bytecode

open BinaryJoltQed.Protocol

/-- `SelectsVariant` is decided by a scan of the 64 selector positions. -/
instance {w : Layout.ChunkWidths} (pub : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
    (k : Fin (2 ^ Tables.logKBytecode w)) (v : Bytecode.Variant) :
    Decidable (SelectsVariant w pub k v) := by
  unfold SelectsVariant; infer_instance

/-- The final row is the claimed halt: the checked final row exists, sets the selector of
`haltVariant panic`, has zero low 32 immediate bits, and its two source register indicators
have equal XORs (`registerXor`). One `finalRow`, a scan of the 64 variant selectors, one
truncation and two scans of 32 register bits: a constant number of operations, as Rust's one
packed-row fold. -/
def haltCheck (adm : Admitted) : Bool :=
  match adm.pub.finalRow with
  | none => false
  | some f =>
    decide (SelectsVariant adm.widths adm.pub f (haltVariant adm.statement.panic)) &&
      decide ((adm.pub.imm f).setWidth 32 = 0#32) &&
      decide (registerXor (adm.pub.rs1Ra f) = registerXor (adm.pub.rs2Ra f))

/-- On admitted rows, a row that selects a variant is valid: the packed-row identities give an
invalid row no variant selector. -/
theorem valid_of_selectsVariant {adm : Admitted} {f : Fin (2 ^ adm.logKBytecode)}
    {v : Bytecode.Variant} (h : SelectsVariant adm.widths adm.pub f v) : adm.pub.valid f = true := by
  obtain ⟨q, hq, -⟩ := h
  by_contra hv
  have := (adm.encoded.invalid f (by simpa using hv)).1 q
  rw [hq] at this
  cases this

/-- `haltCheck` holds exactly when the final row is the claimed halt. -/
theorem haltCheck_iff (adm : Admitted) :
    haltCheck adm = true ↔ FinalRowHalts adm.widths adm.pub adm.statement.panic := by
  unfold haltCheck FinalRowHalts
  constructor
  · intro h
    split at h
    · cases h
    · rename_i f hf
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨hs, hi⟩, hr⟩ := h
      exact ⟨adm.pcRange, f, hf, valid_of_selectsVariant hs, hs, hi, hr⟩
  · rintro ⟨-, f, hf, -, hs, hi, hr⟩
    rw [hf]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨hs, hi⟩, hr⟩

/-- An admitted context that passes `haltCheck` satisfies `FinalRowHalts`. -/
theorem haltCheck_sound {adm : Admitted} (h : haltCheck adm = true) :
    FinalRowHalts adm.widths adm.pub adm.statement.panic :=
  (haltCheck_iff adm).1 h

end BinaryJoltQed.Verifier.Stages.Memory.Bytecode
