import BinaryJoltQed.Piop.Ports.Proofs.Run.FirstHalt

/-!
# First halt at the selected epoch-1 widths

The real rows stop before the halt. The search includes both the entry state and
the state after the last cycle, so it also covers an empty run and a full trace
without padding.
`crates/binary-jolt-trace/src/adapt.rs::adapt`,
`crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall`
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKBytecode logKRam ofBool)
open BinaryJoltQed.Rv64i (Halted Program)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)
open private epoch1Replay firstHaltOrBound firstHaltOrBound_eq from
  BinaryJoltQed.Piop.Ports.Proofs.Run.FirstHalt

/-- Search the trace determined by sheet zero and the decoded live load and store
rows at the frame's selected widths. If no state halts, return the trace bound. -/
noncomputable def stepsOfSheets (f : PlacedHeader) (src : Program)
    (P : PublicRows (logKRam f.widths) (logKBytecode f.widths)) (sheets : f.Sheets) : ℕ :=
  epoch1Replay f src f.widths P sheets

/-- Both embeddings recover the same Boolean table before the first update. -/
private theorem search_eq_of_embed (src : Program) (cfg : Configuration) (w : ChunkWidths)
    (P : PublicRows (logKRam w) (logKBytecode w)) (F : Type) [Field F] [DecidableEq F]
    {t : ℕ} (B : Fin (2 ^ t) → Fin 256 → Bool) (rows : List CrossingRow) :
    firstHaltOrBound src (extract (logT := t) cfg w (fun j c => (ofBool (B j c) : F128)) rows P) =
    firstHaltOrBound src (extract (logT := t) cfg w (fun j c => (ofBool (B j c) : F)) rows P) := by
  exact congrArg (fun table => firstHaltOrBound src
    (fun j : Fin (2 ^ t + 1) => stateAt table w P rows cfg j.val))
    ((Run.Sound.boolOf_embed (F := F128) B).trans (Run.Sound.boolOf_embed (F := F) B).symm)

/-- The halt and strict-prefix facts on the extracted trace identify the step
count without any additional witness for the execution. -/
theorem stepsOfSheets_eq (f : PlacedHeader) (src : Program)
    (P : PublicRows (logKRam f.widths) (logKBytecode f.widths)) (sheets : f.Sheets)
    (F : Type) [Field F] [DecidableEq F] {n : ℕ} (hn : n ≤ 2 ^ f.logT) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := f.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    let σ := extract (logT := f.logT) f.registration.configuration f.widths bits rows P
    Halted src (σ ⟨n, Nat.lt_succ_of_le hn⟩) →
    (∀ j : Fin (n + 1), j.val < n →
      ¬ Halted src (σ (Fin.castLE (Nat.succ_le_succ hn) j))) →
    stepsOfSheets f src P sheets = n := by
  intro B bits tables rows σ halted before
  exact (search_eq_of_embed src f.registration.configuration f.widths P F (t := f.logT) B rows).trans
    (firstHaltOrBound_eq src σ hn halted before)

end BinaryJoltQed.Constraints.Run.Epoch1
