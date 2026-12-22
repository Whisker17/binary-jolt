import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Extraction
import BinaryJoltQed.Piop.Ports.Proofs.Run.ReplayStep
import BinaryJoltQed.Run.Sail.Trace

/-!
# The selected halt and public outputs of epoch-1 replay

The final bytecode check selects the halt variant in the configured catalogue. The RAM
output check uses the history including the committed port writes. At the first halt
the machine already has the final state, even when the trace includes padding.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (boolTable laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool bitHom mapTable)
open BinaryJoltQed.Run (TraceRuns OutputsMatch initialState)
open BinaryJoltQed.Run.Sail (firstHalt firstHalt_halted firstHalt_eq_last not_halted_of_lt halted_last)
open BinaryJoltQed.Rv64i (Program Window Halted run step step_eq_some_iff run_add_cycles)
open BinaryJoltQed.Verifier.Transcript (F128)
open private baseHalt from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Extraction

variable {widths : ChunkWidths} {pub : PublicRows (logKRam widths) (logKBytecode widths)}
  {rows : List CrossingRow} {cfg : Configuration} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {F : Type} [Field F] [CharP F 2]

/-- Both the native history and the sum of committed port increments commute with the
embedding of the binary field. This holds before any check on the crossing rows. -/
private theorem ramFinal_embed {T : ℕ} {B : Fin T → Fin 256 → Bool}
    {bits : Fin T → Fin 256 → F} (embed : ∀ j c, bits j c = ofBool (B j c))
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    (bitHom : ZMod 2 →+* F) (ramFinal widths (boolTable B) rows pub k i) =
      ramFinal widths bits rows pub k i := by
  have mapped : bits = mapTable bitHom (boolTable B) :=
    (funext fun j => funext (embed j)).trans (Protocol.Tables.embed_eq_mapTable B)
  unfold ramFinal
  rw [mapped, Protocol.Tables.ramFinal_map]
  simp only [map_add, map_sum, recordIncrement_eq F, recordIncrement_eq (ZMod 2),
    Protocol.Tables.map_ofBool]

variable {logT : ℕ} {B : Fin (2 ^ logT) → Fin 256 → Bool} [DecidableEq F]

/-- The pointwise output equations fix every bit of each masked word. The final scan
identifies these words with the extracted RAM.
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::RamOutputCheckSymbolic::output_expression` -/
private theorem extractedOutputs {low : Rv64i.Word}
    (inst : ValidInstance cfg logT widths pub low prog)
    {bits : Fin (2 ^ logT) → Fin 256 → F} (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot widths bits) (outputs : OutputsAgree widths bits rows pub) :
    OutputsMatch pub (extract cfg widths bits rows pub (Fin.last _)) := by
  have ramExp : logKRam widths ≤ 64 := by have := inst.dims.ram.2; omega
  have ram := scanAgreesWithExtract cfg widths rows pub inst.encoded inst.lists ramExp bits B
    embed chunks (Fin.last _)
  have history := (scanAgreesWithHistory B widths pub rows (hot_of_embed B widths embed chunks)).2.2
  intro k hk
  rw [ram, Fin.val_last]
  change scanFinal B widths rows pub k = pub.valIo k
  rw [← history k]
  apply Run.Sound.wordOf_eq_of_bits
  intro i
  apply Run.Sound.bitHom_injective (F := F)
  rw [ramFinal_embed (widths := widths) (rows := rows) (pub := pub) embed k i,
    Protocol.Tables.map_wordBit]
  simpa only [Protocol.Tables.ioMask, hk, ofBool, ↓reduceIte, one_mul, CharTwo.add_eq_zero,
    Protocol.Tables.valIo] using outputs k i

/-- **The epoch-1 extractor gives an accepting machine trace.** The configured public
row check and the program listing identify the instruction at the final PC. The first
halt can precede the last cycle. Every run from that length onward returns the same
state, including the masked output words.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem traceRuns_of_liveTables
    (inst : ValidInstance cfg logT widths pub w.lowestAddress prog)
    (ordinary : cfg.ap = false) (flag : w.zicclsm = cfg.zicclsm)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot widths bits) (entry : Protocol.EntryPc widths bits pub)
    (panic : Bool) (final : FinalRowHalts cfg widths pub panic)
    (outputs : OutputsAgree widths bits rows pub)
    (laneRows : LaneRowsHold cfg widths bits rows pub w.lowestAddress)
    (integerRows : IntegerRecordsHold cfg widths bits rows pub)
    (cycles : ℕ → LinkCycle)
    (decoded : ∀ j : Fin (2 ^ logT), cycles j.val =
      linkCycleOf cfg (laneRow cfg B widths pub j) (laneBase rows B widths pub j)
        (laneParts B widths j))
    (tables : ∀ family : Family, Table family)
    (layout : rows = (tables .load).live ++ (tables .store).live)
    (valid : ∀ f, (tables f).Valid)
    (inside : ∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam widths)
    (key : ∀ f α b u, TableKeyLinkAt logT (tables f) (fun n => (cycles n).key) α b u)
    (values : ∀ f, ∃ view v,
      ValueReads (tables f) view cycles (scanPairs B widths pub rows (tables f)) v ∧
      ValueHolds (tables f) view v)
    (selector : ℕ → Bool)
    (control : ∀ j : Fin (2 ^ logT), selector j.val =
      (laneRow cfg B widths pub j).crossesWord cfg ((laneParts B widths j).pos.toNat % 8))
    (coverage : CoverageHolds F128 logT selector [(tables .load).records, (tables .store).records]) :
    let σ := extract cfg widths bits rows pub
    TraceRuns prog w pub panic σ ∧ (σ (Fin.last _)).pc = pub.final ∧
      ∃ d : Fin (2 ^ logT + 1), Halted prog (σ d) ∧
        (∀ j, j < d → ¬ Halted prog (σ j)) ∧ σ d = σ (Fin.last _) ∧
        ∀ n, d.val ≤ n → run prog w n (initialState pub) = some (σ d) := by
  intro σ
  have last : ∃ f, pub.finalRow = some f ∧ pub.valid f = true := by
    obtain ⟨_, f, found, validRow, _⟩ := final
    exact ⟨f, found, validRow⟩
  obtain ⟨steps, reached, pc⟩ := replay_of_liveTables inst ordinary flag bits embed chunks entry
    last laneRows integerRows cycles decoded tables layout valid inside key values selector control coverage
  have trace : TraceRuns prog w pub panic σ := by
    refine ⟨rfl, steps, ?_, extractedOutputs inst embed chunks outputs⟩
    exact (congrArg prog pc).trans (baseHalt inst.lists final)
  have pos := Nat.two_pow_pos logT
  let d := firstHalt trace pos
  have same : σ d = σ (Fin.last _) := firstHalt_eq_last trace pos
  refine ⟨trace, pc, d, firstHalt_halted trace pos, not_halted_of_lt trace pos, same, ?_⟩
  intro n hn
  rw [same]
  have aligned := (halted_last trace pos).1
  have loop : step prog w (σ (Fin.last _)) = some (σ (Fin.last _)) := by
    refine (step_eq_some_iff ..).mpr ⟨aligned, _, trace.halts, ?_, aligned,
      Option.isSome_iff_exists.mpr ⟨_, trace.halts⟩⟩
    cases panic <;> rfl
  induction n, hn using Nat.le_induction with
  | base => exact (reached d).trans (congrArg some same)
  | succ n _ ih =>
    rw [run_add_cycles, ih, Option.bind_eq_bind, Option.bind_some, run, loop,
      Option.bind_eq_bind, Option.bind_some, run]

end BinaryJoltQed.Constraints.Run.Epoch1
