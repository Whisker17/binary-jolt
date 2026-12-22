import BinaryJoltQed.Piop.Composition.Defs.Reduction.Prefix
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces

/-!
# The original epoch-1 commitment

The original oracle stores all placed sheets, including crossing records on growth sheets.
The cycle reduction flattens the column and sheet, while the query interpolates each sheet
and cycle separately. The two orders agree on every witness.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Original

open Interactive Interaction Protocol Verifier Verifier.Transcript Integer.Bridge
open Integer (multilinearAt)
open EvalContext (mleAt slice)
open Reduce.Cycles (TableView)
open Router.Cycles (ConfiguredOracles)
open private bridge_mle swap_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private mleAt_append from BinaryJoltQed.Piop.Router.Cycles.Proofs.Languages

variable (frame : Spec.Epoch1.PlacedHeader) (admitted : Admitted)

/-- Interpolate the in-sheet column, then the cycle and finally the sheet.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
@[reducible] def witnessInterface : OracleInterface frame.Sheets where
  Query := (Fin 8 → F128) × (Fin frame.logT → F128) × (Fin frame.placement.logSheets → F128)
  spec := ((Fin 8 → F128) × (Fin frame.logT → F128) ×
    (Fin frame.placement.logSheets → F128)) →ₒ F128
  answer witness query :=
    multilinearAt query.2.2 fun sheet => multilinearAt query.2.1 fun cycle =>
      multilinearAt query.1 fun column => Integer.Records.boolField (witness sheet cycle column)

/-- No auxiliary commitment is needed on the branch without M. -/
abbrev bundle := OracleBundle.of frame.Sheets (witnessInterface frame)

/-- A flat column has the sheet number above its low eight bits. -/
def cell (data : frame.Sheets) (cycle column : ℕ) : Bool :=
  data (Fin.ofNat _ (column / 256)) (Fin.ofNat _ cycle) (Fin.ofNat 256 column)

/-- The native trace occupies sheet zero. The other sheets remain available to reduction. -/
def table : TableView admitted (bundle frame) where
  logTraceSheets := 0
  logCommittedSheets := frame.placement.logSheets
  trace_le := Nat.zero_le _
  cells data cycle column := if cell frame data cycle column then 1 else 0

/-- Every original commitment is binary, including all padding and unused ranks. -/
theorem binary (data : frame.Sheets) :
    ∀ i j, (table frame admitted).cells data i j = 0 ∨ (table frame admitted).cells data i j = 1 := by
  intro i j
  simp only [table]
  split <;> simp

variable (time : frame.logT = admitted.logT) (ram : frame.logKRam = admitted.logKRam)
    (widths : frame.widths = admitted.widths)

/-- The native routing table reads exactly the 256 original columns on sheet zero. -/
def oracles : ConfiguredOracles admitted where
  bundle := bundle frame
  trace data cycle := data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) cycle)

/-- The selected header fixes the height and width of the entire table. -/
def placement : Placement (table frame admitted) :=
  ⟨frame, time, ram, widths, rfl⟩

/-- Reading the committed table through the placement recovers every original cell. -/
theorem witness_eq (data : frame.Sheets) :
    (placement frame admitted time ram widths).witness data = data := by
  funext sheet cycle column
  change Fin (2 ^ frame.placement.logSheets) at sheet
  change Fin (2 ^ frame.logT) at cycle
  have index : cell frame data cycle (sheet.val * 256 + column.val) = data sheet cycle column := by
    unfold cell
    have div : (sheet.val * 256 + column.val) / 256 = sheet.val := by omega
    congr 1 <;> apply Fin.ext
    · change (sheet.val * 256 + column.val) / 256 % _ = _
      rw [div]
      exact Nat.mod_eq_of_lt sheet.isLt
    · exact Nat.mod_eq_of_lt cycle.isLt
    · change (sheet.val * 256 + column.val) % 256 = _
      omega
  change decide ((if cell frame data cycle (sheet.val * 256 + column.val) then
    (1 : F128) else 0) = 1) = data sheet cycle column
  rw [index]
  cases data sheet cycle column <;> simp

/-- The memory and key-link trace is the native oracle's sheet zero. -/
theorem trace_eq {host : JoinHost admitted (oracles frame admitted time)}
    (source : CycleSource host (placement frame admitted time ram widths)) (data : frame.Sheets) :
    source.trace data = (oracles frame admitted time).trace data := by
  funext cycle column
  exact congrArg (fun sheets : frame.Sheets => sheets ⟨0, Nat.two_pow_pos _⟩
    (Fin.cast (congrArg (2 ^ ·) time.symm) cycle) column)
    (witness_eq frame admitted time ram widths data)

/-- Split the final column point at bit eight and keep the separate cycle point. -/
def columnQuery {columns cycles : ℕ} (point : Fin columns → F128) (cycle : Fin cycles → F128) :
    (bundle frame).Query :=
  (slice point 0 8, slice cycle 0 frame.logT, slice point 8 frame.placement.logSheets)

/-- The final read goes to the original commitment. -/
def access : Openings.ColumnAccess (table frame admitted) where
  query := columnQuery frame
  read _ answer := answer

/-- Splitting the column index at bit eight recovers the in-sheet column and sheet number. -/
private theorem column_answer {sheets cycles : ℕ} (hs : sheets = frame.placement.logSheets)
    (ht : cycles = frame.logT) (data : frame.Sheets)
    (x : Fin (8 + sheets) → F128) (r : Fin cycles → F128) :
    (bundle frame).answer data (columnQuery frame x r) =
      mleAt x fun z => mleAt r fun j => if cell frame data j z then 1 else 0 := by
  subst sheets cycles
  let low := slice x 0 8
  let high := slice x 8 frame.placement.logSheets
  have split : Fin.append low high = x := by
    funext i
    refine Fin.addCases (fun k => ?_) (fun k => ?_) i
    · rw [Fin.append_left]
      simp [low, slice, EvalContext.coord, show k.val < 8 + frame.placement.logSheets by omega]
      rfl
    · rw [Fin.append_right]
      simp [high, slice, EvalContext.coord, k.isLt]
      rfl
  have full : slice r 0 frame.logT = r := by
    funext i
    simp [slice, EvalContext.coord, i.isLt]
  change (multilinearAt high fun sheet => multilinearAt (slice r 0 frame.logT) fun cycle =>
    multilinearAt low fun column => Integer.Records.boolField (data sheet cycle column)) = _
  simp only [bridge_mle, full]
  conv => rhs; arg 1; rw [← split]
  rw [mleAt_append]
  have index (a : Fin (2 ^ 8)) (b : Fin (2 ^ frame.placement.logSheets))
      (j : Fin (2 ^ frame.logT)) :
      cell frame data j (Tables.concat a b) = data b j a := by
    unfold cell
    have div : (a.val + 256 * b.val) / 256 = b.val := by omega
    congr 1 <;> apply Fin.ext
    · change (a.val + 256 * b.val) / 256 % _ = _
      rw [div, Nat.mod_eq_of_lt b.isLt]
    · exact Nat.mod_eq_of_lt j.isLt
    · change (a.val + 256 * b.val) % 256 = _
      omega
  simp_rw [index]
  rw [swap_mle low high (fun a b => mleAt r fun j => if data b j a then 1 else 0)]
  exact congrArg (mleAt high) (funext fun sheet => swap_mle r low (fun j a =>
    Integer.Records.boolField (data sheet j a)))

/-- The oracle query evaluates the same cells as the final cycle reduction. -/
theorem agrees (ht : frame.logT = admitted.logT) : (access frame admitted).Agrees := by
  intro data x r
  exact column_answer frame rfl ht.symm data x r

/-- Run the outer batch through the original opening without an integer reservation. -/
def script {host : JoinHost admitted (oracles frame admitted time)}
    (source : CycleSource host (placement frame admitted time ram widths))
    (binding : SlotBinding host) (absent : frame.placement.integer.isSome = false) :
    Batches (bundle frame) :=
  source.fromOuter binding absent (access frame admitted)

end BinaryJoltQed.Piop.Composition.Epoch1.Original
