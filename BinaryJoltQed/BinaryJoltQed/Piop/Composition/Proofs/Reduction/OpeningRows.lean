import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LateFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReductionRows

/-!
# Prices of the original column opening

Direct closure leaves the sheet fold and the column point to the commitment
opening. Deferred closure draws one vector over the trace columns, a scalar,
and one challenge per committed column bit. The cycle reduction and this
opening use the local joint receiver before transporting the prices to the
placed wire. The separate family site remains in the raw replay.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.OpeningRows

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1 Openings
open Reduce.Cycles (TableView familyDeferred)
open Router.Slots (Errors)
open CrossingRegistration (originalFinishMoves originalFinishErrors placedFinishErrors)
open CrossingRegistration.AdmittedShape (Auxiliary)
open Commitment (reader)
open ReductionRows (view batch localRows)
open PublicRows (Row roundRows roundNodes rows_append)
open BinaryDraws (price)
open Memory.Bytecode.HostComposition (errors)
open private PublicRows.linear PublicRows.native_rounds PublicRows.round_count
  PublicRows.exit_rows PublicRows.one_part from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
open private squeeze_rows from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private PathBudget.quadratic_rounds from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget
open private Configured.column_cost from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private countVector from BinaryJoltQed.Piop.Composition.Proofs.Position.Native
open private CrossingRegistration.columnCount CrossingRegistration.finishMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private CrossingRegistration.last_moves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked

local notation "replay" => CrossingRegistration.AdmittedShape.replay
local notation "rows" => PublicRows.rows

def delta (n : ℕ) : Row := (n, ⟨.draw (.challenges .columns) 0, .binary 1⟩)
def alpha : Row := (1, ⟨.draw (.batching .columns) 0, .binary 1⟩)

def columnRows (n k : ℕ) : List Row := delta n :: alpha :: roundRows .columns k 2

/-- The direct branch still contains the opening events. Their guard excludes
both from the PIOP projection. The partials and check on growth are also free.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem event_split (r : ReplayShape) :
    rows r.openingEvents =
      if r.grows then columnRows r.traceColumns (8 + r.logCommittedSheets) else [] := by
  cases h : r.grows with
  | false =>
    have empty := PublicLedger.opening_nodes r
    rw [h, ite_eq_right Bool.false_ne_true, ← PublicRows.rows_nodes] at empty
    exact List.map_eq_nil_iff.mp empty
  | true =>
    have pos : 0 < r.traceColumns := by unfold ReplayShape.traceColumns; positivity
    rw [ReplayShape.openingEvents, ite_eq_left h, rows_append, rows_append, rows_append,
      PublicRows.linear _ _ pos, PublicRows.linear _ _ Nat.one_pos,
      PublicRows.native_rounds .columns (8 + r.logCommittedSheets) 2 (by omega)]
    change ([delta r.traceColumns] ++ [alpha] ++
      roundRows .columns (8 + r.logCommittedSheets) 2) ++ [] =
        columnRows r.traceColumns (8 + r.logCommittedSheets)
    exact List.append_nil _

private abbrev roundSpec (k : ℕ) : OracleProtocolSpec :=
  FreeM.append (columnCodec.sumcheckProtocolSpec k) fun _ => OracleProtocolSpec.done

private theorem round_draws (k : ℕ) :
    BinaryDraws (roundSpec k) (roundRows .columns k 2) := by
  have h := (PathBudget.quadratic_rounds k (roundNodes .columns k 2)
    (PublicRows.round_count _ _ _)).append BinaryDraws.done
  rw [List.append_nil] at h
  exact h

private theorem round_price (k : ℕ) :
    price (s := roundSpec k) (roundRows .columns k 2) =
      errors (q := OracleProtocolSpec.done) (columnCodec.sumcheckRbrError k) (fun _ => 0) := by
  funext c
  obtain ⟨lt, cost⟩ := Configured.column_cost k c
  obtain ⟨row, found, _, paid⟩ := (round_draws k).price_at c
  have inside : PhaseMap.localIndex c < (List.replicate k 2).length := by
    rw [List.length_replicate]
    exact lt
  simp only [roundRows, roundNodes, List.getElem?_map, List.getElem?_zipIdx,
    List.getElem?_eq_getElem inside, List.getElem_replicate, Option.map_some] at found
  cases Option.some.inj found
  exact paid.trans cost.symm

section Columns

variable {b : Admitted} {O : OracleBundle} (v : TableView b O)

private theorem positive : 0 < v.traceColumns :=
  Nat.mul_pos (by decide : 0 < 256) (Nat.two_pow_pos v.logTraceSheets)

/-- Delta has one coordinate for each trace column. Only the round count
uses the larger committed height.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnMix::draw` -/
theorem column_draws :
    BinaryDraws (openColumnsProtocolSpec v) (columnRows v.traceColumns (columnRounds v)) :=
  .vector (positive v) (.scalar (round_draws _))

theorem column_price :
    price (s := openColumnsProtocolSpec v) (columnRows v.traceColumns (columnRounds v)) =
      openColumnsRoundError v := by
  let k := columnRounds v
  have first : BinaryDraws (deltaProtocolSpec v) [delta v.traceColumns] :=
    .vector (positive v) .done
  have second : BinaryDraws (scaleProtocolSpec F128) [alpha] := .scalar .done
  have deltaPrice : price (s := deltaProtocolSpec v) [delta v.traceColumns] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    first.price_singleton.trans (funext fun _ => nodeError_one)
  have alphaPrice : price (s := scaleProtocolSpec F128) [alpha] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    second.price_singleton.trans (funext fun _ => nodeError_one)
  have scaled := second.price_append (roundSpec k) (roundRows .columns k 2)
  rw [alphaPrice, round_price] at scaled
  have full := first.price_append
    (FreeM.append (scaleProtocolSpec F128) fun _ => roundSpec k)
    ([alpha] ++ roundRows .columns k 2)
  rw [deltaPrice, scaled] at full
  exact full

def window (deferred : Bool) : List Row :=
  if deferred then columnRows v.traceColumns (columnRounds v) else []

theorem window_draws (deferred : Bool) :
    BinaryDraws (openingProtocolSpec v deferred) (window v deferred) := by
  cases deferred with
  | false => exact .done
  | true => exact column_draws v

theorem window_price (deferred : Bool) :
    price (s := openingProtocolSpec v deferred) (window v deferred) =
      openingRoundError v deferred := by
  cases deferred with
  | false => exact funext fun c => c.val.elim
  | true => exact column_price v

theorem window_count (deferred : Bool) :
    Count (openingProtocolSpec v deferred) (window v deferred).length := by
  cases deferred with
  | false => exact .done
  | true =>
    have h := countVector (positive v)
      (Count.challenge (X := F128) ((Count.sumcheck columnCodec (columnRounds v)).append Count.done))
    change Count (openColumnsProtocolSpec v) (columnRows v.traceColumns (columnRounds v)).length
    rw [columnRows, List.length_cons, List.length_cons, roundRows, List.length_map,
      PublicRows.round_count]
    rw [show columnRounds v + 1 + 1 = 1 + (1 + (columnRounds v + 0)) by omega]
    exact h

end Columns

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (u : Auxiliary)

/-- The original reader has exactly one native sheet. Placement can add
commitment sheets, without extending the vector of column coefficients. -/
theorem dimensions :
    (replay i u).traceColumns = 256 ∧ (view i).traceColumns = 256 ∧
    columnRounds (view i) = 8 + (replay i u).logCommittedSheets := by
  have native : (replay i u).logSheets = 0 := by
    change s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat = 0
    apply Nat.eq_zero_of_le_zero
    apply Nat.clog_le_of_le_pow
    have fits : Protocol.Layout.Admissible (s.placement.widths s.logKBytecode s.logKRam.toNat) :=
      i.placement.2.1.2.1
    unfold Protocol.Layout.Admissible Protocol.Layout.width at fits
    omega
  refine ⟨?_, rfl, rfl⟩
  simp only [ReplayShape.traceColumns, native, pow_zero, Nat.mul_one]

theorem actual_rows :
    rows (replay i u).openingEvents =
      if (replay i u).grows then columnRows 256 (8 + s.placement.logSheets) else [] := by
  rw [event_split, (dimensions i u).1,
    show (replay i u).logCommittedSheets = s.placement.logSheets from rfl]

abbrev deferred := familyDeferred (view i) (batch i)
abbrev opening := openingProtocolSpec (view i) (deferred i)
abbrev discard := FreeM.append (opening i) fun _ => OracleProtocolSpec.done

theorem window_eq (off : s.placement.integer = none) :
    rows (replay i u).openingEvents = window (view i) (deferred i) := by
  obtain ⟨cols, width, depth⟩ := dimensions i u
  rw [event_split, window, show deferred i = (replay i u).grows from
    (ReductionRows.hosted_components i u off).2.2, cols, width, depth]

theorem draws (off : s.placement.integer = none) :
    BinaryDraws (opening i) (rows (replay i u).openingEvents) := by
  rw [window_eq i u off]
  exact window_draws _ _

theorem count (off : s.placement.integer = none) :
    Count (opening i) (rows (replay i u).openingEvents).length := by
  rw [window_eq i u off]
  exact window_count _ _

theorem opening_price (off : s.placement.integer = none) :
    price (s := opening i) (rows (replay i u).openingEvents) =
      openingRoundError (view i) (familyDeferred (view i) (batch i)) := by
  rw [window_eq i u off]
  exact window_price _ _

/-- The final discard adds no draw on either branch. -/
theorem discard_draws (off : s.placement.integer = none) :
    BinaryDraws (discard i) (rows (replay i u).openingEvents) := by
  have h := (draws i u off).append BinaryDraws.done
  rw [List.append_nil] at h
  exact h

theorem discard_price (off : s.placement.integer = none) :
    price (s := discard i) (rows (replay i u).openingEvents) =
      errors (q := OracleProtocolSpec.done)
        (openingRoundError (view i) (familyDeferred (view i) (batch i))) (fun _ => 0) := by
  have h := (draws i u off).price_done
  rw [opening_price i u off] at h
  exact h

theorem auxiliary_price (off : s.placement.integer = none) :
    price (s := withAuxiliaryProtocolSpec (view i) (deferred i)) (rows (replay i u).openingEvents) =
      withAuxiliaryRoundError (view i) (deferred i) :=
  discard_price i u off

/-- At every receiver the lookup succeeds at the local challenge index.
The width describes the range of the actual challenge. -/
theorem receiver (off : s.placement.integer = none) (c : ChallengeNode oracleRoles (opening i)) :
    ∃ row, (rows (replay i u).openingEvents)[PhaseMap.localIndex c]? = some row ∧
      BinarySample ((challengeSpec oracleRoles (opening i)).Range c) row.1 ∧
      ¬ Subsingleton ((challengeSpec oracleRoles (opening i)).Range c) ∧
      openingRoundError (view i) (deferred i) c = row.2.price.error := by
  obtain ⟨row, found, sample, paid⟩ := (draws i u off).price_at c
  rw [opening_price i u off] at paid
  exact ⟨row, found, sample, sample.charged, paid⟩

def finishRows : List Row := localRows i u ++ rows (replay i u).openingEvents

theorem original_price (off : s.placement.integer = none) :
    price (s := (originalFinishMoves (view i) (batch i)).spec) (finishRows i u) =
      originalFinishErrors (view i) (batch i) := by
  have h := ReductionRows.price_append i u off (discard i) (rows (replay i u).openingEvents)
  rw [discard_price i u off] at h
  exact h

private theorem transport {m n : Moves} (e : m = n) (rs : List Row) (err : Errors m.spec)
    (paid : price (s := m.spec) rs = err) :
    price (s := n.spec) rs = cast (congrArg (fun w : Moves => Errors w.spec) e) err := by
  subst n
  exact paid

open CrossingRegistration.ResumeCycles (oracles placement)

/-- Use the same equality of moves as the checked finish, including its
conditional opening and the terminal return. -/
theorem placed_price (off : s.placement.integer = none) :
    price (s := (CrossingRegistration.finishMoves (oracles := oracles i)
      (reader i).program (placement i)).spec) (finishRows i u) =
      placedFinishErrors (o := oracles i) (reader i).program (placement i) := by
  have eq := CrossingRegistration.last_moves (reader i).program (view i)
    (portGeometry i.frame) (CrossingRegistration.columnCount i.frame) (ReductionRows.tensors i)
  exact transport eq (finishRows i u) (originalFinishErrors (view i) (batch i))
    (original_price i u off)

open BytecodeRows (selected)

variable (off : s.placement.integer = none) (route : Straddle.Family → ℕ → ℕ)
    (xs : CrossingRegistration.Selections i.frame)

theorem last_price :
    price (s := (BytecodeFinish.lastWindow (selected i off route xs)).spec) (finishRows i u) =
      placedFinishErrors (o := oracles i) (selected i off route xs).native (placement i) :=
  placed_price i u off

theorem combined_price :
    price (s := (BytecodeFinish.schedule (selected i off route xs)).spec)
        (rows (replay i u).bytecodeEvents ++ finishRows i u) =
      BytecodeFinish.combinedErrors (selected i off route xs) := by
  have h := BytecodeRows.finish_split i u off route xs (finishRows i u)
  dsimp only at h
  rw [last_price i u off route xs] at h
  exact h

private theorem phase_length (site : Site) (gs : List ChallengeGroup)
    (pos : 0 < coordinates gs) :
    (rows (draw site (.phase 1) [gs])).length = 1 := by
  rw [PublicRows.one_part site (.phase 1) gs rfl, squeeze_rows site (.phase 1) gs rfl rfl pos,
    List.length_singleton]

private theorem read_length (r : ReplayShape) (empty : r.readMembers = []) (time : 0 < r.logT) :
    (rows r.readEvents).length = 3 + (r.logKRam + r.logT) := by
  have output : (rows (draw .output (.phase 1)
      [group (.point r.logKRam) 0 ++ group (.linear (3 + 3 * r.pairReads.toNat)) 1])).length = 1 := by
    apply phase_length
    simp only [coords_append, group_coordinates, GroupKind.len]
    omega
  have protect : (rows (if r.crossings.isEmpty then plainLinear .readProtection 1
      else draw .ramProtect (.phase 1) [r.protectGroups])).length = 1 := by
    split
    · rw [PublicRows.linear _ _ Nat.one_pos, List.length_singleton]
    · apply phase_length
      simp only [ReplayShape.protectGroups, ramProtectGroups, coords_append, group_coordinates,
        GroupKind.len]
      omega
  simp only [ReplayShape.readEvents, empty, rows_append, PublicRows.exit_rows,
    PublicRows.native_rounds .read (r.logKRam + r.logT) 3 (by omega),
    PublicRows.linear (.batching .read) 3 (by decide), List.length_append, output, protect,
    List.length_singleton, List.length_nil, roundRows, List.length_map, PublicRows.round_count,
    Nat.add_zero, Nat.reduceAdd]

private theorem value_length (r : ReplayShape) (time : 0 < r.logT) :
    (rows r.valueEvents).length = 2 + r.logT := by
  simp only [ReplayShape.valueEvents, rows_append, PublicRows.exit_rows,
    PublicRows.native_rounds .value r.logT 4 time.ne',
    PublicRows.linear (.challenges .value) 2 (by decide),
    PublicRows.linear (.batching .value) 2 (by decide), List.length_append,
    List.length_singleton, List.length_nil, roundRows, List.length_map, PublicRows.round_count,
    Nat.add_zero, Nat.reduceAdd]

/-- Memory through bytecode uses the replay rows. Only the final reduction
uses the joint receiver. -/
def memoryRows : List Row :=
  let r := replay i u
  rows r.readEvents ++ (rows r.imageEvents ++ (rows r.valueEvents ++
    (rows r.bytecodeEvents ++ finishRows i u)))

theorem drops :
    (((memoryRows i u).drop (3 + ((reader i).admitted.logKRam + (reader i).admitted.logT))).drop
      (2 + (reader i).admitted.logT)) = rows (replay i u).bytecodeEvents ++ finishRows i u := by
  have time : 0 < s.logT := by
    rw [← (TailShape.readerDimensions i).1]
    exact (reader i).admitted.dims.trace.1
  have read : (rows (replay i u).readEvents).length =
      3 + ((reader i).admitted.logKRam + (reader i).admitted.logT) := by
    rw [(TailShape.readerDimensions i).2.1, (TailShape.readerDimensions i).1]
    exact read_length (replay i u) rfl time
  have value : (rows (replay i u).valueEvents).length = 2 + (reader i).admitted.logT := by
    rw [(TailShape.readerDimensions i).1]
    exact value_length (replay i u) time
  have image : rows (replay i u).imageEvents = [] := rfl
  simp only [memoryRows, image, List.nil_append]
  rw [← read, List.drop_left, ← value, List.drop_left]

/-- The price premise after the two cuts in bad_cycle_staged_original.
No agreement for the preceding read and value prices is used. -/
theorem aligned :
    price (s := (BadCycle.remaining (selected i off route xs)).spec)
      (((memoryRows i u).drop (3 + ((reader i).admitted.logKRam + (reader i).admitted.logT))).drop
        (2 + (reader i).admitted.logT)) =
      BytecodeFinish.combinedErrors (selected i off route xs) := by
  rw [drops]
  exact combined_price i u off route xs

/-- The opening has no stopping branch within a column round. Every row is
used exactly once on each path, even with arbitrary prover messages. -/
theorem ordered (off : s.placement.integer = none) (path : Path (opening i))
    {j : ℕ} {row : Row} (found : (rows (replay i u).openingEvents)[j]? = some row) :
    ∃! c : ChallengeNode oracleRoles (opening i),
      c ∈ challengeNodesOn oracleRoles (opening i) path ∧ PhaseMap.localIndex c = j ∧
      BinarySample ((challengeSpec oracleRoles (opening i)).Range c) row.1 ∧
      openingRoundError (view i) (deferred i) c = row.2.price.error := by
  let id : ℕ → PhaseId := fun n =>
    ⟨.openColumns, 0, if n < 2 then .draw n else .round (n - 2)⟩
  have spells := (count i u off).spells (fun n => some (id n)) id (fun _ _ => rfl)
  have bound : j < ((List.range (rows (replay i u).openingEvents).length).map id).length := by
    rw [List.length_map, List.length_range]
    exact (List.getElem?_eq_some_iff.mp found).choose
  obtain ⟨c, ⟨mem, _, idx⟩, unique⟩ := spells.ordered path j bound
  have pos := ((draws i u off).sample_at c).1.trans idx
  obtain ⟨entry, atIndex, sample, _, cost⟩ := receiver i u off c
  rw [pos, found] at atIndex
  obtain rfl := Option.some.inj atIndex
  refine ⟨c, ⟨mem, pos, sample, cost⟩, ?_⟩
  rintro d ⟨onPath, hd, sampled, _⟩
  exact unique d ⟨onPath, sampled.charged, ((draws i u off).sample_at d).1.symm.trans hd⟩

/-- Numerator of the binary-field charges in a row list. -/
def loss (rs : List Row) : ℕ := (rs.map fun r => binaryLoss r.2.price).sum

private theorem loss_append (xs ys : List Row) : loss (xs ++ ys) = loss xs + loss ys := by
  simp only [loss, List.map_append, List.sum_append]

private theorem loss_cons (x : Row) (xs : List Row) :
    loss (x :: xs) = binaryLoss x.2.price + loss xs := by
  simp only [loss, List.map_cons, List.sum_cons]

private theorem round_loss (stage : Stage) (k d : ℕ) :
    loss (roundRows stage k d) = k * d := by
  unfold loss roundRows roundNodes
  rw [List.map_map, List.map_map]
  change ((List.replicate k d).zipIdx.map Prod.fst).sum = k * d
  rw [List.zipIdx_map_fst, List.sum_replicate, nsmul_eq_mul, Nat.cast_id]

theorem opening_loss (r : ReplayShape) :
    loss (rows r.openingEvents) = if r.grows then 2 + 2 * (8 + r.logCommittedSheets) else 0 := by
  rw [event_split]
  cases r.grows with
  | false => rfl
  | true =>
    change loss (columnRows r.traceColumns (8 + r.logCommittedSheets)) = _
    rw [columnRows, loss_cons, loss_cons, round_loss]
    change 1 + (1 + (8 + r.logCommittedSheets) * 2) = 2 + 2 * (8 + r.logCommittedSheets)
    omega

theorem local_loss :
    loss (finishRows i u) =
      2 + (replay i u).logT * (replay i u).reduceDegree +
        (if (replay i u).grows then 2 + 2 * (8 + (replay i u).logCommittedSheets) else 0) := by
  have reduction : loss (localRows i u) = 2 + (replay i u).logT * (replay i u).reduceDegree := by
    rw [localRows, ReductionRows.hostedRows, ReductionRows.rest, loss_cons, loss_cons, round_loss]
    change 1 + (1 + (replay i u).logT * (replay i u).reduceDegree) = _
    omega
  rw [finishRows, loss_append, reduction, opening_loss]

/-- The additional raw coefficient site costs one unit exactly when a
crossing is occupied. No identification of the two sequences is needed. -/
theorem raw_loss (off : s.placement.integer = none) :
    loss (rows ((replay i u).reductionEvents ++ (replay i u).openingEvents)) =
      loss (finishRows i u) + (ReductionRows.active i).toNat := by
  have gamma : loss (ReductionRows.gammaRows i) = (ReductionRows.active i).toNat := by
    unfold ReductionRows.gammaRows
    cases ReductionRows.active i <;> rfl
  rw [ReductionRows.replay_append i u off, finishRows, localRows, ReductionRows.block]
  simp only [loss_append, loss_cons, gamma, ReductionRows.joint]
  omega

end BinaryJoltQed.Piop.Composition.Epoch1.OpeningRows
