import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Indexed

/-!
# Extracting an epoch-1 step count from the first oracle message

The public shape fixes the sheet oracle. The instance fixes the selected rows
and the program before the prover sends those sheets. The remaining script and
its local soundness for the sheet identities are inputs to the composition.
The extractor computes a length on every transcript, including a rejected one.
Only the identities justify the Sail run at that length.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.SheetExtraction

open Interactive Interaction PFunctor.FreeM
open Constraints.Run (laneRow)
open Constraints.Run.Epoch1 (indexedReplay stepsOfSheets laneBase scanPairs
  OutputsAgree ProtectionHolds LaneRowsHold)
open Integer (IntegerEquationsHold multilinearAt)
open Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds ParityCoverage)
open Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open Straddle (LinkCycle linkCycleOf TableKeyLinkAt ValueReads ValueHolds CoverageHolds)
open Protocol (laneParts)
open Protocol.Layout (balancedWidths)
open Protocol.Tables (PublicRows logKBytecode logKRam ofBool)
open Rv64i (Window)
open Spec (pointerIndicators ramWindow)
open Spec.Epoch1 (HaltingSailRun Instance Shape)
open Verifier.Transcript (F128)

variable {s : Shape}

/-- Reindex the admitted public rows by the sums of the selected widths. -/
def selectedRows (i : Instance s) :
    PublicRows (logKRam i.frame.widths) (logKBytecode i.frame.widths) :=
  cast (congrArg₂ PublicRows i.selectedLayout.2.2.1.symm i.selectedLayout.2.2.2.symm) i.base.pub

/-- The link and the coverage bit use the same native row and the same live
load and store history as replay. -/
def rowAt (i : Instance s) (sheets : s.Sheets) (j : Fin (2 ^ s.logT)) : LinkCycle × Bool :=
  let f := i.frame
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let tables := f.decodeTable sheets
  let rows := (tables .load).live ++ (tables .store).live
  let row := laneRow f.registration.configuration B f.widths (selectedRows i) j
  let parts := laneParts B f.widths j
  (linkCycleOf f.registration.configuration row (laneBase rows B f.widths (selectedRows i) j) parts,
    row.crossesWord f.registration.configuration (parts.pos.toNat % 8))

/-- Replay obligations for the original commitment. Admission supplies the table
dimensions and the final index. The check at that index concerns public row fields.
A reserved M table needs the same bridge datum for arithmetic, pointers and
membership even when no records are live. With no reservation, enabled M requires
a zero Advice fetch throughout the native trace.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare` -/
def identitiesRelation (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let W := cast (congrArg (fun a => Window (2 ^ a)) i.selectedLayout.2.2.1.symm)
    (ramWindow s.configuration i.base)
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let bits := fun j c => (ofBool (B j c) : F128)
  let tables := f.decodeTable sheets
  let rows := (tables .load).live ++ (tables .store).live
  let cycles := fun n => (rowAt i sheets (Fin.ofNat _ n)).1
  let selector := fun n => (rowAt i sheets (Fin.ofNat _ n)).2
  Protocol.ChunksOneHot f.widths bits ∧
  Protocol.EntryPc f.widths bits P ∧
  (∀ k, P.finalRow = some k → P.valid k = true ∧
    Protocol.Configured.SelectsVariant f.registration.configuration f.widths P k
      (Protocol.haltVariant i.statement.panic) ∧
    (P.imm k).setWidth 32 = 0#32 ∧
    Protocol.registerXor (P.rs1Ra k) = Protocol.registerXor (P.rs2Ra k)) ∧
  OutputsAgree f.widths bits rows P ∧
  ProtectionHolds f.widths bits rows P i.base.protectedWords ∧
  LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress ∧
  (∀ family, ∀ g < (tables family).census.live,
    ((tables family).row g).baseWord + 1 < 2 ^ logKRam f.widths) ∧
  (∀ family α x u, TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) ∧
  (∀ family, ∃ view v,
    ValueReads (tables family) view cycles (scanPairs B f.widths P rows (tables family)) v ∧
    ValueHolds (tables family) view v) ∧
  CoverageHolds F128 f.logT selector [(tables .load).records, (tables .store).records] ∧
  (match f.placement.integer with
  | some m =>
    ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data)
        (witness : ArithmeticWitness v) (input : PrologueInput witness.sparse),
      v.logT = f.logT ∧ v.admitted.widths = f.widths ∧
      v.bytecode.configuration = f.registration.configuration ∧ HEq v.bytecode.pub P ∧
      v.pointer.committedSheetsLog = f.placement.logSheets ∧
      (∀ j c, v.pointer.cell d j c = Original.cell f sheets j.val c.val) ∧
      v.registration.placement.counts = (fun op => f.header.integerCount (MOpcode.index op)) ∧
      (∀ op, witness.layout.capacities op = f.placement.integerCapacity (MOpcode.index op)) ∧
      IntegerEquationsHold (witness.layout.toIntegerSystem
        (mLayout_residualBounded _ witness.admitted))
        (witness.layout.logicalVector (witness.live d)) ∧
      witness.sparse.SparseRelationsHold input (witness.sources d) ∧
      v.registration.placement.ranks = m.ranks ∧
      List.ofFn v.pointer.width = balancedWidths f.logT m.pointerChunks ∧
      v.pointer.OneHot v.live d ∧ ParityCoverage v d ∧ MembershipHolds v d ∧
      let ws := balancedWidths f.logT m.pointerChunks
      let spans := Piop.Integer.Records.recordSpans m.ranks (pointerIndicators ws).flatten.length
      let rects := f.placement.rects.drop (f.placement.rects.length - spans.length)
      v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
        ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩)
  | none =>
    f.registration.configuration.m = true →
    ∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
        (dim : a.logT = f.logT),
      a.widths = f.widths ∧ native.configuration = f.registration.configuration ∧
      HEq native.pub P ∧
      let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
      ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
        (Piop.Memory.Bytecode.adviceRowTable native) j = 0)

/-- Replaying the committed bits recovers a halting execution within the
original capacity and time bounds. The search also includes the last state. -/
theorem replay_of_identities (i : Instance s) (sheets : s.Sheets)
    (holds : identitiesRelation i sheets) :
    HaltingSailRun i (stepsOfSheets i.frame i.source (selectedRows i) sheets) := by
  obtain ⟨chunks, entry, finalRow, outputs, protect, lanes, bounds, keys, values, coverage,
    integer⟩ := holds
  have index (j : Fin (2 ^ s.logT)) : Fin.ofNat (2 ^ s.logT) j.val = j :=
    Fin.ext (Nat.mod_eq_of_lt j.isLt)
  refine indexedReplay i sheets F128 (fun n => (rowAt i sheets (Fin.ofNat _ n)).1)
    (fun n => (rowAt i sheets (Fin.ofNat _ n)).2) chunks entry finalRow outputs protect lanes
    ?_ bounds keys values ?_ coverage integer
  · exact fun j => congrArg Prod.fst (congrArg (rowAt i sheets) (index j))
  · exact fun j => congrArg Prod.snd (congrArg (rowAt i sheets) (index j))

/-- The oracle interface depends only on the shape, including the growth sheets.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
@[reducible] def sheetInterface (s : Shape) : OracleInterface s.Sheets where
  Query := (Fin 8 → F128) × (Fin s.logT → F128) × (Fin s.placement.logSheets → F128)
  spec := ((Fin 8 → F128) × (Fin s.logT → F128) ×
    (Fin s.placement.logSheets → F128)) →ₒ F128
  answer sheets query :=
    multilinearAt query.2.2 fun sheet => multilinearAt query.2.1 fun cycle =>
      multilinearAt query.1 fun column => Integer.Records.boolField (sheets sheet cycle column)

/-- Every admitted instance of this shape uses the original oracle without a cast. -/
theorem sheetInterface_eq (i : Instance s) :
    sheetInterface s = Original.witnessInterface i.frame := rfl

/-- The remaining verifier receives the empty input bundle paired with the new oracle. -/
abbrev Remaining (s : Shape) (rest : OracleProtocolSpec) :=
  Choreo.OracleScript (Instance s) (.sum .empty (OracleBundle.of s.Sheets (sheetInterface s)))
    Unit .empty rest Unit Unit

/-- Place the original oracle before all draws and any auxiliary commitments. -/
def withSheetsSpec (s : Shape) (rest : OracleProtocolSpec) : OracleProtocolSpec :=
  OracleProtocolSpec.oracle s.Sheets (sheetInterface s) rest

instance withSheetsUniform (s : Shape) (rest : OracleProtocolSpec)
    [u : Choreo.HasUniformChallenges rest] :
    Choreo.HasUniformChallenges (withSheetsSpec s rest) :=
  ⟨.oracle _ _ u.uniform⟩

variable {rest : OracleProtocolSpec}

/-- Send all sheets as the first message, then execute the supplied script.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def withSheets (remaining : Remaining s rest) :
    Choreo.OracleScript (Instance s) .empty Unit .empty (withSheetsSpec s rest) s.Sheets Unit :=
  fun i => (Choreo.attachWitness (In := .empty) (sheetInterface s) i).bind remaining

/-- No challenge occurs in the first message. Each later node keeps its local price. -/
def withSheetsError (s : Shape) (price : ChallengeNode oracleRoles rest → ENNReal) :
    ChallengeNode oracleRoles (withSheetsSpec s rest) → ENNReal :=
  let first := OracleProtocolSpec.oracle s.Sheets (sheetInterface s) OracleProtocolSpec.done
  combineDraw (m := fun _ => ENNReal) oracleRoles first (fun _ => rest) 0 (fun _ => price)

/-- Embedding a challenge after the sheet message preserves its exact price. -/
theorem withSheetsError_tail (s : Shape) (price : ChallengeNode oracleRoles rest → ENNReal)
    (node : ChallengeNode oracleRoles rest) :
    withSheetsError s price ⟨.inr ⟨⟨⟩, node.val⟩, node.property⟩ = price node := rfl

variable [Choreo.HasUniformChallenges rest] (remaining : Remaining s rest)
    (price : ChallengeNode oracleRoles rest → ENNReal)
    (sound : (Choreo.oracleVerifier remaining).rbrSoundness
      {input | identitiesRelation input.1 input.2.2} Set.univ price)

include sound in
private theorem extractSheets :
    ∃ state : (Choreo.oracleVerifier (withSheets remaining)).KnowledgeStateFunction
        (fun input sheets => identitiesRelation input.1 sheets) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (withSheetsSpec s rest)⟩
        (withSheetsError s price) ∧
      ∀ input tr, state.extractAlong input tr () = some tr.1 := by
  let first := OracleProtocolSpec.oracle s.Sheets (sheetInterface s) OracleProtocolSpec.done
  let tail := fun _ : Path first => rest
  have draw : Choreo.uniformDraw (withSheetsSpec s rest) =
      combineDraw oracleRoles first tail (Choreo.uniformDraw first)
        (fun _ => Choreo.uniformDraw rest) :=
    Choreo.uniformDraw_append first tail
  rw [draw]
  exact Choreo.attachWitness_bind_extractAlong (In := .empty) (I := sheetInterface s)
    remaining (fun _ _ _ identities => identities) _ sound

include sound in
/-- Conditional knowledge extraction for the indexed public verifier. The remaining
script must already establish the sheet obligations at its own uniform draws and
prices. The equation reads only the first message, including on rejection, where
the returned length need not witness a run. -/
theorem extract_run :
    ∃ state : (Choreo.oracleVerifier (withSheets remaining)).KnowledgeStateFunction
        (fun input steps => HaltingSailRun input.1 steps) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (withSheetsSpec s rest)⟩
        (withSheetsError s price) ∧
      ∀ input tr, state.extractAlong input tr () =
        some (stepsOfSheets input.1.frame input.1.source (selectedRows input.1) tr.1) := by
  obtain ⟨state, bounded, extracted⟩ := extractSheets remaining price sound
  let decode := fun (input : Instance s × OracleBundle.empty.Data) (sheets : s.Sheets) =>
    stepsOfSheets input.1.frame input.1.source (selectedRows input.1) sheets
  have halts : ∀ (input : Instance s × OracleBundle.empty.Data) steps,
      (∃ sheets, identitiesRelation input.1 sheets ∧ decode input sheets = steps) →
        HaltingSailRun input.1 steps := by
    rintro input _ ⟨sheets, identities, rfl⟩
    exact replay_of_identities input.1 sheets identities
  let accepts := fun input tr (_ : Unit) =>
    (Choreo.oracleVerifier (withSheets remaining)).validAcceptance input tr {_out | True}
  let mapped := state.comap id (WitIn' := fun _ => ℕ) decode (fun _ _ w => w)
    (W' := fun _ _ => Unit) (validOutput' := accepts) (fun _ _ _ accepted => accepted)
  refine ⟨mapped.weakenInput halts,
    fun input => (bounded input).comap.weakenInput, fun input tr => ?_⟩
  refine (mapped.extractAlong_weakenInput halts input tr ()).trans ?_
  refine (state.extractAlong_comap (f := id) (WitIn' := fun _ => ℕ) (inputMap := decode)
    (W' := fun _ _ => Unit) (outputMap := fun _ _ w => w) (validOutput' := accepts)
    (fun _ _ _ accepted => accepted) input tr ()).trans ?_
  exact congrArg (Option.map (decode input)) (extracted input tr)

end BinaryJoltQed.Piop.Composition.Epoch1.SheetExtraction
