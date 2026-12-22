import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Defs.Schedule
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PackedInput
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WireShape

/-!
# A common wire for the reserved integer reader

The registration fixes the arithmetic plan and the live counts fix its sparse
layout. The original sheets, pointer and program remain local to each reader.
Only the message and challenge types are transported across readers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CommonSchedule

open Interactive Interaction PFunctor Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Integer.Records (MLayout SparsePlan arithmeticPlan sparseDrawProtocolSpec)
open Integer.Bridge (coverageProtocolSpec)
open Reduce.Ports.Epoch1 (portProtocolSpec)
open Commitment (reader)
open PackedInput (Input)
open CrossingRegistration
open CrossingRegistration.IntegerHost
open private TailShape.sameAddress from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailShape
open private CrossingRegistration.IntegerHost.planned CrossingRegistration.IntegerHost.integerMoves
  CrossingRegistration.IntegerHost.bytecodeMoves CrossingRegistration.IntegerHost.finishMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
open private CrossingRegistration.IntegerHost.joinedCore from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger
open private CrossingRegistration.postMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {s : Shape} {i j : Instance s} {π π' : ℕ → ℕ}

theorem samePlan (k : Input i π) (l : Input j π') : k.a.plan = l.a.plan :=
  Option.some.inj (k.plan.symm.trans l.plan)

theorem sameReservation (k : Input i π) (l : Input j π') : k.u.integer = l.u.integer :=
  Option.some.inj (k.reservation.symm.trans l.reservation)

/-- Both vectors project the records alone, so the PC in the header is immaterial. -/
theorem recovered (k : Input i π) :
    arithmeticPlan s.integerCapacity (s.header 0).integerCount k.a.plan =
      some (k.u.sparse k.a.levels) := by
  have h := k.a.recovered
  rw [k.frame] at h
  exact h

/-- Recovery identifies the dependent exponent schedule and root capacity as well
as the bound layout, including when all reserved classes are idle. -/
theorem sameSparse (k : Input i π) (l : Input j π') :
    k.u.sparse k.a.levels = l.u.sparse l.a.levels := by
  have h := recovered k
  rw [samePlan k l] at h
  exact Option.some.inj (h.symm.trans (recovered l))

private def frontSpec (p : Spec.BitzPlan) (sp : SparsePlan)
    (bound : sp.layout.ResidualBounded) : OracleProtocolSpec :=
  (frontMoves p sp bound (if sp.schedule.nonterminalCount = 0 then false else true)).spec

/-- The prime source selects the first block. Only a multilevel schedule adds
the payload before the exponent challenges.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
private theorem selectedSpec (u : FrontPacking) (v : u.ReaderValid) (a : u.Arithmetic) :
    (SparseReport.selected u v a).moves.spec =
      frontSpec a.plan (u.sparse a.levels) u.layout.bounded := by
  change _ = (frontMoves a.plan (u.sparse a.levels) u.layout.bounded
    (if a.levels.nonterminalCount = 0 then false else true)).spec
  by_cases one : a.levels.nonterminalCount = 0
  · simp only [SparseReport.selected, dite_eq_left one, ite_eq_left one,
      frontMoves, modularMoves]
    cases a.plan.prime <;> rfl
  · simp only [SparseReport.selected, dite_eq_right one, ite_eq_right one,
      frontMoves, modularMoves]
    cases a.plan.prime <;> rfl

private theorem frontCongr {p q : Spec.BitzPlan} {x y : SparsePlan}
    (hp : p = q) (hs : x = y) (h : x.layout.ResidualBounded) (g : y.layout.ResidualBounded) :
    frontSpec p x h = frontSpec q y g := by
  subst q y
  rfl

theorem sameFront (k : Input i π) (l : Input j π') :
    (SparseReport.selected k.u k.v k.a).moves.spec =
      (SparseReport.selected l.u l.v l.a).moves.spec :=
  (selectedSpec k.u k.v k.a).trans
    ((frontCongr (samePlan k l) (sameSparse k l) k.u.layout.bounded l.u.layout.bounded).trans
      (selectedSpec l.u l.v l.a).symm)

private theorem sameBytecode (i j : Instance s) (records : RecordWindows) :
    CrossingRegistration.IntegerHost.bytecodeMoves (reader i).admitted i.frame
        s.configuration.adv records.member =
      CrossingRegistration.IntegerHost.bytecodeMoves (reader j).admitted j.frame
        s.configuration.adv records.member := by
  let n := 17 + (s.configuration.adv.toNat + (bytecodeOccupancy i.frame).straddle.toNat)
  exact congrArg (fun a : Hosted.NativeShape =>
    Moves.batch (OracleProtocolSpec.challenge (Fin n → F128)
      (FreeM.append (portProtocolSpec (.ofPlaced i.frame) a [records.member])
        fun _ => OracleProtocolSpec.done))) (TailShape.sameAddress i j)

/-- Keep the record preparation and membership tensor, the bridge column
selected by the reads, and the auxiliary opening selected by the level count. -/
private theorem sameInteger (i j : Instance s) (p : Spec.IntegerPlacement)
    (layout : MLayout) (levels : ℕ) :
    CrossingRegistration.IntegerHost.integerMoves (reader i).admitted i.frame
        p layout levels =
      CrossingRegistration.IntegerHost.integerMoves (reader j).admitted j.frame
        p layout levels := by
  let records := CrossingRegistration.IntegerHost.planned i.frame p layout
  let plan := (Epoch1.readPlan (portGeometry i.frame)).toPortPlan
  let aux := if levels = 0 then false else true
  have time := (reader i).time.symm.trans (reader j).time
  have ram := (reader i).ram.symm.trans (reader j).ram
  have finish := congrArg (fun w : NativeWindows =>
    CrossingRegistration.IntegerHost.finishMoves { w with advice := s.configuration.adv }
      i.frame records aux)
    (TailShape.sameWindows i j)
  exact congrArg (Moves.followedBy records.preparation) (congrArg₂ Moves.followedBy
    (congrArg₂ (fun k t => Moves.batch (Memory.Read.configuredProtocolSpec plan k t)) ram time)
    (congrArg₂ Moves.followedBy
      (congrArg (fun t => Moves.batch (Memory.Value.valueEvaluationProtocolSpec t
        (Memory.Read.writerCount plan))) time)
      (congrArg₂ Moves.followedBy (sameBytecode i j records) finish)))

private def chain (x y : OracleProtocolSpec) : OracleProtocolSpec :=
  FreeM.append x (fun _ => y)

private def cycles (w : RecordWindows) (t : ℕ) (fs : Router.Cycles.Join.Families) : Moves :=
  (CrossingRegistration.IntegerHost.joinedCore t fs 5
    (w.sources + w.reads + fs.crossingCount)).followedBy
    ((CrossingRegistration.postMoves fs).followedBy .done)

/-- Coverage precedes the exchange. Its successful branches share the cycle and
memory suffix, while a stopped branch retains its original endpoint. -/
theorem samePlanned (i j : Instance s) (p : Spec.IntegerPlacement)
    (layout : MLayout) (levels : ℕ) :
    (ReboundCoverage.plannedMoves (reader i).admitted i.frame p layout levels).spec =
      (ReboundCoverage.plannedMoves (reader j).admitted j.frame p layout levels).spec := by
  let w := CrossingRegistration.IntegerHost.planned i.frame p layout
  let tail := fun r : Instance s =>
    (cycles w (reader r).admitted.logT (families r.frame)).followedBy
      (CrossingRegistration.IntegerHost.integerMoves (reader r).admitted r.frame p layout levels)
  have eq : tail i = tail j := congrArg₂ Moves.followedBy
    (congrArg₂ (cycles w) ((reader i).time.symm.trans (reader j).time)
      (TailShape.sameGeometry i j).2.2.1)
    (sameInteger i j p layout levels)
  exact congrArg (chain (coverageProtocolSpec w.logRecords w.endpoints))
    ((congrArg (fun m : Moves => GroupedSlots.wire i.frame m.spec) eq).trans
      (WireShape.sameExchange i j (tail j).spec))

private theorem after_eq (k : Input i π) :
    (ReboundCoverage.moves k.host.setup).spec =
      (ReboundCoverage.plannedMoves (reader i).admitted i.frame k.u.integer
        (k.u.sparse k.a.levels).layout (k.u.sparse k.a.levels).schedule.nonterminalCount).spec :=
  congrArg₂ (fun a f => (ReboundCoverage.plannedMoves a f k.u.integer
    (k.u.sparse k.a.levels).layout (k.u.sparse k.a.levels).schedule.nonterminalCount).spec)
    k.selected.admitted k.selected.frame

private theorem sameAfter (k : Input i π) (l : Input j π') :
    (ReboundCoverage.moves k.host.setup).spec = (ReboundCoverage.moves l.host.setup).spec := by
  rewrite [after_eq k, after_eq l, sameReservation k l, sameSparse k l]
  exact samePlanned i j _ _ _

/-- The two readers may have different programs, final PCs and supplied M pointers.
This equality concerns the wire alone. -/
theorem sameSpec (k : Input i π) (l : Input j π') :
    (SparseReport.moves k.host).spec = (SparseReport.moves l.host).spec := by
  have time : k.host.bridge.logT = l.host.bridge.logT :=
    (congrArg Verifier.Admitted.logT k.selected.admitted).trans
      (((TailShape.readerDimensions i).1.trans (TailShape.readerDimensions j).1.symm).trans
        (congrArg Verifier.Admitted.logT l.selected.admitted).symm)
  have sparse := sameSparse k l
  exact congrArg₂ chain (sameFront k l)
    (congrArg₂ chain
      (congrArg (fun sp : SparsePlan => sparseDrawProtocolSpec sp.shape.drawCount) sparse)
      (congrArg₂ chain
        (congrArg₂ (fun t (sp : SparsePlan) =>
          (CoverageJoin.outerMoves t (sparseWindows sp.shape)).spec) time sparse)
        (sameAfter k l)))

private def representative (on : s.placement.integer ≠ none) (i : Instance s) :
    Input i (fun _ => 0) :=
  PackedInput.input i (Nat.pos_of_ne_zero fun h => on (i.placed.integer_none_iff.mpr h))
    (fun _ => 0)

open Classical in
/-- Choose dimensions and uniform samplers together. A shape with no instance
has no local reader and needs no draws. -/
private def reservedMoves (s : Shape) (on : s.placement.integer ≠ none) : Moves :=
  if h : Nonempty (Instance s) then
    SparseReport.moves (representative on (Classical.choice h)).host
  else .done

/-- The reserved continuation after the original sheet message. -/
def reservedSpec (s : Shape) (on : s.placement.integer ≠ none) : OracleProtocolSpec :=
  (reservedMoves s on).spec

@[reducible] instance reservedUniform (s : Shape) (on : s.placement.integer ≠ none) :
    Choreo.HasUniformChallenges (reservedSpec s on) :=
  ⟨(reservedMoves s on).uniform⟩

variable (on : s.placement.integer ≠ none)

theorem spec_eq (k : Input i π) :
    reservedSpec s on = (SparseReport.moves k.host).spec := by
  have h : Nonempty (Instance s) := ⟨i⟩
  rewrite [reservedSpec, reservedMoves, dite_eq_left h]
  exact sameSpec (representative on (Classical.choice h)) k

theorem spec_empty (h : ¬ Nonempty (Instance s)) :
    reservedSpec s on = OracleProtocolSpec.done := by
  rewrite [reservedSpec, reservedMoves, dite_eq_right h]
  rfl

/-- Interpret a public transcript at the actual input, including early stops. -/
def pull (k : Input i π) :
    OracleTranscript (reservedSpec s on) → OracleTranscript (SparseReport.moves k.host).spec :=
  GroupedSlots.pull (spec_eq on k)

/-- Give a local transcript the common public index. -/
def push (k : Input i π) :
    OracleTranscript (SparseReport.moves k.host).spec → OracleTranscript (reservedSpec s on) :=
  GroupedSlots.pull (spec_eq on k).symm

private theorem pull_cancel {p q : OracleProtocolSpec} (h : p = q) (tr : OracleTranscript p) :
    GroupedSlots.pull h.symm (GroupedSlots.pull h tr) = tr := by
  cases h
  rfl

theorem push_pull (k : Input i π) (tr : OracleTranscript (reservedSpec s on)) :
    push on k (pull on k tr) = tr :=
  pull_cancel (spec_eq on k) tr

theorem pull_push (k : Input i π) (tr : OracleTranscript (SparseReport.moves k.host).spec) :
    pull on k (push on k tr) = tr :=
  pull_cancel (spec_eq on k).symm tr

variable {B D : OracleBundle} {Y : Type}

/-- Transport the supplied script without changing its input or output bundle. -/
def align (k : Input i π) (script : Script B D Y (SparseReport.moves k.host).spec) :
    Script B D Y (reservedSpec s on) :=
  GroupedSlots.align (spec_eq on k) script

/-- The same local script receives the pulled transcript and the original datum. -/
theorem align_eval (k : Input i π) (script : Script B D Y (SparseReport.moves k.host).spec)
    (d : B.Data) (tr : OracleTranscript (reservedSpec s on)) :
    (align on k script).eval d tr = script.eval d (pull on k tr) :=
  GroupedSlots.align_eval (spec_eq on k) script d tr

end BinaryJoltQed.Piop.Composition.Epoch1.CommonSchedule
