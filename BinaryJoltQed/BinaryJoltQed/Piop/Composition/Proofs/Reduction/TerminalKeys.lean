import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Terms
import BinaryJoltQed.Piop.Straddle.Proofs.Link

/-!
# Terminal agreement for the crossing key members

Each occupied family contributes a weight at the cycle point. Its key terminal
uses that weight and the shared code and address. The two coefficients leave
the native destination and increment columns out of the terminal.

* `attachKeys_terminal` extends a batch with either or both keys, or neither.
* `CycleSource.checkedBatch_terminal` reduces the checked terminal to the native
  terminals and, when the join is present, its providers' source values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Integer.Bridge.AdapterProofs CPoly
open private initial_table table_value forall_append from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private Straddle.linkTerm_at_point Straddle.evaluate_link_eq from
  BinaryJoltQed.Piop.Straddle.Proofs.Link

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {a : Admitted} {oracles : ConfiguredOracles a}

/-- An index into the family vector ensures the shared cells are present,
including when the store occupies the first and only position.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
private theorem key_terminal {B : OracleBundle} {S : Type} {load store : Bool}
    (links : KeyLinks a B S load store) (s : S) (point : Fin a.logT → F128)
    (data : B.Data) (i : Fin (straddleFamilies load store).length) :
    links.terminal s (links.openingAt s point data) i =
      ((links.member s i).poly (FixedCycleCoordinates.initial a) data).eval point := by
  have present : (load || store) = true := by
    cases load <;> cases store
    · exact Fin.elim0 i
    all_goals rfl
  let family := (straddleFamilies load store).get i
  let coeff := links.coefficients s i
  let atPoint := fun col => Straddle.tableValue (links.toStraddleLinks.tables s i data col) point
  let values : Straddle.LinkOpenings :=
    ⟨atPoint .code, atPoint .address, atPoint .weight, atPoint .rdPre, atPoint .inc⟩
  dsimp only [KeyLinks.member, StraddleLinks.member, Straddle.linkSummand, Straddle.linkResidual,
    Straddle.restricted, FixedCycleCoordinates.initial]
  rw [CMvPolynomial.eval_mul, initial_table, initial_table, ← table_value, ← table_value,
    Straddle.linkTerm_at_point]
  dsimp only [KeyLinks.terminal, KeyLinks.openingAt, StraddleOpening.shared,
    StraddleLinks.openingAt]
  rw [dite_eq_left present]
  exact (Straddle.evaluateLink_toLink family coeff values.weight values).symm.trans
    (Straddle.evaluate_link_eq family coeff.toLink values)

/-- Appending the key links preserves terminal agreement for every true output.
The appended opening comes from the output predicate at this statement and point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem attachKeys_terminal {S : Type} {phase : Option LinkPhase} {load store : Bool}
    (base : NativeBatch a oracles S phase)
    (links : KeyLinks a oracles.bundle (LinkedStatement S phase) load store)
    (terminal : base.toMemberBatch.TerminalAgrees) :
    (attachKeyLinks base links).toMemberBatch.TerminalAgrees := by
  intro linked point opening data valid
  obtain ⟨native, keys⟩ := valid
  let P (value : F128) (member : CycleMember a oracles.bundle) :=
    value = (member.poly (FixedCycleCoordinates.initial a) data).eval point
  change ∀ i, P (Fin.append (base.terminal linked point opening.1)
      (links.terminal linked opening.2) i)
    (Fin.append (base.member linked) (links.member linked) i)
  apply (forall_append P _ _ _ _).mpr
  refine ⟨terminal linked point opening.1 data native, ?_⟩
  change opening.2 = links.openingAt linked point data at keys
  rw [keys]
  exact key_terminal links linked point data

/-- The joined branch reads true provider sources through the native opening.
The port-only branch uses just the two base output claims. -/
theorem keyBatch_terminal (host : JoinHost a oracles) (links : CycleKeys host)
    (contract : host.native.OutputContract) (base : host.portPair.TerminalAgrees)
    (sources : host.registered.joins = true → host.SourcesAgree) :
    (keyBatch host links).batch.toMemberBatch.TerminalAgrees := by
  unfold keyBatch
  split
  · rename_i joins
    exact attachKeys_terminal host.gatherBatch links
      (host.gatherBatch_terminalAgrees contract base (sources joins))
  · apply attachKeys_terminal host.portBatch links
    intro linked point opening data valid
    obtain ⟨_, _, native, ports⟩ := valid
    exact base linked point opening data ⟨native, ports⟩

namespace CycleSource

variable {host : JoinHost a oracles} {view : Reduce.Cycles.TableView a oracles.bundle}
    {p : Placement view}

/-- The selected family layout has no flag or class links. Its crossing
members are attached separately, so the native terminals suffice here. -/
theorem portPair_terminal (source : CycleSource host p)
    (native : host.native.batch.toMemberBatch.TerminalAgrees) :
    host.portPair.TerminalAgrees := by
  have empty : host.ports.count = 0 := by
    rw [host.ports.count_eq, portFlagsOf, portClassesOf, source.families,
      cycleFamilies_phase, keyPhase, Join.CrossingLinks.phase]
    split <;> rfl
  intro linked point opening data valid
  obtain ⟨routers, _⟩ := valid
  let P (value : F128) (member : CycleMember a oracles.bundle) :=
    value = (member.poly (FixedCycleCoordinates.initial a) data).eval point
  refine (forall_append P (host.native.batch.terminal linked point opening.1)
    (host.portLinks.terminal linked point opening.1 opening.2)
    (host.native.batch.member linked) (host.ports.member linked)).mpr ?_
  exact ⟨native linked point opening.1 data routers, fun i => Fin.elim0 (Fin.cast empty i)⟩

/-- The checked batch uses the source's own point contract and key links.
Only a registered join needs the additional source agreement. -/
theorem checkedBatch_terminal (source : CycleSource host p)
    (native : host.native.batch.toMemberBatch.TerminalAgrees)
    (sources : host.registered.joins = true → host.SourcesAgree) :
    (source.checkedBatch.batch.withHosted a none).TerminalAgrees :=
  keyBatch_terminal host source.links source.contract (source.portPair_terminal native) sources

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
