import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PackedReads

/-!
# Honest crossing responses with a route fixed by the records

The frame assigns a class and an index within that class to each live rank.
The prover takes the cycle of that entry in the ordered record list.
This fixes the route before the sheet reads and point draws.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp Verifier Verifier.Transcript Router.Cycles
open BinaryJoltQed.Rv64i (StraddleRecord Program Window State)
open BinaryJoltQed.Constraints.Run (MRecord IntegerEncoder HonestPremises HonestEncoding
  RecordsRepresentable)
open Straddle (Family familyRecords)
open Router.Slots.Virtual (RoutedGather)
open private readBoth from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private routed_message from BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections

variable {admitted : Admitted} {bundle : OracleBundle}
    {view : Reduce.Cycles.TableView admitted bundle}

/-- One private route works for every packing of this execution and every
draw. The earlier gathers retain their residuals. Each reserved family adds
two zeros even if idle, and a family with no capacity adds nothing.
The support implication preserves the continuation's outcome and check flag.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records`,
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem record_route (p : Placement view) (rs : List StraddleRecord)
    (counts : ∀ f, Straddle.CountsMatch f (p.frame.census f) (familyRecords f rs))
    (prog : Memory.Bytecode.NativeConfiguration admitted)
    {program : Program} {window : Window (2 ^ admitted.logKRam)} {panic : Bool}
    {final : State (2 ^ admitted.logKRam)} {encode : IntegerEncoder}
    {native : Fin (2 ^ admitted.logT) → Fin 256 → Bool} {ms : List MRecord}
    (lines : prog.configuration.ZicclsmLines)
    (prem : HonestPremises (logT := admitted.logT) prog.configuration admitted.widths
      prog.pub program window panic final)
    (enc : HonestEncoding prog.configuration encode admitted.widths prog.pub program window
      (Run.initialState prog.pub) (2 ^ admitted.logT) native rs ms) :
    let route := fun (f : Family) (g : ℕ) => (p.frame.honestRow f rs g).cycle
    let src := Placed.fixed p prog route
    (∀ (f : Family) (g : ℕ) (h : Fin f.flagCount) (j : ℕ),
      (p.frame.census f).unrank g = some (h, j) →
      ∃ r : StraddleRecord, (Straddle.classRecords f h (familyRecords f rs))[j]? = some r ∧
        route f g = r.cycle) ∧
    ∀ data : bundle.Data, p.witness data = p.frame.placeRecords
      (fun j => native (Fin.cast (congrArg (2 ^ ·) p.trace) j)) rs ms →
      (∀ f, ∀ g < (p.frame.census f).live,
        route f g = ((Placed.table p data f).row g).cycle ∧ route f g < 2 ^ admitted.logT) ∧
      ∀ (first : Earlier p.frame bundle admitted.logT)
        (points : (f : Family) → Point p.frame f) (coeff : Family → Fin 3 → F128),
        let chosen := fun (f : Family) (sel : Selection p.frame f) =>
          ∀ x ∈ sel.sample.toList, x.point = points f ∧ x.coefficients = coeff f ∧
            x.message = honest p src f (points f) data ∧
            x.message = honest p (Placed.sources p prog data) f (points f) data ∧
            decode f x.message = some x.sent
        let residual := fun g : RoutedGather bundle => g.residual admitted.logT data
        let zeros := fun f : Family => if p.frame.ranks f != 0 then [(0 : F128), 0] else []
        ∃ xs : Selections p.frame, chosen .load xs.load ∧ chosen .store xs.store ∧
          (register first src xs).gathers.map residual =
            (first.provider.toList.flatMap Join.Provider.gathers).map residual ++
              (zeros .load ++ zeros .store) ∧
          ∀ {target : OracleBundle} {Y : Type} {spec : OracleProtocolSpec}
            (stop : Script bundle target Y OracleProtocolSpec.done)
            (next : Selections p.frame → Script bundle target Y spec) (rest : OracleTranscript spec),
            ∃ tr : OracleTranscript (bothSpec p.frame spec),
              readBoth p.frame spec tr = .ok (xs, rest) ∧
              (∀ publicSources : Sources bundle,
                (both p publicSources stop next).eval data tr = (next xs).eval data rest) ∧
              ∀ ok r, ⟨rest, r⟩ ∈ support ((next xs).jointRunAux () data ok) →
                ⟨tr, r⟩ ∈ support ((both p src stop next).jointRunAux () data ok) := by
  intro route src
  constructor
  · intro f g h j tile
    obtain ⟨r, _, found, row⟩ := Straddle.honestRow_live (counts f) tile
    rw [Straddle.arrange, tile, Option.bind_some] at found
    exact ⟨r, found, congrArg Straddle.Projected.cycle row⟩
  intro data packed
  have rep : RecordsRepresentable (2 ^ p.frame.logT) (2 ^ p.frame.logKRam) rs ms := by
    rw [p.trace, p.ram]
    exact Constraints.Run.honest_records_representable prog.configuration encode admitted.widths
      prog.pub program window (Run.initialState prog.pub) final (2 ^ admitted.logT) native rs ms
      prem.runs enc
  have live (f : Family) (g : ℕ) (hg : g < (p.frame.census f).live) :
      route f g = ((Placed.table p data f).row g).cycle := by
    change (p.frame.honestRow f rs g).cycle = (p.frame.decodeRow (p.witness data) f g).cycle
    rw [packed, p.frame.decodeRow_live _ rs ms rep f hg]
  obtain ⟨inside, loads, stores, padding⟩ := packed_reads p prog data lines prem enc packed counts
  constructor
  · intro f g hg
    refine ⟨live f g hg, ?_⟩
    rw [live f g hg]
    exact inside f g hg
  intro first points coeff chosen residual zeros
  obtain ⟨xs, load, store, _, fixed⟩ := honest_responses (p := p) (data := data) prog
    first points coeff inside loads stores padding
  have selected (f : Family) (sel : Selection p.frame f)
      (picked : ∀ x ∈ sel.sample.toList, x.point = points f ∧ x.coefficients = coeff f ∧
        x.message = honest p (Placed.sources p prog data) f (points f) data) :
      chosen f sel := by
    intro x hx
    obtain ⟨point, coefficients, msg⟩ := picked x hx
    have same := routed_message (family := f) p prog data route (live f) (points f)
    exact ⟨point, coefficients, msg.trans same.symm, msg, x.checked⟩
  exact ⟨xs, selected .load xs.load load, selected .store xs.store store, fixed route live⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
