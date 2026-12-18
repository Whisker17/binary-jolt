import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Openings
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Router
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured

/-!
# Memory soundness from the suffix checks

The value and read batches propagate the parameter identities and one-hot residuals
backwards through the sampled address. A failed address check has a nonzero polynomial
of individual degree two, so the same cubic rounds also rule it out.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol EvalContext Reduce.Ports Reduce.Cycles Memory Verifier.Transcript
open MvPolynomial
open private value_points from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private sliceVanishes sliceVanishes_nil sliceVanishes_card_le sliceVanishes_append
  sliceVanishes_full from BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors

variable {s : Spec.Shape} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {g : PortGeometry} {placement : PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}
  {claims : MemoryClaims native placement} {d : B.Data} {bits : BitTable a}
  {router : RouterClaims a g} {trace : B.Data → BitTable a}

private theorem carry_and {P Q : List F128 → Prop} (p : Read.CarriesThroughRounds P)
    (q : Read.CarriesThroughRounds Q) : Read.CarriesThroughRounds (fun l => P l ∧ Q l) := by
  refine ⟨fun l h t => ⟨p.keep l h.1 t, q.keep l h.2 t⟩, ?_⟩
  intro l bad
  by_cases h : P l
  · exact (Set.ncard_le_ncard (s := {r | P (l ++ [r]) ∧ Q (l ++ [r])})
      (t := {r | Q (l ++ [r])}) (fun _ hx => hx.2)).trans (q.bound _ fun k => bad ⟨h,k⟩)
  exact (Set.ncard_le_ncard (s := {r | P (l ++ [r]) ∧ Q (l ++ [r])})
    (t := {r | P (l ++ [r])}) (fun _ hx => hx.1)).trans (p.bound _ h)

private theorem carry_fixed (P : Prop) : Read.CarriesThroughRounds (fun _ => P) :=
  ⟨fun _ h _ => h, fun _ h => by simp [h]⟩

private def AddressCarry (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (d : B.Data) (l : List F128) : Prop :=
  ∀ f : MvPolynomial (Fin (readConfig n).logKRam) F128, (∀ i, f.degreeOf i ≤ 2) →
    (∀ m : MemoryClaims n p, (m.ports,d) ∈ parameterInputLanguage g (pointerReads g)
      (O := B) p.tables → eval m.reads.aRam f = 0) → sliceVanishes f 0 l

private theorem carry_address (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (d : B.Data) : Read.CarriesThroughRounds (AddressCarry n p d) := by
  constructor
  · exact fun l h r f deg all => sliceVanishes_append _ _ _ (h f deg all) r
  · intro l bad
    unfold AddressCarry at bad
    push Not at bad
    obtain ⟨f, deg, all, ne⟩ := bad
    have sub : {r | AddressCarry n p d (l ++ [r])} ⊆ {r | sliceVanishes f 0 (l ++ [r])} :=
      fun _ h => h f deg all
    exact (Set.ncard_le_ncard sub).trans ((sliceVanishes_card_le _ _ _ deg ne).trans (by decide))

private theorem end_address (m : MemoryClaims native placement)
    (params : (m.ports,d) ∈ parameterInputLanguage g (pointerReads g) (O := B) placement.tables) :
    AddressCarry native placement d (List.ofFn (Fin.append m.reads.aRam m.reads.r₄)) := by
  intro f _ all
  rw [List.ofFn_fin_append, sliceVanishes_full _ _ _ m.reads.aRam
    (fun i => by simp; omega) (fun i => by
      simp [List.getD_eq_getElem?_getD, List.getElem?_append_left, i.isLt])]
  exact all m params

def LastReports (occ : Bytecode.Occupancy) (m : MemoryClaims native placement) (d : B.Data)
    (b : BitTable a) :=
  (m.bytecode occ, b) ∈ Bytecode.configuredInputLanguage a native occ ∧
  (m.ports,d) ∈ parameterInputLanguage g (pointerReads g) (O := B) placement.tables ∧
  ∃ (out : Bytecode.ConfiguredOutput a native occ), ∃ bridge integer ports opening,
    Reduced m out bridge integer ports opening d

private def Retained (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v) (b : BitTable a)
    (d : B.Data) (r : RouterClaims a g) (P : Prop) :=
  OtherOpenings n b r ∧ (∃ m : MemoryClaims n p, m.router = r ∧
    m.reads.p = (fun i => r.slot (Fin.castLE (by decide) i)) ∧
    (m.ports,d) ∈ parameterInputLanguage g (pointerReads g) (O := B) p.tables) ∧ P

private def Carried (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v) (b : BitTable a)
    (d : B.Data) (r : RouterClaims a g) (P : Prop) (l : List F128) :=
  Retained n p b d r P ∧ MirrorCarry b r.slot r.cycle l ∧ AddressCarry n p d l

private theorem value_output (same : (valueTables native placement).trace d = fieldTable bits)
    (m : MemoryClaims native placement)
    (point : m.reads.p = (fun i => m.router.slot (Fin.castLE (by decide) i)))
    (bc : Bytecode.ConfiguredClaimsHold a native occ (m.bytecode occ) bits)
    {out : Bytecode.ConfiguredOutput a native occ}
    (canonical : CanonicalClaimsHold (m.nativeInput out) (fieldTable bits))
    (port : m.value.portValues = Value.portValuesAt (valueTables native placement)
      m.reads.aRam m.reads.p m.value.r₅ d) :
    (Value.pendingOutput (valueView native placement m.router) (m.reads, m.value), d) ∈
      Value.outputLanguage (valueTables native placement) := by
  rw [point] at port
  constructor <;> dsimp only [Value.pendingOutput] <;>
    rw [(value_points native placement m.router m.reads).1]
  · exact value_native same bc canonical
  · exact port


section
variable (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (b : B.Data → BitTable a) (r : RouterClaims a g) (o : Bytecode.Occupancy)
    (data : B.Data) (P : Prop) (rest : MemoryClaims n p → Batches B)
    (rows : (fun j => sheetZero (v.traceRow data j)) = fieldTable (b data))
    (same : (valueTables n p).trace data = fieldTable (b data))
    (missing : o.advice = false → r.advice = 0) (occupied : r.cells.isSome = o.straddle)
    (tail : ∀ m : MemoryClaims n p, m.router = r →
      (rest m).Proves s data (LastReports o m data (b data) ∧ P))

include rows same missing occupied tail

set_option maxHeartbeats 600000 in
private theorem checked_value (ht : a.logT = s.logT)
    (y : Read.ConfiguredOutput (readConfig n) (memoryPlan g)) :
    let a := Read.ConfiguredOutput.native (memoryPlan g) y
    let z := MemoryClaims.portReport (config := readConfig n) (memoryPlan g) y
    a.p = (readSource n r).toInput.p →
    a.γp = Read.protectionCoefficient _ z.draws.2 →
    (Batches.applyBatch (Value.recordProtocol _ (valueView n p r)) a
      (PhaseMap.hosted .memoryValue 2) (fun out => rest ⟨r,y,out.2⟩)).Proves s data
      (Read.ProjectedOutput (readConfig n) b (readHooks n p) a z data ∧
        Carried n p (b data) data r P (List.ofFn (Fin.append a.aRam a.r₄))) := by
  intro a₀ z point protection
  let K := AddressValues n (b data) a₀ ∧
    Read.ComparisonsHonest (readHooks n p) data a₀.p _ z.draws.1 ∧
    z.endpoints = Read.portEndpoints (readConfig n) (readHooks n p) data a₀.p
      z.draws a₀.aRam a₀.r₄ ∧ Carried n p (b data) data r P (List.ofFn (Fin.append a₀.aRam a₀.r₄))
  refine (value_step ht n p r a₀ data K (fun val => rest ⟨r,y,val⟩) ?_).mono ?_
  · intro val
    let m : MemoryClaims n p := ⟨r,y,val⟩
    refine (tail m rfl).mono ?_
    rintro ⟨⟨bc, params, out, bridge, integer, ports, opening, red⟩, extra⟩
    have facts := ((Bytecode.configured_identity_iff_openings a n o (m.bytecode o) (b data)
      bc.1).mp bc.2.1).1
    have canonical := red.canonical
    rw [rows] at canonical
    obtain ⟨compared, ends, port⟩ := StraddlePlacement.port_endpoints n p m data params
    exact ⟨value_output same m point facts canonical port, read_addresses facts canonical,
      compared, ends, ⟨red.other rows missing occupied facts, ⟨m,rfl,point,params⟩, extra⟩,
      red.mirror_final rows bc, end_address m params⟩
  · rintro ⟨values, addresses, compared, ends, carried⟩
    exact ⟨⟨read_values same r a₀ point addresses values, protection, compared, ends⟩, carried⟩

theorem checked_memory (ht : a.logT = s.logT) (ha : (readConfig n).logKRam = s.logKRam.toNat)
    (geo : g = headerPorts s) {records : List Rv64i.StraddleRecord}
    (hist : History n p (b data) records data) :
    (memory n p b r rest).Proves s data
      (MemoryFacts n p (b data) records data r ∧ RouterMirrors (b data) r.slot r.cycle ∧
        P ∧ ¬ LinkProof.AddressFailure n p data) := by
  let M := Carried n p (b data) data r P
  have carry : Read.CarriesThroughRounds M :=
    carry_and (carry_fixed _) (carry_and (mirror_carry _ _ _) (carry_address n p data))
  refine (read_step B (readConfig n) b (memoryPlan g) (readHooks n p) data (readSource n r)
    ha ht (congrArg memoryPlan geo) M carry
    (fun y => Batches.applyBatch (Value.recordProtocol _ (valueView n p r))
      (Read.ConfiguredOutput.native (memoryPlan g) y)
      (PhaseMap.hosted .memoryValue 2) fun out => rest ⟨r,y,out.2⟩)
    (checked_value n p b r o data P rest rows same missing occupied tail ht)).mono ?_
  rintro ⟨checks, corr⟩
  obtain ⟨⟨other, params, extra⟩, mirrors, address⟩ := checks.2.1
  refine ⟨memory_facts hist other params checks corr, mirror_initial mirrors, extra, ?_⟩
  rintro ⟨poly, ne, deg, all⟩
  exact ne ((sliceVanishes_nil _ _ deg).mp (address poly deg all))

end

end BinaryJoltQed.Piop.Composition.Configured
