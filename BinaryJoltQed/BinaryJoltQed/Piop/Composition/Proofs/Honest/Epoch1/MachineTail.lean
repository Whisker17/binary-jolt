import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineRows
import BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
import BinaryJoltQed.Protocol.Routes.Correct.Sources

/-!
# From the committed machine rows to the epoch-1 memory read

Without crossing reservations the read plan has no accessors or writers. Native
stores still contribute to the strict prefix and the final RAM. Protection and
output checks hold separately for each word, before either address is sampled.

The actual cycle result determines the slot point, cycle point, hooks and four
claims. For arbitrary results, membership in the configured input language is
equivalent to agreement with the four corresponding native openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MachineTail

open Interactive Verifier Verifier.Transcript Protocol
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle Committed)
open CrossingRegistration
open Memory.Read
open Constraints.Run.Epoch1 (CrossingRow scanRam scanRead scanFinal)
open Protocol.Tables (bitHom wordBit)
open private read_residuals from BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
open private low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns

variable {a : Admitted} {O : OracleBundle} {q : PortPlan}

/-- The field bit at a given position of a word assembled over the prime field. -/
private theorem word_bit (f : Fin 64 → ZMod 2) (z : Fin 64) :
    (bitHom (f z) : F128) = wordBit (wordOf f) z := by
  rw [wordBit, ← Tables.map_ofBool (bitHom : ZMod 2 →+* F128), Routes.ofBool_getLsbD_wordOf]

/-- The three fetched indicators name the decoded registers. Each selected
pre-state bit is also the bit of the corresponding word used by the lanes. -/
def RegisterWords (n : Memory.Bytecode.NativeConfiguration a) (B : BitTable a)
    (rs : List CrossingRow) : Prop :=
  let b := fieldTable B
  ∀ j, ∃ r₁ r₂ rd : Fin 32,
    let row := Constraints.Run.laneRow n.configuration B a.widths n.pub j
    let base := Constraints.Run.Epoch1.laneBase rs B a.widths n.pub j
    row.rs1 = BitVec.ofNat 8 r₁.val ∧ row.rs2 = BitVec.ofNat 8 r₂.val ∧
    row.rd = BitVec.ofNat 8 rd.val ∧
    (∀ u, Tables.rs1Ra a.widths b n.pub u j = if u = r₁ then 1 else 0) ∧
    (∀ u, Tables.rs2Ra a.widths b n.pub u j = if u = r₂ then 1 else 0) ∧
    (∀ u, Tables.rdWa a.widths b n.pub u j = if u = rd then 1 else 0) ∧
    ∀ z, Tables.rs1 a.widths b n.pub z j = Tables.regVal a.widths b n.pub r₁ z j ∧
      Tables.rs2 a.widths b n.pub z j = Tables.regVal a.widths b n.pub r₂ z j ∧
      Tables.rdPre a.widths b n.pub z j = Tables.regVal a.widths b n.pub rd z j ∧
      Tables.rs1 a.widths b n.pub z j = wordBit base.rs1Value z ∧
      Tables.rs2 a.widths b n.pub z j = wordBit base.rs2Value z ∧
      Tables.rdPre a.widths b n.pub z j = wordBit base.rdPreValue z

private theorem registers (n : Memory.Bytecode.NativeConfiguration a) (B : BitTable a)
    (rs : List CrossingRow) (reads : RegisterReads a.widths (fieldTable B) n.pub) :
    RegisterWords n B rs := by
  have mapped : fieldTable B = Tables.mapTable bitHom (boolTable B) :=
    Tables.embed_eq_mapTable B
  dsimp only [RegisterWords]
  intro j
  obtain ⟨r₁, r₂, rd, h₁, h₂, hd, pre⟩ := reads j
  have name := Protocol.laneRow_registers B a.widths n.pub j r₁ r₂ rd
  have names := name (fun u => by
    apply (bitHom : ZMod 2 →+* F128).injective
    rw [← Tables.rs1Ra_map, ← mapped, h₁, Tables.map_indicator]) (fun u => by
    apply (bitHom : ZMod 2 →+* F128).injective
    rw [← Tables.rs2Ra_map, ← mapped, h₂, Tables.map_indicator]) (fun u => by
    apply (bitHom : ZMod 2 →+* F128).injective
    rw [← Tables.rdWa_map, ← mapped, hd, Tables.map_indicator])
  refine ⟨r₁, r₂, rd, names.1, names.2.1, names.2.2, h₁, h₂, hd, fun z =>
    ⟨(pre z).1, (pre z).2.1, (pre z).2.2, ?_, ?_, ?_⟩⟩
  · rw [mapped, Tables.rs1_map]
    exact word_bit (fun i => Tables.rs1 a.widths (boolTable B) n.pub i j) z
  · rw [mapped, Tables.rs2_map]
    exact word_bit (fun i => Tables.rs2 a.widths (boolTable B) n.pub i j) z
  · rw [mapped, Tables.rdPre_map]
    exact word_bit (fun i => Tables.rdPre a.widths (boolTable B) n.pub i j) z

/-- Properties fixed before the read draws, including the strict prefix at
every address. The output equation uses the scan through the last cycle. -/
structure ReadFacts (n : Memory.Bytecode.NativeConfiguration a) (B : BitTable a)
    (rs : List CrossingRow) (hooks : PortHooks (readConfig n) O q) (d : O.Data) : Prop where
  hot : ∀ j, ∀ c ∈ Layout.constraintChunks a.widths, Tables.OneHot (B j) c.1 c.2
  registers : RegisterWords n B rs
  writes : ∀ k z j, portWrites (readConfig n) hooks d k z j = 0
  history : ∀ k z j, portRamVal (readConfig n) hooks B d k z j =
    wordBit (scanRam B a.widths rs n.pub j.val k) z
  finalRam : ∀ k z, portRamFinal (readConfig n) hooks B d k z =
    wordBit (scanFinal B a.widths rs n.pub k) z
  ram : portRamRead (readConfig n) hooks B d =
    Constraints.Run.Epoch1.ramRead a.widths (fieldTable B) rs n.pub
  selected : ∀ j, ∃ k : Fin (2 ^ a.logKRam), k.val = Layout.ramIndex a.widths (B j) ∧
    (∀ u, Tables.ramRa a.widths (fieldTable B) u j = if u = k then 1 else 0) ∧
    ∀ z, portRamRead (readConfig n) hooks B d z j = portRamVal (readConfig n) hooks B d k z j ∧
      portRamRead (readConfig n) hooks B d z j = wordBit (scanRead B a.widths rs n.pub j) z
  kept : ∀ k : Fin (2 ^ a.logKRam), ProtectedWord a.protectedWords k → ∀ z t, t ≤ 2 ^ a.logT →
    portRamAt (readConfig n) hooks B d k z t = wordBit (n.pub.initialRam k) z
  masked : ConfiguredOutputsAgree (readConfig n) hooks B d
  disjoint : PortReadsDisjoint (readConfig n) hooks B d
  folded : ∀ p memory, FoldedReadsHold (readConfig n) hooks B d p memory
  protectedWrites : ∀ p r k, combinedProtectionResidual (readConfig n) hooks B d p r k = 0
  outputs : ∀ p k, portOutputResidual (readConfig n) hooks B d p k = 0

/-- The scan includes the last store. Each word required by the public I/O
mask is the prescribed 64-bit word, even if no RAM read selected it. -/
theorem ReadFacts.output_word {n : Memory.Bytecode.NativeConfiguration a} {B : BitTable a}
    {rs : List CrossingRow} {hooks : PortHooks (readConfig n) O q} {d : O.Data}
    (facts : ReadFacts n B rs hooks d) (k : Fin (2 ^ a.logKRam)) (io : n.pub.ioMask k = true) :
    scanFinal B a.widths rs n.pub k = n.pub.valIo k := by
  apply Run.Sound.word_ext
  intro z
  have out := facts.masked k z
  have mask : (Tables.ioMask (readConfig n).widths (readConfig n).pub k : F128) = 1 := by
    change (Tables.ofBool (n.pub.ioMask k) : F128) = 1
    simp [io, Tables.ofBool]
  erw [mask, one_mul, facts.finalRam] at out
  have eq : (wordBit (scanFinal B a.widths rs n.pub k) z : F128) = wordBit (n.pub.valIo k) z :=
    CharTwo.add_eq_zero.mp out
  have inj : Function.Injective (Tables.ofBool : Bool → F128) := by
    intro x y same
    cases x <;> cases y <;> simp [Tables.ofBool] at same ⊢
  exact inj eq

private theorem empty_ports (c : ReadConfig) (hooks : PortHooks c O q)
    (B : ReadBits c) (d : O.Data) (empty : q = []) :
    (∀ k z j, portWrites c hooks d k z j = 0) ∧ PortReadsDisjoint c hooks B d ∧
    ∀ p memory, FoldedReadsHold c hooks B d p memory := by
  subst q
  refine ⟨?_, fun _ accessor => Fin.elim0 accessor, ?_⟩
  · intro k z j
    unfold portWrites
    exact Finset.sum_eq_zero fun writer _ => Fin.elim0 writer
  intro p memory
  exact (portReads_iff_carried c O [] hooks B d p memory).mpr
    ⟨fun accessor => Fin.elim0 accessor, fun target => Fin.elim0 target⟩

private theorem assemble (n : Memory.Bytecode.NativeConfiguration a) (B : BitTable a)
    (rs : List CrossingRow) (hooks : PortHooks (readConfig n) O q) (d : O.Data)
    (empty : q = []) (noneLive : rs = [])
    (hot : ∀ j, ∀ c ∈ Layout.constraintChunks a.widths, Tables.OneHot (B j) c.1 c.2)
    (reads : RegisterReads a.widths (fieldTable B) n.pub)
    (access : Constraints.Run.Epoch1.RamAccess a.widths (fieldTable B) rs n.pub)
    (keep : Constraints.Run.Epoch1.ProtectionHolds a.widths (fieldTable B) rs n.pub
      a.protectedWords)
    (out : Constraints.Run.Epoch1.OutputsAgree a.widths (fieldTable B) rs n.pub) :
    ReadFacts n B rs hooks d := by
  subst rs
  obtain ⟨writes, active, folded⟩ := empty_ports (readConfig n) hooks B d empty
  have inc (k : Fin (2 ^ (readConfig n).logKRam)) (z : Fin 64)
      (j : Fin (2 ^ (readConfig n).logT)) :
      portWrites (readConfig n) hooks d k z j =
        Constraints.Run.Epoch1.recordIncrement a.widths [] k z j := by
    exact writes k z j
  have stable : ∀ k z j, Tables.protectedMask (readConfig n).protectedWords k *
      portWrites (readConfig n) hooks d k z j = 0 := by
    intro k z j
    rw [writes, mul_zero]
  have outputs : ConfiguredOutputsAgree (readConfig n) hooks B d := by
    intro k z
    simp only [portRamFinal, inc]
    exact out k z
  have native : Protocol.RamAccess a.widths (fieldTable B) n.pub := by
    simpa only [Constraints.Run.Epoch1.RamAccess, Constraints.Run.Epoch1.ramRead,
      Constraints.Run.Epoch1.ramVal, Constraints.Run.Epoch1.recordIncrement, List.filter_nil,
      List.map_nil, List.sum_nil, mul_zero, Finset.sum_const_zero, add_zero,
      Protocol.RamAccess, Tables.ramRead] using access
  have preserve := (Run.protectedStoresKeep_iff a.protectedWords native).mp keep.1
  have zeros := read_residuals (readConfig n) hooks B d
  have mapped : readFieldTable B = Tables.mapTable bitHom (boolTable B) :=
    Tables.embed_eq_mapTable B
  have scan := Constraints.Run.Epoch1.scanAgreesWithHistory B a.widths n.pub [] hot
  have history : ∀ k z j, portRamVal (readConfig n) hooks B d k z j =
      wordBit (scanRam B a.widths [] n.pub j.val k) z := by
    intro k z j
    rw [← scan.1 k j]
    simp only [portRamVal, writes, mul_zero, Finset.sum_const_zero, add_zero,
      Constraints.Run.Epoch1.ramVal, Constraints.Run.Epoch1.recordIncrement,
      List.filter_nil, List.map_nil, List.sum_nil]
    erw [mapped, Tables.ramVal_map]
    exact word_bit (fun i => Tables.ramVal a.widths (boolTable B) n.pub k i j) z
  refine ⟨hot, registers n B [] reads, writes, history, ?_, ?_, ?_, ?_, outputs, active, folded,
    fun p r => (zeros p r keep.1 stable outputs).1,
    fun p => (zeros p 0 keep.1 stable outputs).2⟩
  · intro k z
    rw [← scan.2.2 k]
    simp only [portRamFinal, writes, Finset.sum_const_zero, add_zero,
      Constraints.Run.Epoch1.ramFinal, Constraints.Run.Epoch1.recordIncrement, List.filter_nil,
      List.map_nil, List.sum_nil]
    erw [mapped, Tables.ramFinal_map]
    exact word_bit (fun i => Tables.ramFinal a.widths (boolTable B) n.pub k i) z
  · funext z j
    simp only [portRamRead, portRamVal, inc]
    rfl
  · intro j
    obtain ⟨bound, sel⟩ := ramWordSelected_ramIndex (R := F128) a.widths B j
      (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
    let k : Fin (2 ^ a.logKRam) := ⟨_, bound⟩
    have pick (z : Fin 64) : portRamRead (readConfig n) hooks B d z j =
        portRamVal (readConfig n) hooks B d k z j := by
      change ∀ u, Tables.ramRa a.widths (readFieldTable B) u j = if u = k then 1 else 0 at sel
      change (∑ u, Tables.ramRa a.widths (readFieldTable B) u j *
        portRamVal (readConfig n) hooks B d u z j) = _
      simp only [sel, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
    refine ⟨k, rfl, sel, fun z => ⟨pick z, ?_⟩⟩
    erw [pick, history]
    simp only [scanRead, dite_eq_left bound, k]
  · intro k hk z t ht
    simp only [portRamAt, writes k z, mul_zero, Finset.sum_const_zero, add_zero]
    change Run.Sound.ramAt a.widths (fieldTable B) n.pub k z t = _
    induction t with
    | zero => exact Run.Sound.ramAt_zero _ _ _ _ _
    | succ t ih =>
      exact (preserve ⟨t, ht⟩ k hk z).trans (ih (Nat.le_of_succ_le ht))

/-- At this cut the configured predicates leave exactly the four native
read evaluations. No claims about a cycle transcript enter the reduction. -/
private theorem input_iff (n : Memory.Bytecode.NativeConfiguration a)
    (trace : O.Data → BitTable a) (rs : List CrossingRow)
    (hooks : PortHooks (readConfig n) O q) (d : O.Data)
    (facts : ReadFacts n (trace d) rs hooks d) (r : ReadInput (readConfig n))
    (target : Option F128) :
    (EpochReadChecked.configuredClaims (readConfig n) r target q, d) ∈
        configuredInputLanguage (readConfig n) O trace q hooks ↔
      r.rs1Value = twoPartValue r.p r.r₃ (Tables.rs1 a.widths (fieldTable (trace d)) n.pub) ∧
      r.rs2Value = twoPartValue r.p r.r₃ (Tables.rs2 a.widths (fieldTable (trace d)) n.pub) ∧
      r.rdPreValue = twoPartValue r.p r.r₃ (Tables.rdPre a.widths (fieldTable (trace d)) n.pub) ∧
      r.ramReadValue = twoPartValue r.p r.r₃
        (Constraints.Run.Epoch1.ramRead a.widths (fieldTable (trace d)) rs n.pub) := by
  let m := EpochReadChecked.configuredClaims (readConfig n) r target q
  have native : ConfiguredInput.native q m = r := by
    unfold m
    cases q <;> rfl
  change ConfiguredInputHolds (readConfig n) trace hooks (ConfiguredInput.native q m)
    (ConfiguredInput.memory q m) d ↔ _
  erw [native, ← facts.ram]
  constructor
  · intro h
    exact ⟨h.rs1, h.rs2, h.rdPre, h.ramRead⟩
  · rintro ⟨h₁, h₂, hd, hr⟩
    exact ⟨⟨h₁, h₂, hd, hr, facts.disjoint, facts.folded _ _⟩,
      facts.protectedWrites _ _, facts.outputs _⟩

private theorem table_value (a : Admitted) (x : Fin 6 → F128) (r : Fin a.logT → F128)
    (b : Fin 64 → Fin (2 ^ a.logT) → F128) :
    twoPartValue x r b = Router.Cycles.tableAt a b x r :=
  (sum_table x r b).symm

section Cycle

variable {o : Router.Cycles.ConfiguredOracles a} {view : Reduce.Cycles.TableView a o.bundle}
  {placement : Placement view} (plan : Native o placement)
  (y : CycleResult plan.host plan.source.links placement) (d : o.bundle.Data)

/-- The actual read hooks use the records on these sheets and the crossing
weights carried by this cycle result. -/
abbrev hooksAt :=
  readHooks (geometry := portGeometry placement.frame) plan.program
    ((Crossings.fromRouter y.after).sources plan.source.records)

/-- The input predicate of the configured batch used by the epoch-1 adapter. -/
def InputAt : Prop :=
  let c := readConfig plan.program
  let g := portGeometry placement.frame
  let q := (readPlan g).toPortPlan
  (EpochReadChecked.configuredClaims c (y.reads plan.program).toInput (slotTarget g y.fields) q,
    d) ∈ configuredInputLanguage c o.bundle plan.source.trace q (hooksAt plan y)

/-- Only the three register cells and the RAM cell go to this batch.
The latter includes the earlier committed store increments.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
def FourOpenings : Prop :=
  let out := y.after.output
  let reported := (plan.host.cells out).base
  let expected := (plan.opening (plan.input out.linked.statement) out.point d).cells.base
  reported.rs1 = expected.rs1 ∧ reported.rs2 = expected.rs2 ∧
    reported.rdPre = expected.rdPre ∧ reported.ramRead = expected.ramRead

private theorem opening_iff
    (facts : ReadFacts plan.program (plan.trace d) (plan.rows d) (hooksAt plan y) d) :
    InputAt plan y d ↔ FourOpenings plan y d := by
  let r := (y.reads plan.program).toInput
  have point : r.p = EvalContext.slice (plan.source.slotPoint y) 0 6 :=
    low_bits (plan.source.slotPoint y)
  refine (input_iff plan.program plan.trace (plan.rows d) (hooksAt plan y) d facts r
    (slotTarget (portGeometry placement.frame) y.fields)).trans ?_
  have cell (v : F128) (b : Fin 64 → Fin (2 ^ a.logT) → F128) :
      v = twoPartValue r.p r.r₃ b ↔
        v = Router.Cycles.tableAt a b (EvalContext.slice (plan.source.slotPoint y) 0 6) r.r₃ := by
    rw [point]
    exact iff_of_eq (congrArg (v = ·) (table_value a _ _ b))
  let bits := fieldTable (plan.trace d)
  let pub := plan.program.pub
  exact and_congr (cell r.rs1Value (Tables.rs1 a.widths bits pub))
    (and_congr (cell r.rs2Value (Tables.rs2 a.widths bits pub))
      (and_congr (cell r.rdPreValue (Tables.rdPre a.widths bits pub))
        (cell r.ramReadValue (Constraints.Run.Epoch1.ramRead a.widths bits (plan.rows d) pub))))

/-- An honest native opening suffices. The port opening, join products and
all verification checks are independent of this implication. -/
theorem four_of_native
    (honest : y.after.output.nativeOpening =
      plan.host.native.batch.openingAt y.after.output.linked y.after.output.point d) :
    FourOpenings plan y d := by
  have cells : (plan.host.cells y.after.output).base =
      (plan.opening (plan.input y.after.output.linked.statement) y.after.output.point d).cells.base :=
    congrArg (fun v => (plan.host.values v).base) honest
  dsimp only [FourOpenings]
  rw [cells]
  exact ⟨rfl, rfl, rfl, rfl⟩

end Cycle

variable {s : Shape} (i : Instance s) (d : (Bundle s).Data)
  (off : s.placement.integer = none) (absent : ∀ f, i.frame.ranks f = 0)
  (h : Committed i d) (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)

private theorem no_ports (absent : ∀ f, i.frame.ranks f = 0) :
    (readPlan (portGeometry i.frame)).toPortPlan = [] := by
  simp [Memory.Read.Epoch1.ReadPlan.toPortPlan, readPlan, Reduce.Ports.occupiedFamilies,
    portGeometry, absent]

include absent in
/-- The slot prefix cannot carry even a spurious zero target on this geometry.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem no_target (fields : Fin (memoryExitShape (portGeometry i.frame)).fieldCount → F128) :
    slotTarget (portGeometry i.frame) fields = none := by
  have present := slotTarget_present (portGeometry i.frame) fields
  rw [no_ports i absent] at present
  cases ht : slotTarget (portGeometry i.frame) fields with
  | none => rfl
  | some v =>
    rw [ht] at present
    cases (show false = true from present)

include absent h in
/-- Read obligations for the actual cycle continuation of the committed
sheets. They hold at every point, for every fixed route and cycle result,
including when Zicclsm is configured and both capacities are zero. -/
theorem of_committed
    (y : CycleResult (ResumeCycles.plan off i route xs).host
      (ResumeCycles.plan off i route xs).source.links (ResumeCycles.placement i)) :
    let p := ResumeCycles.plan off i route xs
    ReadFacts p.program (p.trace d.2) (p.rows d.2) (hooksAt p y) d.2 ∧
      (InputAt p y d.2 ↔ FourOpenings p y d.2) := by
  intro p
  have rows := MachineRows.of_committed i d off absent h
  have eqs := rows.equations 0
  have hot := Constraints.Run.hot_of_embed (p.trace d.2) (Commitment.reader i).admitted.widths
    (bits := fieldTable (p.trace d.2)) (fun _ _ => rfl) eqs.chunksOneHot
  have facts := assemble p.program (p.trace d.2) (p.rows d.2) (hooksAt p y) d.2
    (no_ports i absent) rows.empty hot eqs.registerReads rows.ramAccess rows.protection rows.outputs
  exact ⟨facts, opening_iff p y d.2 facts⟩

end BinaryJoltQed.Piop.Composition.Epoch1.MachineTail
