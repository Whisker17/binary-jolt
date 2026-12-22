import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers
import BinaryJoltQed.Piop.Memory.Value.Proofs.Record

/-!
# Memory endpoints from the crossing member equations

Every occupied family opens its already folded read share. A reserved store
also opens its writes at the read and value cycle points. Varying the late
protection coefficient separates those two values on the same committed rows,
including when the store is the only family or its live prefix is empty.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleSource

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Reduce.Ports
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (Geometry Draws parameters drawOf MemberKind kinds RanksDecode
  placedRows portAccessMember portWriteMember)
open Memory.Read (accessorCount writerCount portEndpoints twoPartValue threePartValue)
open Memory.Read.Epoch1 (memoryFold readShare writeBits readTable_toPortPlan)
open private endpoint_order fold_iff from BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums

private theorem reader_count (g : PortGeometry) :
    accessorCount (readPlan g).toPortPlan = (occupiedFamilies g).length := by
  simp only [readPlan, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases g.occupied .load <;> cases g.occupied .store <;> rfl

private theorem store_index (g : PortGeometry) (i : Fin (writerCount (readPlan g).toPortPlan)) :
    g.occupied .store = true ∧ i.val = 0 := by
  have count : writerCount (readPlan g).toPortPlan = (g.occupied .store).toNat := by
    simp only [readPlan, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases g.occupied .load <;> cases g.occupied .store <;> rfl
  have lt := i.isLt.trans_eq count
  cases h : g.occupied .store with
  | false =>
    rw [h] at lt
    exact (Nat.not_lt_zero _ lt).elim
  | true =>
    rw [h] at lt
    exact ⟨rfl, Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ lt)⟩

private theorem endpoint_at {n : ℕ} (xs : Fin n → F128) (i : Fin n) :
    (List.ofFn xs).getD i.val 0 = xs i := by
  simp only [List.getD, List.getElem?_ofFn, i.isLt, ↓reduceDIte, Option.getD_some]

-- Only the indices of the points change. The same natural addresses and
-- cycles index the live records in both presentations.
private theorem cast_access {m n a t : ℕ} (ha : m = a) (ht : n = t)
    (address : Fin a → F128) (cycle : Fin t → F128) (share : ℕ → ℕ → F128) :
    twoPartValue (address ∘ Fin.cast ha) (cycle ∘ Fin.cast ht)
        (fun k j => share k.val j.val) =
      twoPartValue address cycle (fun k j => share k.val j.val) := by
  subst m n
  rfl

private theorem cast_write {m n a t : ℕ} (ha : m = a) (ht : n = t)
    (address : Fin a → F128) (bits : Fin 6 → F128) (cycle : Fin t → F128)
    (share : ℕ → ℕ → ℕ → F128) :
    threePartValue (address ∘ Fin.cast ha) bits (cycle ∘ Fin.cast ht)
        (fun k z j => share k.val z.val j.val) =
      threePartValue address bits cycle (fun k z j => share k.val z.val j.val) := by
  subst m n
  rfl

private theorem folded_table {cfg : Memory.Read.ReadConfig} {B : OracleBundle}
    (plan : Memory.Read.Epoch1.ReadPlan) (hooks : Memory.Read.PortHooks cfg B plan.toPortPlan)
    (draws : Memory.Read.PortDraws cfg.logKRam plan.toPortPlan)
    (i : Fin (accessorCount plan.toPortPlan)) (data : B.Data)
    (address : Fin cfg.logKRam → F128) (cycle : Fin cfg.logT → F128) :
    twoPartValue address cycle (hooks.readTable draws i data) =
      memoryFold plan draws.2 * twoPartValue address cycle (hooks.virtualRead i data) := by
  simp only [twoPartValue, readTable_toPortPlan, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The store protection draw follows the optional load block and the store's
cycle mirrors. Its coordinate exists even with zero record bits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
private theorem store_draw (G : Geometry) (occupied : G.ports.occupied .store = true)
    (μ : F128) : ∃ z : Draws G, (parameters G z .store).protectionWeight = some μ := by
  have inside : G.protectionStart .store < G.familyDrawCount .store := by
    unfold Geometry.familyDrawCount Geometry.baseMirrorStart Geometry.recordPointStart
    omega
  let pos := G.familyOffset .store + G.protectionStart .store
  have bound : pos < G.drawCount := by
    simp only [pos, Geometry.familyOffset, Geometry.drawCount, occupiedFamilies,
      List.filter_cons, List.filter_nil, occupied]
    cases G.ports.occupied .load <;> simp <;> omega
  let z : Draws G := fun i => if i.val = pos then μ else 0
  refine ⟨z, ?_⟩
  change some (drawOf z pos) = some μ
  simp [drawOf, bound, z]

private theorem separate_store (G : Geometry) (occupied : G.ports.occupied .store = true)
    (written protectedValue : F128) (sent : StoreWriteClaims)
    (eqs : ∀ z : Draws G,
      written + (parameters G z .store).protectionWeight.getD 0 * protectedValue =
        portWriteTarget sent (parameters G z .store).protectionWeight) :
    protectedValue = sent.protectedShare ∧ written = sent.written := by
  apply (fold_iff written protectedValue sent.written sent.protectedShare).mp
  intro μ
  obtain ⟨z, coord⟩ := store_draw G occupied μ
  have atDraw := eqs z
  rw [coord] at atDraw
  exact atDraw

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {host : JoinHost a oracles} {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)
    (claims : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records))
    (data : oracles.bundle.Data)

private theorem access_table_at {B : OracleBundle} (g : PortGeometry)
    (cfg : Memory.Bytecode.NativeConfiguration a) (sources : MemorySources B) (d : B.Data)
    (rd : Memory.Read.ReadOutput (readConfig cfg))
    (report : Memory.Read.PortOutput (readConfig cfg) (readPlan g).toPortPlan)
    (i : Fin (accessorCount (readPlan g).toPortPlan)) :
    let reads := sources.reads (readerFamily g i) d
    memoryFold (readPlan g) report.draws.2 * twoPartValue rd.aRam rd.r₄
        (fun k j => readShare reads.records reads.memoryWeight k.val j.val) =
      portEndpoints (readConfig cfg) (readHooks (geometry := g) cfg sources) d
        rd.p report.draws rd.aRam rd.r₄ (Fin.castAdd (writerCount (readPlan g).toPortPlan) i) := by
  intro reads
  unfold portEndpoints
  rw [Fin.append_left]
  exact (folded_table (readPlan g) (readHooks (geometry := g) cfg sources)
    report.draws i d rd.aRam rd.r₄).symm

private theorem value_table_at (cfg : Memory.Value.ValueConfig) (d : cfg.Oracle.Data)
    (address : Fin cfg.logKRam → F128) (bits : Fin 6 → F128) (cycle : Fin cfg.logT → F128)
    (i : Fin cfg.portCount) :
    threePartValue address bits cycle (cfg.portWrite i d) =
      Memory.Value.portValuesAt cfg address bits cycle d i :=
  endpoint_order address bits cycle (cfg.portWrite i d)

private theorem store_value_at {B : OracleBundle} {m n : ℕ} (ha : m = a.logKRam)
    (ht : n = a.logT) (g : PortGeometry)
    (cfg : Memory.Bytecode.NativeConfiguration a) (v : TableView a B)
    (sources : MemorySources B) (d : B.Data)
    (rd : Memory.Read.ReadOutput (readConfig cfg)) (cycle : Fin a.logT → F128)
    (i : Fin (writerCount (readPlan g).toPortPlan)) :
    let bits := writeBits (sources.records .store d)
    threePartValue (rd.aRam ∘ Fin.cast ha) rd.p (cycle ∘ Fin.cast ht)
        (fun k z j => bits k.val z.val j.val) =
      Memory.Value.portValuesAt (valueTables (geometry := g) cfg v sources)
        rd.aRam rd.p cycle d i := by
  intro bits
  refine (cast_write ha ht rd.aRam rd.p cycle bits).trans ?_
  exact value_table_at (valueTables (geometry := g) cfg v sources) d rd.aRam rd.p cycle i

private theorem access_endpoint
    (i : Fin (accessorCount (readPlan (portGeometry p.frame)).toPortPlan))
    (decodes : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (placedRows p.frame (p.bit data) f)
        (source.tables data f).table.row)
    (members : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      let G := Geometry.ofPlaced p.frame
      let I := y.ports source.records claims
      (portAccessMember G f I (parameters G 0 f)).sum (placedRows p.frame (p.bit data)) =
        (I.family f).memory.accessClaim) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let rd := Memory.Read.ConfiguredOutput.native plan claims.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan claims.read
    let index := Fin.castAdd (writerCount plan) i
    report.endpoints index =
      portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
        data rd.p report.draws rd.aRam rd.r₄ index := by
  intro g plan sources rd report index
  let f := readerFamily g i
  have lt : i.val < (occupiedFamilies g).length := i.isLt.trans_eq (reader_count g)
  have lookup : f = (occupiedFamilies g)[i.val] := List.getD_eq_getElem _ _ lt
  have mem : f ∈ occupiedFamilies g := by
    rw [lookup]
    exact List.getElem_mem lt
  have unique : (occupiedFamilies g).Nodup :=
    List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
  have pos : (occupiedFamilies g).idxOf f = i.val := by
    rw [lookup]
    exact unique.idxOf_getElem _ lt
  have occupied : (portGeometry p.frame).occupied f = true := (List.mem_filter.mp mem).2
  obtain ⟨entry, found⟩ := y.has_crossing f occupied
  let I := y.ports source.records claims
  have fields : (I.family f).memory.accessClaim =
        (List.ofFn report.endpoints).getD i.val 0 ∧
      (I.family f).memory.fold = memoryFold (readPlan g) report.draws.2 := by
    simp only [I, CycleResult.ports, found, MemoryClaims.familyMemory, occupied, ↓reduceIte,
      KeyOutput.familyInput]
    exact ⟨congrArg (fun j => (List.ofFn report.endpoints).getD j 0) pos, rfl⟩
  let reads := sources.reads f data
  have sum : (I.family f).memory.accessClaim =
      (I.family f).memory.fold * twoPartValue I.shared.address I.shared.read
        (fun k j => readShare reads.records reads.memoryWeight k.val j.val) :=
    (members f mem).symm.trans (source.access_eq y claims data f occupied
      (placedRows p.frame (p.bit data)) (parameters (.ofPlaced p.frame) 0 f) (decodes f mem))
  rw [fields.1, fields.2] at sum
  refine (endpoint_at report.endpoints index).symm.trans (sum.trans ?_)
  refine Eq.trans ?_ (access_table_at g source.native sources data rd report i)
  exact congrArg (memoryFold (readPlan g) report.draws.2 * ·)
    (cast_access p.ram p.trace rd.aRam rd.r₄ (readShare reads.records reads.memoryWeight))

private theorem writer_endpoints
    (i : Fin (writerCount (readPlan (portGeometry p.frame)).toPortPlan))
    (decodes : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (placedRows p.frame (p.bit data) f)
        (source.tables data f).table.row)
    (members : StraddleFamily.store ∈ occupiedFamilies (portGeometry p.frame) →
      ∀ z : Draws (.ofPlaced p.frame),
      let G := Geometry.ofPlaced p.frame
      let I := y.ports source.records claims
      (portWriteMember G .store I (parameters G z .store)).sum (placedRows p.frame (p.bit data)) =
        MemberKind.portWrite.target G .store I (parameters G z .store)) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let rd := Memory.Read.ConfiguredOutput.native plan claims.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan claims.read
    report.endpoints (Fin.natAdd (accessorCount plan) i) =
      portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
        data rd.p report.draws rd.aRam rd.r₄ (Fin.natAdd (accessorCount plan) i) ∧
    claims.value.portValues i =
      Memory.Value.portValuesAt (valueTables (geometry := g) source.native view sources)
        rd.aRam rd.p claims.value.r₅ data i := by
  intro g plan sources rd report
  obtain ⟨occupied, index⟩ := store_index g i
  change (portGeometry p.frame).occupied .store = true at occupied
  have mem : StraddleFamily.store ∈ occupiedFamilies g :=
    List.mem_filter.mpr ⟨by decide, occupied⟩
  obtain ⟨entry, found⟩ := y.has_crossing .store occupied
  let G := Geometry.ofPlaced p.frame
  let I := y.ports source.records claims
  let sent : StoreWriteClaims := ⟨(List.ofFn claims.value.portValues).getD 0 0,
    (List.ofFn report.endpoints).getD (accessorCount plan) 0⟩
  have fields : (I.family .store).memory.writeClaims = sent := by
    simp only [I, CycleResult.ports, found, MemoryClaims.familyMemory, occupied, ↓reduceIte,
      KeyOutput.familyInput]
    rfl
  let bits := writeBits (sources.records .store data)
  let share := fun r : Fin p.frame.logT → F128 =>
    threePartValue I.shared.address I.shared.wordBits r (fun k z j => bits k.val z.val j.val)
  have both : share I.shared.read = sent.protectedShare ∧ share I.shared.value = sent.written := by
    apply separate_store G occupied (share I.shared.value) (share I.shared.read) sent
    intro z
    have eqn := (source.write_eq y claims data occupied (placedRows p.frame (p.bit data))
      (parameters G z .store) (decodes .store mem)).symm.trans (members mem z)
    change share I.shared.value + (parameters G z .store).protectionWeight.getD 0 *
      share I.shared.read = portWriteTarget (I.family .store).memory.writeClaims
        (parameters G z .store).protectionWeight at eqn
    rewrite [fields] at eqn
    exact eqn
  constructor
  · refine (endpoint_at report.endpoints (Fin.natAdd (accessorCount plan) i)).symm.trans ?_
    rewrite [Fin.val_natAdd, index, Nat.add_zero, portEndpoints, Fin.append_right]
    exact both.1.symm.trans (cast_write p.ram p.trace rd.aRam rd.p rd.r₄ bits)
  · refine (endpoint_at claims.value.portValues i).symm.trans ?_
    rewrite [index]
    exact both.2.symm.trans (store_value_at p.ram p.trace g source.native view sources data
      rd claims.value.r₅ i)

/-- The accessors occupy the first block of the read report. Its remaining
block and the entire value report use the same writer order. Only the store
equation needs the universal late draw.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
private theorem claim_endpoints
    (decodes : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (placedRows p.frame (p.bit data) f)
        (source.tables data f).table.row)
    (members : ∀ z : Draws (.ofPlaced p.frame),
      ∀ f ∈ occupiedFamilies (portGeometry p.frame), ∀ k ∈ kinds f,
        let G := Geometry.ofPlaced p.frame
        let I := y.ports source.records claims
        (k.member G f I (parameters G z f)).sum (placedRows p.frame (p.bit data)) =
          k.target G f I (parameters G z f)) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let rd := Memory.Read.ConfiguredOutput.native plan claims.read
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan claims.read
    report.endpoints =
      portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
        data rd.p report.draws rd.aRam rd.r₄ ∧
    claims.value.portValues =
      Memory.Value.portValuesAt (valueTables (geometry := g) source.native view sources)
        rd.aRam rd.p claims.value.r₅ data := by
  intro g plan sources rd report
  have access := fun i => source.access_endpoint y claims data i decodes
    (fun f mem => members 0 f mem .portAccess (by cases f <;> decide))
  have writes := fun i => source.writer_endpoints y claims data i decodes
    (fun mem z => members z .store mem .portWrite (by decide))
  refine ⟨?_, funext fun i => (writes i).2⟩
  funext i
  exact Fin.addCases (fun j => access j) (fun j => (writes j).1) i

private theorem pending_values {cfg : Memory.Value.ValueConfig} {R : Type}
    (upstream : Memory.Value.UpstreamView cfg R) (record : R)
    (d original : cfg.Oracle.Data)
    (tr : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec cfg.logT cfg.portCount))
    (address : Fin cfg.logKRam → F128) (bits : Fin 6 → F128)
    (addr : (Memory.Value.projectInput upstream record).aRam = address)
    (word : (Memory.Value.projectInput upstream record).p = bits)
    (P : Memory.Value.ValueClaims cfg → Prop) (Q : Prop)
    (project : ∀ v, P v → Q ∧ v.portValues = Memory.Value.portValuesAt cfg address bits v.r₅ original) :
    let values := (Memory.Value.recordProtocol cfg upstream record).eval d tr
    let pending := Memory.Value.pendingOutput upstream values.2.1
    P values.2.1.2 → Q ∧
      values.2.1.2.portValues = Memory.Value.portValuesAt cfg address bits values.2.1.2.r₅ original ∧
      pending.portValues = Memory.Value.portValuesAt cfg pending.aRam pending.p pending.r₅ original ∧
      values.2.2 = d := by
  intro values pending members
  have kept := Memory.Value.record_evaluation_keeps_record cfg R upstream record d tr
  have same : values.2.1.1 = record := congrArg Prod.fst kept.2.1
  have datum : values.2.2 = d := kept.2.2.1
  clear_value values
  obtain ⟨read, writes⟩ := project _ members
  refine ⟨read, writes, ?_, datum⟩
  change values.2.1.2.portValues = Memory.Value.portValuesAt cfg
    (Memory.Value.projectInput upstream values.2.1.1).aRam
    (Memory.Value.projectInput upstream values.2.1.1).p values.2.1.2.r₅ original
  rw [same, addr, word]
  exact writes

/-- At the actual memory returns the read report contains the folded accesses
and the protected store share at r₄. The value report contains the written share
at r₅. Both statements refer to the original data used in the member equations.
No acceptance hypothesis or nonzero read fold is required.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
theorem endpoints_of_members
    (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))
    (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (decodes : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (placedRows p.frame (p.bit data) f)
        (source.tables data f).table.row) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Memory.Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native sources)
      (reads.toInput, target)).eval data trRead
    let native := Memory.Read.ConfiguredOutput.native plan rd.2.1
    let upstream := valueView (geometry := g) source.native view sources reads
    let values := (Memory.Value.recordProtocol _ upstream native).eval rd.2.2 trValue
    let reports : MemoryClaims (geometry := g) source.native view sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    let I := y.ports source.records reports
    let G := Geometry.ofPlaced p.frame
    let report := Composition.MemoryClaims.portReport (config := readConfig source.native)
      plan rd.2.1
    let pending := Memory.Value.pendingOutput upstream values.2.1
    (∀ z : Draws G, ∀ f ∈ occupiedFamilies G.ports, ∀ k ∈ kinds f,
      (k.member G f I (parameters G z f)).sum (placedRows p.frame (p.bit data)) =
        k.target G f I (parameters G z f)) →
    report.endpoints =
      portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
        data native.p report.draws native.aRam native.r₄ ∧
    values.2.1.2.portValues =
      Memory.Value.portValuesAt (valueTables (geometry := g) source.native view sources)
        native.aRam native.p values.2.1.2.r₅ data ∧
    pending.portValues =
      Memory.Value.portValuesAt (valueTables (geometry := g) source.native view sources)
        pending.aRam pending.p pending.r₅ data ∧
    values.2.2 = rd.2.2 := by
  intro g plan sources reads target rd native upstream
  have point : native.p = reads.toInput.p :=
    readProtocol_point (readConfig source.native) oracles.bundle source.trace (readPlan g)
      (readHooks (geometry := g) source.native sources) (reads.toInput, target) data trRead
  clear_value rd
  have addr : (Memory.Value.projectInput upstream native).aRam = native.aRam :=
    funext fun i => Fin.append_left native.aRam native.r₄ i
  let G := Geometry.ofPlaced p.frame
  let P := fun v : Memory.Value.ValueClaims (valueTables (geometry := g) source.native view sources) =>
    let reports : MemoryClaims (geometry := g) source.native view sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, v⟩
    let I := y.ports source.records reports
    ∀ z : Draws G, ∀ f ∈ occupiedFamilies G.ports, ∀ k ∈ kinds f,
      (k.member G f I (parameters G z f)).sum (placedRows p.frame (p.bit data)) =
        k.target G f I (parameters G z f)
  let report := Composition.MemoryClaims.portReport (config := readConfig source.native) plan rd.2.1
  let Q := report.endpoints =
    portEndpoints (readConfig source.native) (readHooks (geometry := g) source.native sources)
      data native.p report.draws native.aRam native.r₄
  refine pending_values upstream native rd.2.2 data trValue native.aRam native.p addr point.symm
    P Q ?_
  intro v members
  exact source.claim_endpoints y ⟨reads, target, slotTarget_present g y.fields, rd.2.1, v⟩
    data decodes members

end BinaryJoltQed.Piop.Composition.Epoch1.CycleSource
