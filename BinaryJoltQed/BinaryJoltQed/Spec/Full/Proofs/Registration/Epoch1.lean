import BinaryJoltQed.Spec.Full.Defs.Registration.Epoch1
import BinaryJoltQed.Spec.Full.Proofs.Registration

/-!
# Wire order and descriptor order in epoch 1

The wire IDs are a bijection onto `[0, 68)`. Restricting the descriptor to a configuration
covers each enabled type exactly once, in an order that differs from wire order. Count presence
and the staged native filter are different predicates.

## Main results

* `RecordType.ofId_id`, `RecordType.id_ofId`, `RecordType.all_ids`: the wire IDs.
* `familyTypes_eq`, `straddlePairs_eq`: the class order of each family.
* `RecordType.hasCount_of_isInteger`, `RecordType.hasCount_not_isInteger`: count presence.
* `domainKeys_sorted`, `mem_domainTypes`, `domainTypes_nodup`: the descriptor keys.
* `nodeFields_valid`, `nodeFields_route`: the epoch-1 Node row.
-/

namespace BinaryJoltQed.Full.Epoch1

open Bytecode

/-- Every type decodes from its own wire ID. -/
theorem RecordType.ofId_id (type : RecordType) : RecordType.ofId type.id = some type := by
  cases type <;> rename_i i <;> fin_cases i <;> rfl

/-- Every wire ID is below 68. -/
theorem RecordType.id_lt (type : RecordType) : type.id < 68 := by
  cases type <;> rename_i i <;> fin_cases i <;> decide

/-- IDs from 68 on fail to decode. -/
theorem RecordType.ofId_eq_none {n : ℕ} (h : 68 ≤ n) : RecordType.ofId n = none := by
  simp [RecordType.ofId, show n ≠ 0 by omega, show n ≠ 1 by omega, show n ≠ 2 by omega,
    show n ≠ 3 by omega, show n ≠ 4 by omega, show n ≠ 5 by omega, show ¬n < 19 by omega,
    show ¬n < 29 by omega, show ¬n < 31 by omega, show ¬n < 33 by omega, show ¬n < 58 by omega,
    show ¬n < 68 by omega]

/-- Decoding and re-encoding an ID succeeds exactly on `[0, 68)`. -/
theorem RecordType.id_ofId (n : ℕ) :
    (RecordType.ofId n).map RecordType.id = if n < 68 then some n else none := by
  split
  · rename_i h
    exact (by decide : ∀ i : Fin 68, (RecordType.ofId i.val).map RecordType.id = some i.val) ⟨n, h⟩
  · rw [RecordType.ofId_eq_none (by omega)]; rfl

/-- The ID determines the type, including the Keccak partition. -/
theorem RecordType.id_injective : Function.Injective RecordType.id := by
  intro a b h
  simpa only [RecordType.ofId_id, Option.some.injEq] using congrArg RecordType.ofId h

/-- Wire order enumerates `[0, 68)` without gaps. -/
theorem RecordType.all_ids : RecordType.all.map RecordType.id = List.range 68 := by
  decide

/-- Every type occurs in the wire catalogue. -/
theorem RecordType.mem_all (type : RecordType) : type ∈ RecordType.all :=
  List.mem_filterMap.mpr ⟨type.id, List.mem_range.mpr type.id_lt, type.ofId_id⟩

/-- The wire catalogue strictly increases by ID, so it has no duplicate. -/
theorem RecordType.all_sorted : RecordType.all.Pairwise (fun a b => a.id < b.id) := by
  rw [← List.pairwise_map (f := RecordType.id), RecordType.all_ids]
  exact List.pairwise_lt_range

/-- Restricting wire order to one family recovers its class order. -/
theorem familyTypes_eq (kind : FamilyKind) :
    familyTypes kind = match kind with
    | .gfMultiply => (List.finRange 3).map RecordType.gfMultiply
    | .keccak => [.keccak false, .keccak true]
    | .integerM => (List.finRange 13).map RecordType.m
    | .carrylessMultiply => (List.finRange 3).map RecordType.carrylessMultiply
    | .bigint => (List.finRange 10).map RecordType.bigint
    | .straddleLoad => (List.finRange 26).map RecordType.straddleLoad
    | .straddleStore => (List.finRange 11).map RecordType.straddleStore := by
  cases kind <;> decide

/-- The crossing classes name each kind and offset of `Family::pairs` once, loads first. -/
theorem straddlePairs_eq :
    (familyTypes .straddleLoad ++ familyTypes .straddleStore).map RecordType.straddlePair? =
      (Piop.Straddle.Family.load.pairs ++ Piop.Straddle.Family.store.pairs).map some ∧
    (Piop.Straddle.Family.load.pairs ++ Piop.Straddle.Family.store.pairs).Nodup := by
  decide

/-- M and Xbigint are the class-counted families of the catalogue. -/
theorem RecordType.isInteger_eq (type : RecordType) :
    type.isInteger = type.family.classCounted := by
  cases type <;> rfl

/-- Every integer type carries a count. -/
theorem RecordType.hasCount_of_isInteger {type : RecordType} (h : type.isInteger = true) :
    type.hasCount = true := by
  cases type <;> simp_all [RecordType.isInteger, RecordType.hasCount]

/-- A type lacks a count exactly when it is a Keccak partition. -/
theorem RecordType.hasCount_eq_false_iff (type : RecordType) :
    type.hasCount = false ↔ type.family = .keccak := by
  cases type <;> simp [RecordType.hasCount, RecordType.family]

/-- Count presence differs from integer filtering: the binary and crossing classes carry counts
and belong to the staged native block. -/
theorem RecordType.hasCount_not_isInteger (type : RecordType) :
    type.hasCount = true ∧ type.isInteger = false ↔
      type.family ∈ [.gfMultiply, .carrylessMultiply, .straddleLoad, .straddleStore] := by
  cases type <;> simp [RecordType.hasCount, RecordType.isInteger, RecordType.family]

/-- A key covers exactly the types whose key it is. -/
theorem DomainKey.mem_recordTypes {type : RecordType} {key : DomainKey} :
    type ∈ key.recordTypes ↔ type.domainKey = key := by
  cases type <;> cases key <;> simp [DomainKey.recordTypes, RecordType.domainKey, Bool.dichotomy]

/-- The two partitions of the Keccak key increase by ID, and every other key has one type. -/
theorem DomainKey.recordTypes_sorted (key : DomainKey) :
    key.recordTypes.Pairwise (fun a b => a.id < b.id) := by
  cases key <;> simp [DomainKey.recordTypes, RecordType.id]

/-- The full descriptor has 67 domains, and mask 3 selects 13 M and 37 crossing domains. -/
theorem domainKeys_lengths :
    (domainKeys nodeConfiguration).length = 67 ∧
      (domainKeys { Configuration.rv64i with m := true, zicclsm := true }).length = 50 := by
  decide

/-- Descriptor positions increase lexicographically by slot and class ID. -/
theorem domainKeys_sorted (cfg : Configuration) :
    (domainKeys cfg).Pairwise (fun a b => a.position.1 < b.position.1 ∨
      (a.position.1 = b.position.1 ∧ a.position.2 < b.position.2)) := by
  apply List.Pairwise.sublist List.filter_sublist
  decide

/-- Configuration selection keeps exactly the keys of enabled types. -/
theorem RecordType.mem_domainKeys (cfg : Configuration) (type : RecordType) :
    type.domainKey ∈ domainKeys cfg ↔ type.family.enabled cfg = true := by
  have mem : type.domainKey ∈ DomainKey.all := by
    cases type <;> simp [RecordType.domainKey, DomainKey.all]
  rw [domainKeys, List.mem_filter, and_iff_right mem]
  cases type <;> simp [RecordType.domainKey, DomainKey.family, Full.DomainKey.recordTypes,
    Full.RecordType.family, RecordType.family]

/-- Every enabled type occurs among the types of the configured domains, and no disabled type
does. -/
theorem mem_domainTypes {cfg : Configuration} {type : RecordType} :
    type ∈ (domainKeys cfg).flatMap DomainKey.recordTypes ↔ type.family.enabled cfg = true := by
  simp only [List.mem_flatMap, DomainKey.mem_recordTypes, ← RecordType.mem_domainKeys]
  exact ⟨fun ⟨_, h, eq⟩ => eq.symm ▸ h, fun h => ⟨_, h, rfl⟩⟩

/-- No two domain checks read the same entry. -/
theorem domainTypes_nodup (cfg : Configuration) :
    ((domainKeys cfg).flatMap DomainKey.recordTypes).Nodup := by
  apply List.Nodup.sublist (List.filter_sublist.flatMap DomainKey.recordTypes)
  decide

/-- The domains of a key list depend only on the enabled add-ons: a crossing class has a domain
exactly when Zicclsm is enabled. -/
theorem straddleKey_mem_domainKeys (cfg : Configuration) (pair : Fin 26) (store : Fin 11) :
    (DomainKey.straddleLoad pair ∈ domainKeys cfg ↔ cfg.zicclsm = true) ∧
      (DomainKey.straddleStore store ∈ domainKeys cfg ↔ cfg.zicclsm = true) :=
  ⟨RecordType.mem_domainKeys cfg (.straddleLoad pair),
    RecordType.mem_domainKeys cfg (.straddleStore store)⟩

/-- The epoch-1 Node row passes every registration check. -/
theorem nodeFields_valid : nodeFields.Valid := by
  unfold Registration.Valid; decide

/-- The epoch-1 Node row has the route `AdvisedSingle`. -/
theorem nodeFields_route : nodeFields.route = some .advisedSingle := by
  decide

end BinaryJoltQed.Full.Epoch1
