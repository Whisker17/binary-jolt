import BinaryJoltQed.Piop.Ports.Defs.Id

/-!
# Facts about the port families

The RAM event index names each family once, and `PortId.all` lists the families by increasing
index, as the RAM port plan does. `PortId.ofStraddle` matches the straddle families of
`Piop/Reduce/Ports`.

The Xbigint flavour index is a bijection: `bigintCall` and `bigintFlavour` invert each other on
`Fin 10`. The Keccak maps pair a call with its partition and flag. `keccakFlavour` recovers a call from
its partition and flag, and the flavours of a partition belong to that partition.

## Main results

* `PortId.familyIndex_injective`, `PortId.all_sorted`, `PortId.mem_all`: the plan order.
* `PortId.straddle?_ofStraddle`, `PortId.ofStraddle_of_straddle?`: the straddle families.
* `bigintCall_bigintFlavour`, `bigintFlavour_bigintCall`: the Xbigint flavour index.
* `keccakFlavour_keccakFlag`, `PortId.ofKeccak_keccakFlavour`: the Keccak partitions.
-/

namespace BinaryJoltQed.Piop.Ports

open BinaryJoltQed.Ext

namespace PortId

/-- Two families with the same RAM event index are equal.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortProvider::family` -/
theorem familyIndex_injective : Function.Injective familyIndex := by
  intro a b h
  rcases a with _ | _ | (_ | _) | _ <;> rcases b with _ | _ | (_ | _) | _ <;>
    simp_all [familyIndex, kind, slot] <;> omega

/-- `PortId.all` lists the families by strictly increasing RAM event index, which is the order of
the occupied families in the RAM port plan.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
theorem all_sorted : (all.map familyIndex).Pairwise (· < ·) := by
  decide

/-- Every family is in `PortId.all`.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan` -/
theorem mem_all (id : PortId) : id ∈ all := by
  cases id <;> simp [all]

/-- A straddle family of `Piop/Reduce/Ports` is a family. This is a fact about the Lean-only
adapter `PortId.ofStraddle` on the Lean contract `Piop.Straddle.Family`.
`crates/binary-jolt-arith/src/straddle.rs::Family` -/
@[simp] theorem straddle?_ofStraddle (family : Straddle.Family) :
    (ofStraddle family).straddle? = some family := by
  cases family <;> rfl

/-- A family that is a straddle family is the family of that straddle family. This is a fact
about the Lean-only adapters `PortId.straddle?` and `PortId.ofStraddle`.
`crates/binary-jolt-arith/src/straddle.rs::Family` -/
theorem ofStraddle_of_straddle? {id : PortId} {family : Straddle.Family}
    (h : id.straddle? = some family) : ofStraddle family = id := by
  cases id <;> cases family <;> simp_all [straddle?, ofStraddle]

/-- The straddle load family comes before the straddle store family in the plan, as
`occupiedFamilies` of `Piop/Reduce/Ports` lists them.
`crates/binary-jolt-arith/src/straddle.rs::Family::ram_port_id` -/
theorem familyIndex_load_lt_store :
    (ofStraddle .load).familyIndex < (ofStraddle .store).familyIndex := by
  decide

end PortId

/-- The flavour index of the call of a flavour index is that index.
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::from_index` -/
@[simp] theorem bigintFlavour_bigintCall (flavour : Fin 10) :
    bigintFlavour (bigintCall flavour) = flavour := by
  revert flavour; decide

/-- The call of the flavour index of an Xbigint call is that call.
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::index` -/
@[simp] theorem bigintCall_bigintFlavour (call : Bigint.Call) :
    bigintCall (bigintFlavour call) = call := by
  cases call <;> rename_i modulus <;> cases modulus <;> decide

/-- A Keccak call is the flavour of its partition at its flag.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::flavours` -/
@[simp] theorem keccakFlavour_keccakFlag (call : Keccak.Call) :
    keccakFlavour (keccakSponge call) (keccakFlag call) = call := by
  cases call <;> rfl

/-- The flavours of a partition belong to that partition.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::of` -/
@[simp] theorem PortId.ofKeccak_keccakFlavour (sponge : Bool) (flag : Fin 2) :
    PortId.ofKeccak (keccakFlavour sponge flag) = .keccak sponge := by
  revert sponge flag; decide

end BinaryJoltQed.Piop.Ports
