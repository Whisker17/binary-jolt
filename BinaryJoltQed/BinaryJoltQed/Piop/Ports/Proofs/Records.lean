import BinaryJoltQed.Piop.Ports.Defs.Records
import BinaryJoltQed.Piop.Ports.Proofs.Id
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Records

/-!
# Facts about port records

A straddle record has the one two-word port of its family. A record that decodes from a row of a
straddle table of `Piop/Reduce/Ports` belongs to that table's family. An active Keccak record
belongs to the partition of its flavour, and the inactive one has no ports.

## Main results

* `PortRecord.accesses_straddle`: the port of a straddle record.
* `PortRecord.id_straddle_of_decodes`: the family of a decoded straddle record.
* `KeccakPortRecord.flavour?_dead`, `PortRecord.accesses_keccak_dead`: the inactive Keccak record.
* `KeccakPortRecord.ofKeccak_of_flavour?`: the partition of an active Keccak record.
* `PortRecord.accesses_spans_keccak`, `PortRecord.accesses_spans_bigint`: a record has the ports
  of its flavour.
-/

namespace BinaryJoltQed.Piop.Ports

open BinaryJoltQed.Ext

/-- A straddle record has one port of two words at its base word. A store reads and writes it,
and a load reads it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
@[simp] theorem PortRecord.accesses_straddle (record : Rv64i.StraddleRecord) :
    (PortRecord.straddle record).accesses =
      [{ base := record.baseWord
         words := 2
         direction := if record.kind.isStore then .readWrite else .read
         increment := fun lane => if h : lane < 2 then record.increment ⟨lane, h⟩ else 0 }] :=
  rfl

/-- A record that decodes from a row of the straddle table of `family` belongs to `family`. The
flag catalogue lists only store kinds for the store family and only load kinds for the load
family. This specializes the Lean contract `Reduce.Ports.Decodes`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
theorem PortRecord.id_straddle_of_decodes {geometry : Reduce.Ports.PortGeometry}
    {family : Straddle.Family} {reads : Reduce.Ports.PointerReads geometry family}
    {row : Reduce.Ports.RecordRow family (geometry.shape family)}
    {record : Rv64i.StraddleRecord} (h : Reduce.Ports.Decodes reads row record) :
    (PortRecord.straddle record).id = PortId.ofStraddle family := by
  have catalogue : ∀ pair ∈ family.pairs,
      (if pair.kind.isStore then PortId.straddleStore else PortId.straddleLoad) =
        PortId.ofStraddle family := by
    cases family <;> decide
  exact catalogue _ h.listed

/-- The inactive Keccak record sets no flag and therefore has no flavour.
`crates/binary-jolt-arith/src/records.rs::KeccakRecord::DEAD` -/
@[simp] theorem KeccakPortRecord.flavour?_dead (sponge : Bool) :
    KeccakPortRecord.dead.flavour? sponge = none := by
  cases sponge <;> decide

/-- The inactive Keccak record has no ports and therefore adds no increment.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/record.rs::KeccakPortRecord::dead` -/
@[simp] theorem PortRecord.accesses_keccak_dead (sponge : Bool) :
    (PortRecord.keccak sponge .dead).accesses = [] := by
  simp [PortRecord.accesses]

/-- An active Keccak record of a partition has a flavour of that partition.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::family` -/
theorem KeccakPortRecord.ofKeccak_of_flavour? {sponge : Bool} {record : KeccakPortRecord}
    {call : Keccak.Call} (h : record.flavour? sponge = some call) :
    PortId.ofKeccak call = .keccak sponge := by
  unfold KeccakPortRecord.flavour? at h; split_ifs at h <;> cases h <;> simp

/-- Attaching bases and increments preserves the ordered spans of any list of call ports. -/
private theorem callAccesses_spans {m n : ℕ} (ports : List Port) (bases : Vector ℕ m)
    (increment : Vector Rv64i.Word n) :
    (callAccesses ports bases increment).map (fun access =>
      (⟨access.words, access.direction⟩ : PortSpan)) = ports.map Port.span := by
  unfold callAccesses
  conv_rhs => rw [← List.zipIdx_map_fst 0 ports]
  rw [List.map_map, List.map_map]
  rfl

/-- An active Keccak record has one port per port of its flavour, in the same order
and with the same spans.
`crates/binary-jolt-isa/src/ports.rs::PortCall::ports` -/
theorem PortRecord.accesses_spans_keccak {sponge : Bool} {record : KeccakPortRecord}
    {call : Keccak.Call} (h : record.flavour? sponge = some call) :
    (PortRecord.keccak sponge record).accesses.map (fun access => (⟨access.words,
      access.direction⟩ : PortSpan)) = call.ports.map Port.span := by
  simp only [PortRecord.accesses, h, callAccesses_spans]

/-- An Xbigint record has one port per port of its flavour, in the same order and with the same
spans.
`crates/binary-jolt-prover/src/prover/bigint/ports.rs::BigintRecords::port_records` -/
theorem PortRecord.accesses_spans_bigint (flavour : Fin 10) (record : BigintPortRecord flavour) :
    (PortRecord.bigint flavour record).accesses.map (fun access => (⟨access.words,
      access.direction⟩ : PortSpan)) = (bigintCall flavour).ports.map Port.span := by
  exact callAccesses_spans _ _ _

end BinaryJoltQed.Piop.Ports
