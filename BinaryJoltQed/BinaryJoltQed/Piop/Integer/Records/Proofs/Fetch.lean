import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables
import BinaryJoltQed.Piop.Integer.Records.Defs.Endpoints
import BinaryJoltQed.Protocol.Constraints.Bitness
import BinaryJoltQed.Protocol.Constraints.RowEncoding

/-!
# The two bytecode reads of integer membership

The bridge reads the ADVICE selector and the immediate in the opening field. The machine
decodes the same row over the bit field. Once the bytecode address selects a single row,
both reads agree with the machine.

## Main definitions

`Bridge.BytecodeSelected` and `Bridge.BridgeView.fetchedRow` are in
`Piop/Integer/Bridge/Defs/Tables.lean`.

## Main results

* `bridge_fetch` identifies the two membership reads with the decoded fields.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open BinaryJoltQed.Protocol
open Interactive

-- CHECK: `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::row_value`
-- tests the decoded variant of the public row.
/-- The first set selector names a configured variant. An invalid row has no set selector,
so both ways of reading its variant return `none`. -/
private theorem rowVariant_eq {admitted : Verifier.Admitted}
    (native : Memory.Bytecode.NativeConfiguration admitted) (row : Fin (2 ^ admitted.logKBytecode)) :
    Memory.Bytecode.rowVariant native row =
      ((List.finRange (2 ^ 6)).find? (native.pub.variant row)).bind
        (fun selector => Configured.variantAt native.configuration selector.val) := by
  have defined (selector : Fin (2 ^ 6)) (active : native.pub.variant row selector = true) :
      ∃ variant, Configured.variantAt native.configuration selector.val = some variant := by
    cases valid : native.pub.valid row with
    | false =>
      have zero : native.pub.variant row selector = false :=
        (native.encoded.invalid row valid).1 selector
      rw [zero] at active
      contradiction
    | true =>
      obtain ⟨index, variant, lookup, selectors, _⟩ := native.encoded.kinds row valid
      have same : selector = index := of_decide_eq_true ((selectors selector).symm.trans active)
      rw [same]
      exact ⟨variant, lookup⟩
  unfold Memory.Bytecode.rowVariant
  generalize List.finRange (2 ^ 6) = selectors
  induction selectors with
  | nil => rfl
  | cons selector rest ih =>
    cases active : native.pub.variant row selector with
    | false =>
      simp [active]
      exact ih
    | true =>
      obtain ⟨variant, lookup⟩ := defined selector active
      simp [List.findSome?_cons, List.find?_cons, active, lookup]

-- CHECK: `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`
-- includes the bytecode address chunks. Their one-hot check makes the fetch select one row.
/-- The bridge reads the ADVICE flag and immediate of the decoded bytecode row. A single
selected row lets the verifier test its variant after fetching the selectors.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::row_value` -/
theorem bridge_fetch {bundle : OracleBundle} (view : Bridge.BridgeView bundle) (data : bundle.Data)
    (selected : Bridge.BytecodeSelected view data) (cycle : Fin (2 ^ view.logT)) :
    view.adviceTable data cycle =
      boolField (decide ((view.fetchedRow data cycle).variant = some .ADVICE)) ∧
    ∀ bit : Fin (2 ^ Bridge.wordBits), view.nativeSource .imm data bit cycle =
      boolField ((view.fetchedRow data cycle).imm.getLsbD bit.val) := by
  obtain ⟨row, fetch⟩ := selected cycle
  have fetchBit (column : Fin (2 ^ view.admitted.logKBytecode) → ZMod 2) :
      Tables.fetch view.admitted.widths (boolTable (view.trace data)) column cycle = column row := by
    apply (Tables.bitHom : ZMod 2 →+* SparseField).injective
    rw [← Tables.fetch_map, ← Tables.embed_eq_mapTable]
    exact fetch (fun index => Tables.bitHom (column index))
  constructor
  · have flags :
        (fun selector => decide (Tables.variant view.admitted.widths (boolTable (view.trace data))
          view.bytecode.pub selector cycle = 1)) = view.bytecode.pub.variant row := by
      funext selector
      rw [Tables.variant, fetchBit]
      cases view.bytecode.pub.variant row selector <;> decide
    rw [Bridge.BridgeView.adviceTable, fetch, Memory.Bytecode.adviceRowTable, rowVariant_eq]
    simp only [Bridge.BridgeView.fetchedRow, Constraints.Run.laneRow, Protocol.selected, flags,
      Configured.variantAt, Tables.ofBool, boolField]
    rfl
  · intro bit
    change Tables.imm view.admitted.widths (fieldTable (view.trace data)) view.bytecode.pub bit cycle =
      boolField ((view.fetchedRow data cycle).imm.getLsbD bit.val)
    have immediate : (view.fetchedRow data cycle).imm = view.bytecode.pub.imm row := by
      simp only [Bridge.BridgeView.fetchedRow, Constraints.Run.laneRow, Tables.imm, fetchBit,
        wordOf_wordBit]
    simp only [immediate, Tables.imm, fetch, Tables.wordBit, Tables.ofBool, boolField]

end BinaryJoltQed.Piop.Integer.Records
