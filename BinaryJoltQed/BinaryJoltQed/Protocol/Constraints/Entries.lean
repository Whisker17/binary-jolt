import BinaryJoltQed.Protocol.Constraints.Witness
import BinaryJoltQed.Protocol.Routes

/-!
# Constraint entries: the entries

The constraint entries, one `Prop` each, with the helpers on public data they use.

The conventions are those of `Protocol/Constraints.lean`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)
open Tables (PublicRows logKRam logKBytecode)
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts Configuration Variant)

/-! ## Helpers on public data -/

/-- The routed witness columns $\{0,\ldots,12\}\cup\{64,\ldots,447\}$: the
columns that `Lane.entry` routes (`Lane.entry_isSome_iff`). `RoutedWitnessMatches` states the
router sum on them. -/
def routedColumn (c : Fin 448) : Prop :=
  c.val ≤ Lane.rightKeyBitColumn ∨ 64 ≤ c.val

/-- The halt variant that the public panic bit $\Pi$ selects (`FinalRowHalts`): `EBREAK` for
$\Pi=1$, `SUCCESS` for $\Pi=0$. -/
def haltVariant (panic : Bool) : Variant := if panic then .EBREAK else .SUCCESS

/-- Bytecode row `k` has dense `rv64i` variant `v`: its public `Variant` indicator is set at
the selector of `v` in `Configuration.rv64i.variants`. -/
def SelectsVariant (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (k : Fin (2 ^ logKBytecode widths)) (v : Variant) : Prop :=
  ∃ q : Fin (2 ^ 6), pub.variant k q = true ∧ Configuration.rv64i.variants[q.val]? = some v

/-- Bytecode row `k` has dense variant `v` of `cfg`: its public `Variant` indicator is set at the
selector of `v` in `cfg.variants`. -/
def Configured.SelectsVariant (cfg : Configuration) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (k : Fin (2 ^ logKBytecode widths)) (v : Variant) : Prop :=
  ∃ q : Fin (2 ^ 6), pub.variant k q = true ∧ cfg.variants[q.val]? = some v

/-- `SelectsVariant` is the configured predicate at `Configuration.rv64i`. -/
theorem selectsVariant_iff (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (k : Fin (2 ^ logKBytecode widths)) (v : Variant) :
    SelectsVariant widths pub k v ↔ Configured.SelectsVariant .rv64i widths pub k v := Iff.rfl

/-- The XOR of the names of the registers that a register indicator row sets, as a 5-bit word
(`FinalRowHalts`). On the indicator of one register it is that register's name. Rust's halt check
packs exactly this XOR for `rs1` and for `rs2`: each set selector lane of name $n\ge1$ toggles
$n\cdot2^{33}$ (`HaltSuccessor::columns` and `coefficient`,
`public/bytecode/halt.rs::coefficient`, `public/bytecode/halt.rs::columns`, with `OPERANDS_SHIFT`
$=33$ at `halt.rs::IMMEDIATE_SHIFT`, `halt.rs::OPERANDS_SHIFT`); name 0 adds nothing. -/
def registerXor (f : Fin (2 ^ 5) → Bool) : BitVec 5 :=
  (List.finRange (2 ^ 5)).foldl (fun acc u => if f u then acc ^^^ BitVec.ofNat 5 u.val else acc)
    0#5

/-- `registerXor` of the indicator row of register `r` is the name of `r`. Hence, on rows with
one-hot register indicators, the register condition of `FinalRowHalts` says
$\mathrm{rs1}=\mathrm{rs2}$. -/
theorem registerXor_indicator (r : Fin (2 ^ 5)) :
    registerXor (fun u => decide (u = r)) = BitVec.ofNat 5 r.val := by
  revert r
  decide +kernel

/-! ## The constraint entries -/

section Entries

variable {R : Type*} [CommRing R] {T : ℕ}

/-- **Lane rows.** At every cycle `j`, the lane witness of the Boolean table satisfies all 64
packed lane rows, `Lane.Holds (laneWitness boolBits widths pub lowestAddress j)`. `bits` must be the
0/1 embedding of a Boolean table `boolBits`. This is an ideal table property. Over
$\mathbb{F}_{2^{128}}$ the rows read $A[i,j]\,B[i,j]+C[i,j]=0$ for every row $i<64$ and cycle $j$,
where $A$, $B$ and $C$ are the lane factors `Tables.laneA`, `Tables.laneB` and `Tables.laneC` of
the routed witness (`Tables.laneResidual`). The verifier checks sum-check claims at random
points. Deriving `LaneRowsHold` from verifier acceptance needs a
probabilistic argument, and no Lean theorem does it. Over Rust's field with $\theta=X$ and under
`RoutedWitnessMatches`, Lean proves that the batch sum vanishes at every point exactly when
`LaneRowsHold` holds
(`Protocol/Correspondence/SpartanOuter.lean::SpartanOuter.laneRowsHold_iff_sum_summand_eq_zero`).
On bit inputs the field rows hold exactly when `Lane.Holds` holds for
the routed witness, because the coefficient encoding sends XOR to field addition and `F128`
multiplication to field multiplication, and $1,\theta,\ldots,\theta^4$ are linearly
independent (`laneRowsHold_iff_laneResidual`). `RoutedWitnessMatches` identifies the
routed witness with `laneWitness`, and `Lane.holds_witness_iff` gives the meaning of
`Lane.Holds` for one cycle (`Lane.CycleRelation`). Field `rows` of `IdealTrace`. Batches:
`spartan.outer` (`SpartanOuter`) and `router.slots` (`RouterShort`). Rust:
`stages/spartan/lane/spartan_outer.rs`, `claims/spartan_outer.rs`,
`stages/router/slots/lane.rs`, `claims/router_short_lane.rs`. -/
def LaneRowsHold (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Tables.ofBool (boolBits j c)) ∧
    ∀ j, Lane.Holds (laneWitness boolBits widths pub lowestAddress j)

/-- The routed-witness condition for a route tensor `route`: `bits` is the 0/1 embedding of a
Boolean table `boolBits`, and for every routed column `c` (`routedColumn`) and cycle `j` the
router sum with `route` reproduces the column of the lane witness. `RoutedWitnessMatches` is
this condition at the protocol's tensor; the facts in `Constraints/Encoding.lean` hold for every
tensor. -/
def RoutedWitnessMatchesWith (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64)
    (route : Tables.RouteTensor) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Tables.ofBool (boolBits j c)) ∧
    ∀ c, routedColumn c → ∀ j,
      Tables.routedWitness widths bits pub route c j =
        Tables.ofBool ((laneWitness boolBits widths pub lowestAddress j).column c.val)

/-- **Routed witness.** `bits` is the 0/1 embedding of a Boolean table `boolBits`, and for every
routed column `c` (`routedColumn`) and cycle `j` the router sum reproduces the column of the
lane witness: $Z[c,j]=\mathrm{laneWitness}(j).\mathrm{column}(c)$, with the Lean Boolean
embedded as 0 or 1. Here $Z$ is the routed witness `Tables.routedWitness`,
$Z[c,j]+[c=1]=\sum_r\sum_{s,h}\mathrm{Route}_r[c,s,h]\,\mathrm{Source}_r[s,j]\,
\mathrm{Select}_r[h,j]$, summed over the five routers $r$, their source bits $s$ and selector
indices $h$ (`Tables.source`, `Tables.select`). The tensor is the lane route tensor of the
layout and the lowest address, `Routes.laneRoute` (Rust `RouteTensors::lane`).
`Tests/Protocol/Routes.lean` compares each router's entry count, index ranges and fingerprint
at the sample layouts and two extra layouts with a RAM chunk of width 2. The `lean` CI job
also compares the entries individually (`check-routes`). Lean proves the pointwise invariant
over $\mathbb F_2$ for a Boolean table with one-hot constraint chunks and a `StoresRow`
witness at each selected bytecode index
(`Protocol/Routes/Correct/Matches.lean::routedWitnessMatches_of_rows`).
Batch `router.slots` reduces sampled lane-factor claims to five router-fold claims
(`crates/binary-jolt-verifier/src/claims/router_short_lane.rs::RouterShortLaneSymbolic`).
Batch `router.cycles` reduces those folds. Lean has no probabilistic proof deriving the
pointwise invariant from verifier acceptance. -/
def RoutedWitnessMatches (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64) :
    Prop :=
  RoutedWitnessMatchesWith widths bits pub lowestAddress (Routes.laneRoute widths lowestAddress.toNat)

/-- **One-hot chunks.** For every chunk `c` of `Layout.constraintChunks widths` (the bytecode
chunks, the RAM chunks and the two position chunks, in Rust's `Layout::chunks()` order) and
every cycle `j`, the restored vector $e_c[j]$ is the indicator vector of one digit. The
restored vector (`Tables.mirrorChunk`) has the chunk's stored indicators at the digits
$v\ge1$ and one plus their sum at digit zero. `chunksOneHot_iff_mirrorResidual` shows that
this is equivalent to every chunk's residual being the zero polynomial. The `ChunkMirror`
member of `reduce.cycles` checks a weighted combination of residuals at sampled points
(`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic`). -/
def ChunksOneHot (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) : Prop :=
  ∀ (c : Fin (Layout.constraintChunks widths).length) (j : Fin T),
    ∃ v, ∀ w, Tables.mirrorChunk widths bits c w j = if w = v then 1 else 0

/-- **Position selected.** At every cycle the two position chunks select one digit each,
$d_0$ and $d_1$, given here as the low and high three bits of a decoded position $d_0+8d_1$
below 64: $\mathrm{Pos}_0[w,j]=[w=d_0]$ and $\mathrm{Pos}_1[w,j]=[w=d_1]$ (`Tables.posTable`).
The bound below 64 is the whole of the protocol's bound on the position at this entry: in
batch `router.cycles` the position tables enter only as the one-hot chunk factors `PosRa0` and
`PosRa1` of the Shift, Memory and Compare selectors (the output fields at
`claims/router_cycle.rs::RouterCycleShiftOutputClaims`,
`claims/router_cycle.rs::RouterCycleMemoryOutputClaims`,
`claims/router_cycle.rs::RouterCycleCompareOutputClaims`, the products at
`router_cycle.rs::RouterCycleShiftSymbolic::output_expression`,
`router_cycle.rs::RouterCycleMemorySymbolic::output_expression`,
`router_cycle.rs::RouterCycleCompareSymbolic::output_expression`), and the two three-bit digits
bound the decoded position only by six bits. Tighter limits by access width or shift kind come from
the lane rows: the control word of `LaneRowsHold` requires the low $\log_2 n$ offset bits to vanish
for an access of $n$ bytes, and equates `Pos` with the low six bits of `Rs1 ⊕ Imm` (the low five
bits, zero-extended, for word shifts) (`crates/binary-jolt-arith/src/decode.rs::SHIFT_RS2`,
`crates/binary-jolt-arith/src/decode.rs::SHIFT_RS2_W`,
`crates/binary-jolt-arith/src/decode.rs::ALIGN_2`,
`crates/binary-jolt-arith/src/decode.rs::ALIGN_4`,
`crates/binary-jolt-arith/src/decode.rs::ALIGN_8`, `crates/binary-jolt-arith/src/decode.rs::shift`,
`crates/binary-jolt-arith/src/decode.rs::access`). The honest witness writes the position as the
access offset, the masked shift amount or the top differing key bit
(`crates/binary-jolt-arith/src/cycle.rs::sheet_row_with_parts`).
`positionSelected_of_oneHot` combines the two one-hot position chunks of a Boolean table
to give this position in its field embedding. -/
def PositionSelected (bits : Fin T → Fin 256 → R) : Prop :=
  ∀ j : Fin T, ∃ pos : Fin (2 ^ 6), ∀ w : Fin (2 ^ 3),
    Tables.posTable bits 0 w j = (if w = Tables.slice pos 0 3 then 1 else 0) ∧
      Tables.posTable bits 1 w j = (if w = Tables.slice pos 3 3 then 1 else 0)

/-- **RAM word selected.** At every cycle `j` the RAM chunks select one word index
$k_j<K=2^a$, where $a$ is the number of RAM address bits (`logKRam widths`): the RAM address
product is its indicator, $\mathrm{RamRa}[k,j]=[k=k_j]$ (`Tables.ramRa`). Batch: `reduce.cycles`
(`ChunkMirror` and `RamRaProduct`). Rust: `claims/chunk_mirror.rs`,
`claims/ram/ra_product.rs`. -/
def RamWordSelected (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) : Prop :=
  ∀ j : Fin T, ∃ k : Fin (2 ^ logKRam widths), ∀ k',
    Tables.ramRa widths bits k' j = if k' = k then 1 else 0

/-- **Bytecode row selected.** At every cycle `j` the bytecode chunks select one public row
$k_j$, and every fetched field is the public row function at that row:
$\sum_k\mathrm{BcRa}[k,j]f(k)=f(k_j)$ for every $f$, where $\mathrm{BcRa}$ is the bytecode
address product `Tables.bcRa` (`Tables.fetch`). Taking $f$ an indicator shows that this is
$\mathrm{BcRa}[k,j]=[k=k_j]$. The control bit of `LaneRowsHold` requires the selected row to be
valid. `bytecodeRowSelected_bytecodeIndex` derives the selection from one-hot bytecode chunks
at the cycle of a Boolean table. Rust reduces the sampled fetched-field claims through
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic` and
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleSymbolic`. -/
def BytecodeRowSelected (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) : Prop :=
  ∀ j : Fin T, ∃ k : Fin (2 ^ logKBytecode widths), ∀ f : Fin (2 ^ logKBytecode widths) → R,
    Tables.fetch widths bits f j = f k

/-- **Register reads.** At every cycle the fetched register indicators select one register
each, $r_1$, $r_2$ and $r_d$, and the three read words are the values of those registers before
the cycle in the register history `Tables.regVal`: $\mathrm{Rs1}[i,j]=\mathrm{RegVal}[r_1,i,j]$,
$\mathrm{Rs2}[i,j]=\mathrm{RegVal}[r_2,i,j]$ and $\mathrm{RdPre}[i,j]=\mathrm{RegVal}[r_d,i,j]$.
Batch `memory.read` checks the indicator-weighted form
$\mathrm{Rs1}[i,j]=\sum_u\mathrm{Rs1Ra}[u,j]\mathrm{RegVal}[u,i,j]$ (and likewise `Rs2`,
`RdPre`; `crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::input_expression`,
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::output_expression`).
`Tables.rs1`, `Tables.rs2` and `Tables.rdPre` are defined as these sums. Under one-hot indicators
the decoded form therefore holds for every table, and `RegisterReads` is equivalent to the
one-hotness of the three indicators (`registerReads_iff_oneHot`). The one-hot shape is what the
public rows give a valid fetched row. The codec writes one lane per nonzero register name, set at
the operand (`crates/binary-jolt-arith/src/codec.rs::encode`). The verifier reconstructs the
register-0 indicator as `Valid` minus these lanes
(`crates/binary-jolt-verifier/src/public/bytecode.rs::from_columns`), so every valid
row has one selector per operand. An absent operand is register 0
(`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`). Only an invalid row has zero
indicators, since the codec writes it as an all-zero row (`codec.rs::encode`), and an honest trace
never fetches one: padding repeats the terminal halt row, which is valid: the stall cycle executes
the `SUCCESS` or `EBREAK` row at the final PC (`crates/binary-jolt-arith/src/cycle.rs::stall`),
which `seal` builds (`crates/binary-jolt-trace/src/adapt.rs::seal`) and the trace repeats up to the
padded length (`adapt.rs::Adapter::into_execution`). Hence `RegisterReads` does not
reject an honest trace; the control bit of `LaneRowsHold` excludes invalid rows. Batches:
`router.cycles` (the read-word claims), `memory.read` (`RegistersReadChecking`), `memory.value`
(`RegistersValEvaluation`) and `memory.bytecode` (the register-indicator terms). Rust:
`claims/registers_read_checking.rs`, `claims/val_evaluation.rs`,
`stages/memory/read/registers_read_checking.rs`, `stages/memory/value/val_evaluation.rs`. -/
def RegisterReads (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j : Fin T, ∃ r₁ r₂ rd : Fin 32,
    (∀ u, Tables.rs1Ra widths bits pub u j = if u = r₁ then 1 else 0) ∧
    (∀ u, Tables.rs2Ra widths bits pub u j = if u = r₂ then 1 else 0) ∧
    (∀ u, Tables.rdWa widths bits pub u j = if u = rd then 1 else 0) ∧
    ∀ i, Tables.rs1 widths bits pub i j = Tables.regVal widths bits pub r₁ i j ∧
      Tables.rs2 widths bits pub i j = Tables.regVal widths bits pub r₂ i j ∧
      Tables.rdPre widths bits pub i j = Tables.regVal widths bits pub rd i j

/-- **Register write.** At every cycle `j`, register zero holds zero,
$\mathrm{RegVal}[0,i,j]=0$, and when a next cycle exists the destination register after the
write holds the write word $\mathrm{RdPre}[i,j]\oplus(1+\mathrm{Store}[j])\mathrm{Inc}[i,j]$:
$\sum_k\mathrm{RdWa}[k,j]\mathrm{RegVal}[k,i,j+1]=\mathrm{RdPre}[i,j]+(1+\mathrm{Store}[j])
\mathrm{Inc}[i,j]$. The tables are the register history `Tables.regVal`, the fetched
destination indicator `Tables.rdWa` and store flag `Tables.store`, the old destination word
`Tables.rdPre` and the committed increment `Tables.incTable`. The same write word is
`laneBase`'s `rdWriteValue`. Batches: `router.cycles` (the Variant route of the write
word), `memory.value` (`RegistersValEvaluation`) and `memory.bytecode` (the destination
and store terms). Rust: `claims/router_cycle.rs`, `claims/val_evaluation.rs`,
`claims/bytecode_read.rs`. -/
def RegisterWrite (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j : Fin T, (∀ i, Tables.regVal widths bits pub 0 i j = 0) ∧
    ∀ (h : j.val + 1 < T) (i : Fin 64),
      ∑ k : Fin 32, Tables.rdWa widths bits pub k j * Tables.regVal widths bits pub k i ⟨j.val + 1, h⟩ =
        Tables.rdPre widths bits pub i j + (1 + Tables.store widths bits pub j) * Tables.incTable bits i j

/-- **RAM access.** At every cycle `j` the RAM chunks select one word index $k_j<K$ (as in
`RamWordSelected`), the read word is that word's value before the cycle,
$\mathrm{RamRead}[i,j]=\mathrm{RamVal}[k_j,i,j]$ (`Tables.ramRead`, `Tables.ramVal`), and when
a next cycle exists the update XORs $\mathrm{Store}[j]\mathrm{Inc}[i,j]$ into word $k_j$ and
leaves the other words fixed. Batches: `router.cycles` (the read-word claim), `memory.read`
(`RamReadChecking`), `memory.value` (`RamValEvaluation`) and `reduce.cycles`
(`RamRaProduct`). Rust: `claims/ram/read_checking.rs`,
`claims/val_evaluation.rs`, `claims/ram/ra_product.rs`. -/
def RamAccess (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j : Fin T, ∃ k : Fin (2 ^ logKRam widths),
    (∀ k', Tables.ramRa widths bits k' j = if k' = k then 1 else 0) ∧
    ∀ i, Tables.ramRead widths bits pub i j = Tables.ramVal widths bits pub k i j ∧
      ∀ (h : j.val + 1 < T) (k' : Fin (2 ^ logKRam widths)),
        Tables.ramVal widths bits pub k' i ⟨j.val + 1, h⟩ = Tables.ramVal widths bits pub k' i j +
          if k' = k then Tables.store widths bits pub j * Tables.incTable bits i j else 0

/-- **PC successor.** The shifted PC column equals `NextPC`, with the final PC after the last
cycle: $\sum_{\ell}[\ell=j+1]\mathrm{PC}[i,\ell]=\mathrm{NextPC}[i,j]+[j=T-1]\mathrm{final}_i$
for every bit $i$ and cycle $j$ (`Tables.pc`, `Tables.nextPC`, and $\mathrm{final}$ the declared
final PC `pub.final`). This is the Boolean form of the identity that batch `memory.bytecode` uses,
$\sum_{j<T}\mathrm{next}(r_3,j)\mathrm{PC}(p,j)=\mathrm{NextPC}(p,r_3)+\mathrm{eq}(r_3,T-1)
\mathrm{lift}(\mathrm{final},p)$, where $r_3$ is the cycle point at the end of batch
`router.cycles`, $p$ is the bit point, $\mathrm{next}(x,y)$ is the weight that is $[y=x+1]$ on
Boolean inputs (`Protocol.next`) and $\mathrm{lift}(U,p)=\sum_{i<64}\mathrm{eq}(p,i)U_i$
(`Protocol.lift`). In characteristic two it holds for every table by the definition of
`Tables.nextPC` (`pcSuccessor_holds`); batch `memory.bytecode` checks the prover's `NextPC` claim
against it. Batches: `router.cycles` (the `NextPC` claim), `memory.bytecode` (the next term) and
`reduce.cycles` (`BytecodeReadCycle`). Rust: `claims/bytecode_read.rs`,
`stages/memory/bytecode/verify.rs`, `stages/reduce/cycles/bytecode_read_cycle.rs`. -/
def PcSuccessor (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ (i : Fin 64) (j : Fin T),
    ∑ l : Fin T, (if l.val = j.val + 1 then 1 else 0) * Tables.pc widths bits pub i l =
      Tables.nextPC widths bits pub i j + if j.val + 1 = T then Tables.wordBit pub.final i else 0

/-- **Entry PC.** The PC fetched at cycle zero is the entry PC:
$\mathrm{PC}[i,0]=\mathrm{entry}_i$ for every bit `i` (`Tables.pc`, `pub.entry`). It is stated
on the protocol trace of $2^{\mathit{logT}}$ cycles at the cycle-zero index, which always exists.
Hence it never holds vacuously. Field `entry` of `IdealTrace`. Batches: `memory.bytecode` (the entry
term) and `reduce.cycles` (`BytecodeReadCycle`). Rust: `claims/bytecode_read.rs`,
`stages/reduce/cycles/bytecode_read_cycle.rs`. -/
def EntryPc {logT : ℕ} (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ i, Tables.pc widths bits pub i ⟨0, Nat.two_pow_pos logT⟩ = Tables.wordBit pub.entry i

/-- **Final row halts.** The PC range fits (`PublicRows.PcRangeFits`, Rust `check_aperture` at
`stages/memory/bytecode/bytecode_read.rs::new`), and the checked final row `PublicRows.finalRow`
(Rust `check_final_pc`, `crates/binary-jolt-verifier/src/statement.rs::check_final_pc`, called at
`stages/memory/bytecode/bytecode_read.rs::new`) exists and is a valid bytecode row whose variant is
the halt that the public panic bit selects (`haltVariant`), whose low 32 immediate bits are zero,
and whose source register names have equal XORs (`registerXor`). These are the three parts of
`HaltSuccessor::matches_encoded` (`public/bytecode/halt.rs::matches_encoded`), which requires the
packed value $[\mathrm{halt}]\oplus 2\,\mathrm{imm}_{<32}\oplus
2^{33}(\mathrm{rs1}\oplus\mathrm{rs2})$ to be 1 (`public/bytecode/halt.rs::IMMEDIATE_SHIFT`,
`public/bytecode/halt.rs::OPERANDS_SHIFT`, `public/bytecode/halt.rs::variant`,
`public/bytecode/halt.rs::recipe`, `public/bytecode/halt.rs::row_value`,
`public/bytecode/halt.rs::columns`); `check_public_halt` applies it at the final row
(`stages/memory/bytecode/verify.rs::check_public_halt`). The codec writes those lanes from the same
row fields as `PublicRows.imm`, `rs1Ra` and `rs2Ra`
(`crates/binary-jolt-arith/src/codec.rs::encode`). The same index gives `EqFinal` in `Semantics`,
and `PublicRows.pc_finalRow` shows that its PC is the final PC. This is a check on the public data
only; the final PC enters the trace as the last successor word of `PcSuccessor`. Batches:
`memory.bytecode` (the `kappa` term that checks that the final row is valid, and
`check_public_halt`) and `reduce.cycles` (`BytecodeReadCycle`). Rust:
`stages/memory/bytecode/verify.rs`, `claims/bytecode_read.rs`, `statement.rs`. -/
def FinalRowHalts (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (panic : Bool) :
    Prop :=
  pub.PcRangeFits ∧ ∃ f : Fin (2 ^ logKBytecode widths),
    pub.finalRow = some f ∧ pub.valid f = true ∧ SelectsVariant widths pub f (haltVariant panic) ∧
      (pub.imm f).setWidth 32 = 0#32 ∧ registerXor (pub.rs1Ra f) = registerXor (pub.rs2Ra f)

/-- **Outputs agree.** The final RAM agrees with the public I/O words under the I/O mask: for
every word `k` and bit `i`, $\mathrm{IoMask}[k](\mathrm{RamFinal}[k,i]+\mathrm{ValIo}[k,i])=0$
(`Tables.ioMask`, `Tables.ramFinal`, `Tables.valIo`). Field `outputs` of `IdealTrace`.
Batches: `memory.read` (`RamOutputCheck`) and `memory.value` (`RamValEvaluation`). Rust:
`claims/ram/output_check.rs`, `claims/val_evaluation.rs`. -/
def OutputsAgree (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ (k : Fin (2 ^ logKRam widths)) (i : Fin 64),
    Tables.ioMask widths pub k * (Tables.ramFinal widths bits pub k i + Tables.valIo widths pub k i) = 0

/-- **Initial memory.** At cycle zero every register holds zero and every RAM word holds its
public initial value $M_0[k]$ (`Tables.initialRam`). It holds for every table by the
definitions of `Tables.regVal` (zero genesis term) and `Tables.ramVal`
(`initialMemory_holds`). Rust constructs $M_0$ from the image and input words with zero
elsewhere. The `memory.value` batch uses those public initial values in its history equations
(`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`). -/
def InitialMemory (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j : Fin T, j.val = 0 →
    (∀ k i, Tables.regVal widths bits pub k i j = 0) ∧
      ∀ k i, Tables.ramVal widths bits pub k i j = Tables.initialRam widths pub k i

/-- **Bits Boolean.** Every committed entry, spare columns included, is 0 or 1. No batch
checks it: it is the commitment premise. Rust: the bit-table commitment,
`crates/binary-jolt-verifier/src/commitment.rs` and `whir/`. -/
def BitsBoolean (bits : Fin T → Fin 256 → R) : Prop :=
  ∀ j c, bits j c = 0 ∨ bits j c = 1

/-- **Column claims correct.** At the terminal cycle point $r_6$ of batch `reduce.cycles`, the
claimed row `claimedRow` holds the true evaluations of all `Layout.width = 256` committed columns:
$\mathit{claimedRow}[y]=\mathrm{Bits}(y,r_6)=\sum_{j<T}\mathrm{eq}(r_6,j)\mathrm{Bits}[j,y]$, where
$\mathrm{Bits}[j,y]$ is column `y` at cycle `j` (`Tables.column`) and $\mathrm{eq}$ is
`Protocol.eq`. By linearity, the functionals that the verifier computes from `claimedRow` at $r_6$
are then the true evaluations: each chunk evaluation $A_c(u,r_6)$ (`Protocol.chunkEval` on the
chunk's columns of `claimedRow`), and the five `BitsReduction` functionals `VariantBits`,
$\mathrm{Pos}_0$, $\mathrm{Pos}_1$, `SB` and `Inc`. This needs $T=2^{\mathit{logT}}$. Hence the
table is indexed by `Fin (2 ^ logT)`. The claimed row enters at `reduce.cycles`
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`).
The final opening authenticates folded partial evaluations
(`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` and
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`). This ideal entry asserts the
equality for each individual column. -/
def ColumnClaimsCorrect {logT : ℕ} (bits : Fin (2 ^ logT) → Fin 256 → R) (r₆ : Fin logT → R)
    (claimedRow : Fin Layout.width → R) : Prop :=
  ∀ y : Fin Layout.width,
    claimedRow y = ∑ j : Fin (2 ^ logT), Protocol.eq r₆ (Protocol.bits j) * Tables.column bits j y.val

end Entries

end BinaryJoltQed.Protocol
