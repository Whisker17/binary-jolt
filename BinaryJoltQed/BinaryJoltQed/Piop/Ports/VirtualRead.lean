import BinaryJoltQed.Piop.Ports.History

/-!
# Virtual port reads

A port family no longer commits the words it reads. The bridge registers RAM endpoints for the
family. Each endpoint names one source, `RamPre` or `RamPost`, carries a weight on the family's
records by port, lane and bit, and gets its own coefficient. The endpoints of one source add
into one gather for that source. A `RamPre` endpoint reads the word before the record's cycle. A
Keccak or Xbigint `RamPost` endpoint reads the port's output word, which is that word plus the
port's own increment (`PortAccess.readAfter`). A crossing family registers two independently
weighted `RamPre` endpoints, one per lane, and no `RamPost` endpoint, so its sums are read sums
only.

The weighted sums are linear in the weight, so the endpoints of one source combine into one sum
under the coefficient-weighted total of their weights.

This file defines the weighted sums over a family's committed records on a RAM history, and the
table of read weights by cycle and word that the RAM read check reduces.

## Main definitions

* `Epoch1.LaneWeights`: a weight by record, port, lane and bit.
* `Epoch1.laneSum`: the weighted bits of one word per record lane.
* `Epoch1.readSum`, `Epoch1.afterSum`, `Epoch1.incrementSum`: the sums on the word before, the
  word after and the increment.
* `Epoch1.inWeight`, `Epoch1.outWeight`: the weights of the input and output views.
* `Epoch1.readAddress`: the read weights by cycle, word and bit.

## Main results

`Piop/Ports/Proofs/VirtualRead.lean` states the split of the two endpoints into one read and one
increment sum, and the regrouping of both sums by cycle and word.
-/

namespace BinaryJoltQed.Piop.Ports.Epoch1

open scoped BigOperators
open Rv64i (Word)
open Straddle (wordBits)

/-- A weight of one family's records by record position, port, lane and bit.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetWeight` -/
abbrev LaneWeights (F : Type) := ℕ → ℕ → ℕ → ℕ → F

variable {F : Type} [CommRing F]

/-- The weighted bits of one word per record lane: the sum over every record `r`, port `p`, lane
below the port's word count and bit `z` of the weight times bit `z` of the word that `word`
assigns to the lane.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetGather::add_port_weight` -/
def laneSum (records : List CommittedRecord) (word : CommittedRecord → PortAccess → ℕ → Word)
    (w : LaneWeights F) : F :=
  ∑ r : Fin records.length, ∑ p : Fin records[r].accesses.length,
    ∑ lane ∈ Finset.range records[r].accesses[p].words, ∑ z ∈ Finset.range 64,
      w r p lane z * wordBits (word records[r] records[r].accesses[p] lane) z

/-- **The read sum**: the weights on the words the ports read before their records' cycles in
the RAM history `ram`. This is the true value of a `RamPre` endpoint, and of each lane endpoint
of a crossing family.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
def readSum (ram : ℕ → Ram) (records : List CommittedRecord) (w : LaneWeights F) : F :=
  laneSum records (fun record access lane => access.readBefore ram record.cycle lane) w

/-- The weights on the port-local output words: each port's read word plus its own increment.
This is the true value of a Keccak or Xbigint `RamPost` endpoint. It is not RAM after the cycle:
when another port or record of the same cycle writes the same word, the two differ.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
def afterSum (ram : ℕ → Ram) (records : List CommittedRecord) (w : LaneWeights F) : F :=
  laneSum records (fun record access lane => access.readAfter ram record.cycle lane) w

/-- The weights on the committed increments of the record lanes.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def incrementSum (records : List CommittedRecord) (w : LaneWeights F) : F :=
  laneSum records (fun _ access lane => access.increment lane) w

/-- **The input-view weight**: both endpoint weights under their coefficients, since the word
before the cycle enters both endpoints.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
def inWeight (aPre aPost : F) (pre post : LaneWeights F) : LaneWeights F :=
  fun r p lane z => aPre * pre r p lane z + aPost * post r p lane z

/-- **The output-view weight**: only the `RamPost` weight under its coefficient, since only the
word after the cycle contains the increment.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
def outWeight (aPost : F) (post : LaneWeights F) : LaneWeights F :=
  fun r p lane z => aPost * post r p lane z

/-- **The read weight at cycle `j`, word `k` and bit `z`**: the sum of the weights of every
record lane whose record names `j` and whose word is `k`. Summed over the families, this is the
read-address share $\mathrm{RA}_P[k, j]$ at the word-bit point.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def readAddress (records : List CommittedRecord) (w : LaneWeights F) (j k z : ℕ) : F :=
  ∑ r : Fin records.length, if records[r].cycle = j then
    ∑ p : Fin records[r].accesses.length,
      ∑ lane ∈ Finset.range records[r].accesses[p].words,
        if records[r].accesses[p].base + lane = k then w r p lane z else 0
  else 0

end BinaryJoltQed.Piop.Ports.Epoch1
