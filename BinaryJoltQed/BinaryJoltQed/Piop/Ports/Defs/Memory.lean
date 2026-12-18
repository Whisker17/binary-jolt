import BinaryJoltQed.Piop.Ports.Defs.Records

/-!
# The memory identities of port records

The RAM read and value checks (`docs/book/src/04-families.md`) see a port
record through its addressed increments. Lane `ℓ` of port `π` adds $\Delta_\pi(\ell)$ to RAM word
$A_\pi + \ell$ at the record's cycle. Words add by XOR. This file states the identities that the
checks give.

* A Keccak or Xbigint port's input view sees RAM before the record's cycle, and its output view
  sees that RAM with the port's increment added. A straddle record has no views. It compares its
  committed old words with that RAM and derives its increments.
* The protection check bounds the summed increments of all records at a cycle. Each record then
  keeps protected words unchanged under one condition. At each cycle with records, the total
  number of records is odd and all their addressed increments agree.
* RAM after a cycle is RAM before it with the native increment and every port increment of the
  cycle added.

## Main definitions

* `Ram`, `PortAccess.InRam`, `PortRecord.InRam`: RAM by word index, and the bound of a port.
* `PortAccess.writeAt`, `PortRecord.writeAt`: the addressed increments of a record.
* `PortAccess.oldWord`, `PortAccess.newWord`: the words that the input and output views see.
* `PortRecord.HasViews`, `PortRecord.ViewsRam`: the records with virtual views, and those views.
* `PortRecord.ComparesRam`: the committed comparison of straddle records.
* `PortRecord.KeepsProtected`, `PortsKeepProtected`: protection per record and in aggregate.
* `portWrite`, `RamHistory`: the RAM history with port increments.
-/

namespace BinaryJoltQed.Piop.Ports

open BinaryJoltQed.Ext
open Rv64i (Word)

/-- RAM as a function from a word index, counted from the start of the RAM window, to the word
there. It is the RAM table $M$ of `RamValEvaluationSymbolic`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
abbrev Ram := ℕ → Word

/-- The RAM of a window of `m` words, with zero past the window. This adapter is Lean only. It
specializes `Ram` to the `Fin m` RAM of `Rv64i.State` and of `Piop.Straddle.ramHistory`. -/
def Ram.ofFin {m : ℕ} (ram : Fin m → Word) : Ram :=
  fun k => if h : k < m then ram ⟨k, h⟩ else 0

/-- A predicate on the words of a window of `m` words, false past the window. This adapter is Lean
only. It specializes a protection predicate on `Fin m`, such as `Protocol.ProtectedWord`. -/
def wordsOfFin {m : ℕ} (holds : Fin m → Prop) (k : ℕ) : Prop :=
  ∃ h : k < m, holds ⟨k, h⟩

/-! ## Bounds -/

/-- The port lies in a RAM of `K` words: $A_\pi + n - 1 < K$. The verifier checks it with the
carry `Ovf` of the base and `n - 1`. It skips a port of zero words, which therefore passes with any
base.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::FamilyLowering::active`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
def PortAccess.InRam (K : ℕ) (access : PortAccess) : Prop :=
  access.words = 0 ∨ access.base + access.words ≤ K

/-- Every port of a record lies in a RAM of `K` words.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
def PortRecord.InRam (K : ℕ) (record : PortRecord) : Prop :=
  ∀ access ∈ record.accesses, access.InRam K

/-! ## Addressed increments -/

/-- **The increment of a port at RAM word `k`**: $\Delta_\pi(k - A_\pi)$ when the port writes and
`k` is one of its words, and zero otherwise.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def PortAccess.writeAt (access : PortAccess) (k : ℕ) : Word :=
  if access.direction.writes = true ∧ access.base ≤ k ∧ k < access.base + access.words then
    access.increment (k - access.base)
  else 0

/-- **The increment of a record at RAM word `k`**: the XOR of the increments of its ports at
`k`. This is the record's share of the write table $\mathrm{WA}_P$ at word `k`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def PortRecord.writeAt (record : PortRecord) (k : ℕ) : Word :=
  record.accesses.foldl (fun sum access => sum ^^^ access.writeAt k) 0

/-- The old word $M$ of lane `ℓ` of a port, in the RAM before the record's cycle. An input view
sees this word. Only the port's `words` lanes have one.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView` -/
def PortAccess.oldWord (ram : Ram) (access : PortAccess) (lane : Fin access.words) : Word :=
  ram (access.base + lane)

/-- The new word $M + \Delta$ of lane `ℓ` of a port. An output view sees this word.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView` -/
def PortAccess.newWord (ram : Ram) (access : PortAccess) (lane : Fin access.words) : Word :=
  access.oldWord ram lane ^^^ access.increment lane

/-! ## The identities of one record -/

/-- Whether the record's ports have virtual views. Only the Keccak and Xbigint providers gather
their views from RAM. A straddle record compares committed old words and derives its increments
instead. It has no view claims.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortProvider` -/
def PortRecord.HasViews : PortRecord → Bool
  | .straddle _ => false
  | .keccak _ _ => true
  | .bigint _ _ => true

/-- **Port views**: the claimed words of the record's views are its RAM words. `input i ℓ` and
`output i ℓ` are the words that the input and output views of access `i` claim at lane `ℓ`. `ram`
is RAM before the record's cycle. A reading port's input view sees `PortAccess.oldWord` through
`RamPre`. A writing port's output view sees `PortAccess.newWord` through `RamPost`. The verifier
gathers these claims only for records with `PortRecord.HasViews`. Their reads have no other check.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def PortRecord.ViewsRam (ram : Ram) (record : PortRecord) (input output : ℕ → ℕ → Word) : Prop :=
  ∀ (i : Fin record.accesses.length) (lane : Fin record.accesses[i].words),
    (record.accesses[i].direction.reads = true →
      input i lane = record.accesses[i].oldWord ram lane) ∧
    (record.accesses[i].direction.writes = true →
      output i lane = record.accesses[i].newWord ram lane)

/-- **Committed comparison**: every old word that the record commits is the RAM word at its
index. `ram` is RAM before the record's cycle. Only straddle records commit old words. For the
other kinds this holds trivially, and `PortRecord.ViewsRam` states their reads.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortComparison` at `9780f8d31a` -/
def PortRecord.ComparesRam (ram : Ram) (record : PortRecord) : Prop :=
  ∀ entry ∈ record.committedOld, entry.2 = ram entry.1

/-- **Protected writes of one record**: the record's increment is zero at every protected word.
The verifier does not check this per record. It follows from `PortsKeepProtected` under one condition.
At each cycle with records, the total number of records is odd and all their addressed increments
agree.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def PortRecord.KeepsProtected (isProtected : ℕ → Prop) (record : PortRecord) : Prop :=
  ∀ k, isProtected k → record.writeAt k = 0

/-! ## RAM history -/

/-- **The port increment at word `k` and cycle `j`**: the XOR of the increments at `k` of the
records whose cycle is `j`. Summed over the families, this is $\mathrm{WA}[k, j]$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
def portWrite (records : List PortRecord) (cycle k : ℕ) : Word :=
  (records.filter fun record => record.cycle = cycle).foldl
    (fun sum record => sum ^^^ record.writeAt k) 0

/-- **Protected writes in aggregate**: at every cycle, the summed port increment is zero at every
protected word. The check sums the write shares of all families and separates words by a random
address point. Equal increments at two protected words therefore do not cancel.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
def PortsKeepProtected (isProtected : ℕ → Prop) (records : List PortRecord) : Prop :=
  ∀ cycle k, isProtected k → portWrite records cycle k = 0

/-- **The RAM history with port increments.** `ram j` is RAM before cycle `j`, and `native j k`
is the native increment $\mathrm{RamRa}[k, j] \cdot \mathrm{Store}(j) \cdot \mathrm{Inc}(j)$.
Each cycle adds its native increment and its port increments. Every port write is therefore
visible from the next cycle on.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression`,
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
structure RamHistory (initial : Ram) (native : ℕ → Ram) (records : List PortRecord)
    (ram : ℕ → Ram) : Prop where
  /-- RAM before cycle 0 is the initial RAM. -/
  start : ram 0 = initial
  /-- RAM before cycle `j + 1` adds the increments of cycle `j`. -/
  step : ∀ j k, ram (j + 1) k = ram j k ^^^ native j k ^^^ portWrite records j k

/-- Every Keccak and Xbigint record's views see RAM as it is before the record's cycle. `input r`
and `output r` are the claimed view words of record `r`. Straddle records have no view claims, and
`ComparesHistory` states their reads.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers` -/
def ViewsHistory (ram : ℕ → Ram) (records : List PortRecord)
    (input output : Fin records.length → ℕ → ℕ → Word) : Prop :=
  ∀ r : Fin records.length, records[r].HasViews = true →
    records[r].ViewsRam (ram records[r].cycle) (input r) (output r)

/-- Every record's committed old words match RAM as it is before the record's cycle.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortComparison` at `9780f8d31a` -/
def ComparesHistory (ram : ℕ → Ram) (records : List PortRecord) : Prop :=
  ∀ record ∈ records, record.ComparesRam (ram record.cycle)

end BinaryJoltQed.Piop.Ports
