import ArkLib.ProofSystem.Spartan.SecondSumcheck
import BinaryJoltQed.Cycle.Straddle
import BinaryJoltQed.Piop.CubicCodec
import BinaryJoltQed.Piop.Straddle.Defs.Family
import BinaryJoltQed.Protocol.Tables.States

/-!
# Tables, oracles and opening values of the Zicclsm port protocols

A misaligned access whose bytes cross a word boundary (a *straddling* access) executes in one
cycle under Zicclsm. Its two RAM words are carried by a record of one of two families: the load
family `StraddleLoad` and the store family `StraddleStore`
(`docs/book/src/04-families.md`). Four protocols check the records against the
trace and against RAM:

* the straddle link hosted in the cycle router (`StraddleValues::members`);
* the draw of the protection address point $q$ when a port writer is occupied;
* the port-aware RAM read check of `memory.read`;
* the port-aware RAM value check of `memory.value`.

This file gives the data the four protocols share: the families, the record kind codes, the
columns that the prover attaches as oracles, the values the prover reports after Sum-check, and
the Sum-check codecs. Every column is a table over a Boolean cube with values in
$\mathbb{F}_{2^{128}}$, already evaluated at the word bit point $b$ where it is a lifted word.

## Main definitions

* `Family`: the two straddle families, loads before stores.
* `kindCode`, `kindCodeField`: the kind code $c_k$ of an access kind, as a number and as a field
  element.
* `FixedPoint`: the Sum-check challenges drawn so far.
* `tableValue`: the multilinear extension of a table at a point.
* `columnOracle`: oracle access to a family of columns through their multilinear extensions.
* `LinkColumn`, `ProtectionColumn`, `ReadColumn`, `ValueColumn`: the columns of each protocol.
* `LinkCoefficients`: the link coefficients $(\alpha_K, \alpha_A, \alpha_V)$.
* `ProtectionDraws`: the address point, protection coefficient and read folds.
* `RouterCells`, `LinkWire`: the shared router cells and the values the link's check reads.
* `ReadShape`, `ReadChallenges`, `ValueChallenges`: the public sizes and challenges of the read
  and value checks.
* `LinkOpenings`, `ReadOpenings`, `ValueOpenings`: the values the prover reports.
* `quadraticCodec`, `quarticCodec`: the compressed round formats of degrees two and four.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open Interactive OracleComp Sumcheck
open BinaryJoltQed.Bytecode BinaryJoltQed.Verifier.Transcript

/-- The kind code $c_k$: $1$ to $11$ over the load kinds and then the store kinds in catalogue
order, and $0$ for a kind that never straddles.
`crates/binary-jolt-arith/src/straddle.rs::kind_code` -/
def kindCode : AccessKind → ℕ
  | .LH => 1
  | .LHU => 2
  | .LW => 3
  | .LWU => 4
  | .LD => 5
  | .LOAD2_X0 => 6
  | .LOAD4_X0 => 7
  | .LOAD8_X0 => 8
  | .SH => 9
  | .SW => 10
  | .SD => 11
  | _ => 0

/-- The kind code as a field element: the element whose coefficient vector is the binary
expansion of the code, not the image of the code under the cast from `ℕ` (which in
characteristic two keeps only its parity).
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::kind_projection` -/
def kindCodeField (kind : AccessKind) : F128 :=
  BF128Ghash.ofBitVec (BitVec.ofNat 128 (kindCode kind))

/-- The Sum-check challenges drawn so far, in draw order, for a table in `variableCount` variables of
which `remaining` are still free. -/
abbrev FixedPoint (variableCount remaining : ℕ) :=
  {challenges : List F128 // challenges.length + remaining = variableCount}

/-- The fixed point before the first round: no challenge is drawn. -/
def FixedPoint.initial (variableCount : ℕ) : FixedPoint variableCount variableCount :=
  ⟨[], Nat.zero_add variableCount⟩

/-- Fixing the next free variable to `challenge` appends it to the fixed challenges. -/
def FixedPoint.append {variableCount remaining : ℕ} (challenge : F128)
    (fixed : FixedPoint variableCount (remaining + 1)) : FixedPoint variableCount remaining :=
  ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩

/-- The point of a fully fixed table: coordinate `i` is the `i`-th challenge, least significant
variable first. -/
def FixedPoint.point {variableCount : ℕ} (fixed : FixedPoint variableCount 0) : Fin variableCount → F128 :=
  Spartan.columnPoint fixed.val (Fin.elim0 : Fin 0 → F128)

/-- The value at `point` of the multilinear extension of `table`, whose index is read least
significant bit first. -/
def tableValue {variableCount : ℕ} (table : Fin (2 ^ variableCount) → F128)
    (point : Fin variableCount → F128) : F128 :=
  CompPoly.CMlPolynomialEval.eval (Vector.ofFn table) (Vector.ofFn point)

/-- Oracle access to the columns `Column → Fin (2 ^ variableCount) → F128`. A query names a column
and a point, and the answer is the value of that column's multilinear extension at the point. -/
@[reducible]
def columnInterface (Column : Type) (variableCount : ℕ) :
    OracleInterface (Column → Fin (2 ^ variableCount) → F128) where
  Query := Column × (Fin variableCount → F128)
  spec := (Column × (Fin variableCount → F128)) →ₒ F128
  answer tables query := tableValue (tables query.1) query.2

/-- The columns `Column → Fin (2 ^ variableCount) → F128` as an oracle that the prover attaches. -/
@[reducible]
def columnOracle (Column : Type) (variableCount : ℕ) : OracleBundle :=
  OracleBundle.of (Column → Fin (2 ^ variableCount) → F128) (columnInterface Column variableCount)

/-- The columns of the straddle link of one family, over the $t$ cycle variables. The word
columns are lifted at the word bit point $b$ ($\mathrm{lift}_b$, `Protocol.lift`).
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::LinkSource` -/
inductive LinkColumn where
  /-- The family's link weight $W_P(j)=\sum_g E(g)s(g)[\sigma(g)=j]$ at each cycle. -/
  | weight
  /-- The kind code $C(j)$ of the cycle's access kind, whether or not the access straddles, and
  $0$ for a kind that never straddles or a row with no access kind
  (`crates/binary-jolt-prover/src/stages/router/cycles/straddle.rs::StraddleCodes::new`). -/
  | code
  /-- The lifted relative RAM byte address $\mathrm{lift}_b(\mathrm{RamAddress}(j))$. -/
  | address
  /-- The lifted old destination value $\mathrm{lift}_b(\mathrm{RdPre}(j))$. -/
  | rdPre
  /-- The lifted native increment $\mathrm{lift}_b(\mathrm{Inc}(j))$, which only the load
  family's link reads. -/
  | inc
  deriving DecidableEq, Repr

/-- The columns of the joint protection residual $N(b,r_3)+C(k)\,\mathrm{WA}_{b,r_3}(k)$ over
the $a$ address variables, at the word bit point $b$ and the cycle point $r_3$. The read check's
coefficient of $\gamma$ tests native and port protection together
(`docs/book/src/07-soundness.md`). -/
inductive ProtectionColumn where
  /-- The native residual $N(b,r_3)=\sum_{k,j}\mathrm{eq}(r_3,j)\mathrm{RamRa}[k,j]C(k)
  \mathrm{Store}(j)\mathrm{Inc}(b,j)$, as a constant table. -/
  | native
  /-- The summed port write table
  $\mathrm{WA}_{b,r_3}(k)=\sum_P\sum_j \mathrm{eq}(r_3,j)\,\mathrm{WA}_P(k,b,j)$. -/
  | writes
  deriving DecidableEq, Repr

/-- The columns of the port-aware RAM read check over the $a + t$ address and cycle variables,
address variables first. The table index of address `k` and cycle `j` is $k + 2^a j$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
inductive ReadColumn (ports writers : ℕ) where
  /-- The native RAM read address one-hot $\mathrm{RamRa}[k,j]$. -/
  | ramRa
  /-- The protected RAM value $Z(k,b,j)=\mathrm{RamVal}(k,b,j)+\gamma C(k)\mathrm{Store}(j)
  \mathrm{Inc}(b,j)$ (`Tables.protectedRamVal`). -/
  | value
  /-- The read table $\mathrm{RA}_P$ of one reading port, with its comparison folds applied. -/
  | portRa (port : Fin ports)
  /-- The write table $\mathrm{WA}_P$ of one writing port at the bit point $b$. -/
  | portWa (writer : Fin writers)

/-- The columns of the port-aware RAM value check over the $t$ cycle variables, each already
evaluated at the address point $a_{\rm ram}$ and the bit point $b$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
inductive ValueColumn (writers : ℕ) where
  /-- The native RAM address one-hot at $a_{\rm ram}$, $\mathrm{RamRa}(a_{\rm ram}, j)$. -/
  | ramRa
  /-- The store indicator $\mathrm{Store}(j)$. -/
  | store
  /-- The cycle increment $\mathrm{Inc}(b, j)$. -/
  | inc
  /-- The write table $\mathrm{WA}_P(a_{\rm ram}, b, j)$ of one writing port. -/
  | portWa (writer : Fin writers)

/-- The three link coefficients $(\alpha_K, \alpha_A, \alpha_V)$ of one family, drawn as one
group of three.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws` -/
structure LinkCoefficients where
  /-- The kind coefficient $\alpha_K$. -/
  kind : F128
  /-- The address coefficient $\alpha_A$. -/
  address : F128
  /-- The value coefficient $\alpha_V$. -/
  value : F128

/-- The link coefficients of a drawn group of three, in draw order
(`StraddleDraws::draw_groups`). -/
def LinkCoefficients.ofVector (coefficients : Fin 3 → F128) : LinkCoefficients :=
  ⟨coefficients 0, coefficients 1, coefficients 2⟩

/-- The sizes of the port-aware read check: $a$ address bits, $t$ cycle bits, the number of
reading ports and the number of protected port writers. -/
structure ReadShape where
  /-- The number $a$ of RAM address bits (`Tables.logKRam`). -/
  addressBits : ℕ
  /-- The number $t$ of cycle bits. -/
  cycleBits : ℕ
  /-- The number of read tables $\mathrm{RA}_P$ (`RamReadCheckingSymbolic::port_reads`). -/
  ports : ℕ
  /-- The number of write tables $\mathrm{WA}_P$
  (`RamReadCheckingSymbolic::protected_port_writes`). -/
  writers : ℕ

/-- The public challenges of the port-aware read check.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts` -/
structure ReadChallenges (shape : ReadShape) where
  /-- The cycle point $r_3$ of the router claims. -/
  readCycle : Fin shape.cycleBits → F128
  /-- The protection address point $q$ (`RamReadPorts::draw_address`). -/
  protectAddress : Fin shape.addressBits → F128
  /-- The protection coefficient $\gamma$ (`RamProtection::draw`). -/
  protectCoefficient : F128

/-- The draws of the protection phase when a port writer is occupied, in draw order: the address
point $q$, the protection coefficient $\gamma$ and one read fold $\gamma_c$ per comparing family.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
structure ProtectionDraws (addressBits comparisons : ℕ) where
  /-- The protection address point $q$. -/
  address : Fin addressBits → F128
  /-- The protection coefficient $\gamma$. -/
  coefficient : F128
  /-- The read folds $\gamma_c$ (`RamReadPorts::draw_folds`). -/
  folds : Fin comparisons → F128

/-- The read check's challenges from the router's cycle point $r_3$ and the protection draws. -/
def ReadChallenges.ofDraws (shape : ReadShape) {comparisons : ℕ}
    (readCycle : Fin shape.cycleBits → F128)
    (draws : ProtectionDraws shape.addressBits comparisons) : ReadChallenges shape :=
  ⟨readCycle, draws.address, draws.coefficient⟩

/-- The public challenges of the port-aware value check.
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RamValEvaluation` -/
structure ValueChallenges (cycleBits : ℕ) where
  /-- The cycle point $r_4$ of the read check. -/
  readCycle : Fin cycleBits → F128
  /-- The coefficient $\gamma_V$ of the value claim. -/
  valueCoefficient : F128
  /-- The coefficient $\gamma_F$ of the final claim. -/
  finalCoefficient : F128
  /-- The protection weight $w=\gamma\,\tilde C(a_{\rm ram})$ that `memory.read` hands on. -/
  protectionWeight : F128

/-- The router's hosted straddle cells, shared by both families: the kind code and the relative
address. Rust writes them once, before the families' weights.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues` -/
structure RouterCells where
  /-- The kind code cell $C(r)$. -/
  code : F128
  /-- The relative address cell. -/
  address : F128

/-- The openings of one family's link at the final cycle point. Both families use the shared
cells, their own weight and the native $\mathrm{RdPre}$. Only a load needs $\mathrm{Inc}$.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues::matches_presence` -/
structure LinkWire (family : Family) where
  /-- The shared router cells. -/
  cells : RouterCells
  /-- The family's link weight. -/
  weight : F128
  /-- The native old destination value. -/
  rdPre : F128
  /-- The native increment for a load. For a store the domain is empty. -/
  inc : family = .load → F128

/-- The values one family's link term reads, as Rust's `StraddleValues::members` builds its
`source`: a store reads the increment as zero.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
structure LinkOpenings where
  /-- The kind code cell. -/
  code : F128
  /-- The relative address cell. -/
  address : F128
  /-- The family's link weight. -/
  weight : F128
  /-- The old destination value, from the native router. -/
  rdPre : F128
  /-- The native increment for a load, zero for a store. -/
  inc : F128

/-- The values the prover reports after the port-aware read check, at $(a_{\rm ram}, r_4)$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
structure ReadOpenings (ports writers : ℕ) where
  /-- $\mathrm{RamRa}(a_{\rm ram}, r_4)$. -/
  ramRa : F128
  /-- $Z(a_{\rm ram}, b, r_4)$, the opening `RamVal` at `RamReadChecking`. -/
  value : F128
  /-- $\mathrm{RA}_P(a_{\rm ram}, r_4)$ for each reading port. -/
  portRa : Fin ports → F128
  /-- $\mathrm{WA}_P(a_{\rm ram}, b, r_4)$ for each protected writer. -/
  portWa : Fin writers → F128

/-- The values the prover reports after the port-aware value check, at the final cycle point
$r_5$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
structure ValueOpenings (writers : ℕ) where
  /-- $\mathrm{RamRa}(a_{\rm ram}, r_5)$. -/
  ramRa : F128
  /-- $\mathrm{Store}(r_5)$. -/
  store : F128
  /-- $\mathrm{Inc}(b, r_5)$. -/
  inc : F128
  /-- $\mathrm{WA}_P(a_{\rm ram}, b, r_5)$ for each writer. -/
  portWa : Fin writers → F128

/-- The message format of a Sum-check round of degree two: the prover omits the linear
coefficient, which the verifier recovers from the running claim. -/
abbrev quadraticCodec : Codec F128 2 := Codec.omitCoeff 1

/-- The message format of a Sum-check round of degree four: the prover omits the linear
coefficient, which the verifier recovers from the running claim. -/
abbrev quarticCodec : Codec F128 4 := Codec.omitCoeff 1

end BinaryJoltQed.Piop.Straddle
