import BinaryJoltQed.Exec.Defs.Chunks
import BinaryJoltQed.Exec.Defs.SparseIo

/-!
# The register and RAM scan and the state openings

The runtime side of the register and RAM states (`Protocol/Tables/States.lean`): the register
and RAM scan and the state openings, with no Mathlib. `ramSupport` gives the RAM words a cycle
selects. `step` gives a cycle's reads and then XORs the increment into the RAM support under
`Store` and into the registers of the fetched `RdWa` mask otherwise. `stateBefore` (used only by
the proofs) is the state before a cycle, and `scan` is one pass over the cycles with one state.
`nextPcs` gives each cycle's next PC, `prefixDot` a prefix-sum dot product and `cycleDot` a
dot product over the cycles. The openings are
`openRegVal` and `openRamVal` (prefix sums over the cycles, without the scan), `openRamFinal`
and the dispatch `openStates`. `Exec/States.lean` proves the scan equal to the spec's tables and
`Exec/StateOpenings.lean` proves each opening equal to `specOpening` of its spec table.

In detail:

- `ramSupport inp j`: the RAM words that cycle `j` selects, the product of the restored supports
  of the RAM chunks. A chunk with stored digits 1 and 2 set has support $\{0,1,2\}$, because
  digit 0's entry is one plus the parity of the stored indicators; nothing assumes a chunk is
  one-hot.
- `step inp st j`: the words cycle `j` reads from the state `st` (`Reads`), and the state after
  it: under `Store` the increment $\mathrm{Inc}_j$ is XORed into every word of the RAM support,
  otherwise into every register of the fetched `RdWa` mask.
- `stateBefore inp j`: `j` steps from the initial state (32 zero registers and the public
  initial RAM $M_0$). It exists only in the proofs.
- `scan inp`: one pass over the $T$ cycles with one state and no snapshots, returning the $T$
  read records and the final state. The initial RAM array comes from `Inputs`, which still holds
  it, so the first store copies it once; after that every update is in place.
- `openStates`: the openings of `rs1Value`, `rs2Value`, `rdPreValue`, `ramReadValue` and
  `nextPC` (word tables of the scanned reads and of the next fetched PC), of `registersVal` and
  `ramVal` (by prefix sums over the cycles, without the scan; `ramVal` adds the RAM protection
  term) and of `ramFinal` (the final RAM words of the scan).
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## The scan -/

/-- The 32 register words and the $2^a$ RAM words. -/
structure State where
  /-- The register words. -/
  regs : Array UInt64
  /-- The RAM words. -/
  ram : Array UInt64

/-- The words one cycle reads from the state before it. -/
structure Reads where
  /-- $\mathrm{Rs1}$: the XOR of the registers of the `Rs1Ra` mask. -/
  rs1 : UInt64
  /-- $\mathrm{Rs2}$: the XOR of the registers of the `Rs2Ra` mask. -/
  rs2 : UInt64
  /-- $\mathrm{RdPre}$: the XOR of the registers of the `RdWa` mask. -/
  rdPre : UInt64
  /-- $\mathrm{RamRead}$: the XOR of the RAM words of the RAM support. -/
  ramRead : UInt64
  deriving Repr, Inhabited, DecidableEq

variable {α : Type}

/-- The RAM words that cycle `j` selects: the product of the restored RAM chunk supports. -/
def ramSupport (inp : Inputs α) (j : Nat) : List Nat :=
  supportRows inp.committed j inp.widths.ramChunks

/-- The registers of a 32-bit selector mask. -/
def maskRegs (m : UInt64) : List Nat := (List.range 32).filter (bitOf m)

/-- XOR `x` into the words `ks` of `a`. -/
def xorInto (ks : List Nat) (x : UInt64) (a : Array UInt64) : Array UInt64 :=
  ks.foldl (fun a k => a.modify k (· ^^^ x)) a

/-- The initial state: zero registers and the public initial RAM. -/
def initialState (inp : Inputs α) : State := ⟨Array.replicate 32 0, inp.pub.initialRam⟩

/-- The reads of cycle `j` from `st`, and the state after cycle `j`. The increment
$\mathrm{Inc}_j$ is word 0 of the committed row. -/
def step (inp : Inputs α) (st : State) (j : Nat) : Reads × State :=
  let row := fetchRow inp j
  let ks := ramSupport inp j
  let reads : Reads :=
    { rs1 := xorWords (maskRegs row.rs1Ra) (st.regs[·]!)
      rs2 := xorWords (maskRegs row.rs2Ra) (st.regs[·]!)
      rdPre := xorWords (maskRegs row.rdWa) (st.regs[·]!)
      ramRead := xorWords ks (st.ram[·]!) }
  let inc := inp.committed.word j 0
  (reads, if row.store then { st with ram := xorInto ks inc st.ram }
    else { st with regs := xorInto (maskRegs row.rdWa) inc st.regs })

/-- The state before cycle `j`: `j` steps from the initial state. -/
def stateBefore (inp : Inputs α) : Nat → State
  | 0 => initialState inp
  | j + 1 => (step inp (stateBefore inp j) j).2

/-- `n` cycles of the scan from cycle `j`, appending the reads to `acc`. -/
def scanFrom (inp : Inputs α) : Nat → Nat → Array Reads → State → Array Reads × State
  | 0, _, acc, st => (acc, st)
  | n + 1, j, acc, st =>
    let r := step inp st j
    scanFrom inp n (j + 1) (acc.push r.1) r.2

/-- The scan: the reads of the $T$ cycles and the final state. -/
def scan (inp : Inputs α) : Array Reads × State :=
  scanFrom inp (2 ^ inp.logT) 0 (Array.mkEmpty (2 ^ inp.logT)) (initialState inp)

/-! ## Openings -/

section Openings

variable [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- `n` cycles from `j` of $\sum_j e_j\,(\mathrm{acc}+\sum_{\ell<j}w_\ell)$: `acc` holds the prefix
sum before cycle `j`, `tot` the sum so far. -/
def prefixDot (e : Array α) (w : Nat → α) : Nat → Nat → α → α → α
  | 0, _, _, tot => tot
  | n + 1, j, acc, tot => prefixDot e w n (j + 1) (acc + w j) (tot + e[j]! * acc)

/-- `n` cycles from `j` of $\sum_j e_j v_j$, added to `tot`. Cost: `n` multiplications and
additions, and `n` calls of `v`. -/
def cycleDot (e : Array α) (v : Nat → α) : Nat → Nat → α → α
  | 0, _, tot => tot
  | n + 1, j, tot => cycleDot e v n (j + 1) (tot + e[j]! * v j)

/-- The next PC of each cycle: the fetched PC of the next cycle, and the final PC at the last
one. -/
def nextPcs (inp : Inputs α) : Array UInt64 :=
  let rows := fetchRows inp
  Array.ofFn (n := 2 ^ inp.logT) fun j =>
    if j.val + 1 < 2 ^ inp.logT then rows[j.val + 1]!.pc else inp.pub.final

/-- The opening of `registersVal` at `u = (a, p, r)` ($5+6+t$ coordinates):
$\sum_j \mathrm{eq}(r,j)\sum_{\ell<j}w_\ell$ with
$w_\ell=[\neg\mathrm{Store}_\ell]\,\mathrm{lift}(\mathrm{Inc}_\ell,p)\sum_{k\in\mathrm{RdWa}_\ell}
\mathrm{eq}(a,k)$, $O(T)$ multiplications. -/
def openRegVal (inp : Inputs α) (u : Array α) : Option α :=
  if u.size = 5 + 6 + inp.logT then
    let eA := eqTable (u.extract 0 5)
    let tabs := liftTables (u.extract 5 11)
    let eR := eqTable (u.extract 11 u.size)
    let rows := fetchRows inp
    let w (l : Nat) : α :=
      if rows[l]!.store then 0
      else liftFast tabs (inp.committed.word l 0) * ((maskRegs rows[l]!.rdWa).map (eA[·]!)).sum
    some (prefixDot eR w (2 ^ inp.logT) 0 0 0)
  else none

/-- The opening of `ramVal` at `u = (a, p, r)` ($a+6+t$ coordinates), the RAM history plus the
protection term (`Tables.protectedRamVal`):
$\sum_j \mathrm{eq}(r,j)\bigl(I+\sum_{\ell<j}w_\ell\bigr)+\gamma\,C(a)\sum_j\mathrm{eq}(r,j)\,s_j$
with $I=\sum_k\mathrm{eq}(a,k)\,\mathrm{lift}(M_0[k],p)$, a fold over the $2^a$ initial words,
$w_\ell=[\mathrm{Store}_\ell]\,\mathrm{lift}(\mathrm{Inc}_\ell,p)\prod_c A_c(a^{(c)},\ell)$,
the chunk factors of `openRamRa`, $s_j=[\mathrm{Store}_j]\,\mathrm{lift}(\mathrm{Inc}_j,p)$, and
$C(a)$ the protected-word mask of `protectionMask` at `inp.protectedWords` with
$\gamma$ = `inp.points.γProtect`, as Rust opens `RamVal`
(`crates/binary-jolt-kernels/src/ram/protection.rs::Protection::new`).

The shape check sums the RAM chunk widths in $O(m_{\rm ram})$ steps. On admitted widths,
the opening takes $O(2^a + T + (1+U) S + P(a+1))$ field operations, where $S$ is the sum of
$2^{w_c}$ over the RAM chunks, $U$ is the number of fetched store cycles and $P$ is the number
of protected intervals. The initial fold visits $2^a$ words, the cycle equality table and two
cycle passes take $O(T)$ work, and `chunkTables` and each store cycle's `cycleClaim` take
$O(S)$ work. `protectionMask` takes $O(a+1)$ steps per interval. In addition, `fetchRows`
enumerates and folds the bytecode supports in $O(T\,2^b)$ word operations in the worst case,
where $b$ is the bytecode exponent. Chunk placement walks the width lists in
$O(m_{\rm ram}^2 + T m_{\rm bc}(m_{\rm ram}+m_{\rm bc}))$ steps. -/
def openRamVal (inp : Inputs α) (u : Array α) : Option α :=
  let a := inp.widths.logKRam
  if u.size = a + 6 + inp.logT then
    let tabs := liftTables (u.extract a (a + 6))
    let init := mle (u.extract 0 a) (Array.ofFn (n := 2 ^ a) fun k =>
      liftFast tabs (inp.pub.initialRam.getD k.val 0))
    let ts := chunkTables u inp.widths.ramChunks 0
    let eR := eqTable (u.extract (a + 6) u.size)
    let rows := fetchRows inp
    let w (l : Nat) : α :=
      if rows[l]!.store then liftFast tabs (inp.committed.word l 0) * cycleClaim inp.committed l ts
      else 0
    let s (l : Nat) : α := if rows[l]!.store then liftFast tabs (inp.committed.word l 0) else 0
    some (prefixDot eR w (2 ^ inp.logT) 0 init 0 + inp.points.γProtect *
      protectionMask (u.extract 0 a) inp.protectedWords * cycleDot eR s (2 ^ inp.logT) 0 0)
  else none

/-- The opening of `ramFinal` at `u = (a, p)` ($a+6$ coordinates): a fold over the $2^a$
final words lifted at `p`. -/
def openRamFinal (inp : Inputs α) (final : State) (u : Array α) : Option α :=
  let a := inp.widths.logKRam
  if u.size = a + 6 then
    let tabs := liftTables (u.extract a (a + 6))
    some (mle (u.extract 0 a) (Array.ofFn (n := 2 ^ a) fun k =>
      liftFast tabs final.ram[k.val]!))
  else none

/-- The state openings at a point `u`, from the scan result `sc` (`scan inp`): the read and
next-PC words on their 6 bit and `logT` cycle coordinates, and `registersVal`, `ramVal` and
`ramFinal`. `none` for a point of the wrong length and for every other id. -/
def openStates (inp : Inputs α) (sc : Array Reads × State) (v : VirtualPolynomial)
    (u : Array α) : Option α :=
  let word (masks : Array UInt64) : Option α :=
    if u.size = 6 + inp.logT then some (maskOpening 6 masks u) else none
  match v with
  | .rs1Value => word (sc.1.map (·.rs1))
  | .rs2Value => word (sc.1.map (·.rs2))
  | .rdPreValue => word (sc.1.map (·.rdPre))
  | .ramReadValue => word (sc.1.map (·.ramRead))
  | .nextPC => word (nextPcs inp)
  | .registersVal => openRegVal inp u
  | .ramVal => openRamVal inp u
  | .ramFinal => openRamFinal inp sc.2 u
  | _ => none

end Openings

end BinaryJoltQed.Exec
