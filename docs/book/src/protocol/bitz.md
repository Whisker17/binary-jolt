# BitZ integer arithmetic

Binary Jolt proves integer arithmetic by reading committed bits as integers modulo a random prime,
with a multi-level refinement of [BitZ](https://eprint.iacr.org/2026/2141).
Every claim of the protocol lives in `F` = GF(2^128), where addition is XOR and a carry has no
meaning, yet RV64M multiplication and division and the modular arithmetic of Xbigint are integer
relations. BitZ bridges the two fields in five steps:

1. Each class of instruction states its semantics as rank-one integer equations
   \\(X \cdot Y = Z\\) in the bits of a record, with a bounded residual.
2. After the prover commits `Bits`, the verifier fixes a prime `q`.
3. Two sum-checks over \\(\mathbb F_q\\) reduce all equations to one linear query on bits.
4. Multi-level BitZ proves that query over `F` with committed partial sums, parity CRT and one
   product circuit.
5. Sum-checks over `F` prove the comparisons and decodings outside the equations, and a bridge
   turns every claim on virtual bits into claims on the trace and the record pointers.

Everything ends in linear claims on `Bits` and on one auxiliary table.

## Records and views

An M record commits one advice word `W` and a one-hot cycle pointer \\(\sigma\\). The word has width
\\(w = 64\\), or \\(w = 32\\) for `MULW`, `DIVW`, `DIVUW`, `REMW` and `REMUW`. Every other bit is a
virtual source read from the trace at cycle \\(\sigma\\): the operands \\(A = \mathrm{Rs1}\\) and
\\(B = \mathrm{Rs2}\\), the written result \\(O = \mathrm{RdPre} + \mathrm{Inc}\\), and flags that the
prover writes into trace columns a call cycle does not otherwise use (a zero flag `z`, an overflow
flag \\(\nu\\), a 6-bit position `k` and a difference flag `K`). All thirteen classes share one
record table ([Precompile families](../04-families.md)).

Inside BitZ the classes keep separate layouts, because their equations read different views. A
public layout derived from the capacities packs the view bits of all records into one vector
\\(x \in \\{0,1\\}^{2^n}\\). The prover never commits `x`, since `Bits` and public padding determine
every entry.

Two encodings keep the advice to one word per record. The complemented view
\\(C_s(X)\_b = X_b + s\\) is linear in the bits over `F`, and over the integers it satisfies

\\[ (1 - 2s)\\, X = U_w\big(C_s(X)\big) - (2^w - 1)\\, s, \qquad
\lvert x \rvert = U_w\big(C_{s_X}(X)\big) + s_X, \\]

where \\(U_w\\) reads a word as an unsigned integer and \\(s_X\\) is the sign bit. Sign flips and
magnitudes become affine in the bits, with no adder and no committed magnitude. Signed remainder
needs both a quotient `Q` and a range witness `G`, and it packs them into one word
\\(W = G + 2^k Q\\), where `k` is the bit length of `G`. The bit lengths of `G` and `Q` sum to at
most `w`.

## Integer equations

Each class has one main equation and up to three guards, all of the form \\(X \cdot Y = Z\\). Here
`a`, `b`, `o` are the signed values of `A`, `B`, `O`:

| Class | Main equation | Guards |
| --- | --- | --- |
| `MUL`, `MULW` | \\(A B = O + 2^w W\\) | |
| `MULHU` | \\(A B = W + 2^w O\\) | |
| `MULH`, `MULHSU` | \\(a b = W + 2^w o\\), \\(a B = W + 2^w o\\) | |
| `DIVU`, `DIVUW` | \\(B O = A - W\\) | \\(z (O - 2^w + 1) = 0\\) |
| `REMU`, `REMUW` | \\(B W = A - O\\) | \\(z (W - 2^w + 1) = 0\\) |
| `DIV`, `DIVW` | \\(b o = a - (1 - 2 s_A) W + 2^w \nu\\) | \\(z B = 0\\), \\(z (O - 2^w + 1) = 0\\), \\(\nu (b + 1) = 0\\) |
| `REM`, `REMW` | \\(\lvert b \rvert Q = \lvert a \rvert - \lvert o \rvert\\) | \\((1 - z)(\lvert b \rvert - \lvert o \rvert - 1) = G\\), \\(z \lvert b \rvert = 0\\), \\((s_O - s_A) \lvert o \rvert = 0\\) |

The divisions also need a strict comparison, such as \\(W < B\\) for `DIVU`, which the checks over
`F` prove. The paper's lemma "Class equations" shows that a record satisfying its equations and
comparison writes the RV64M result. The lemma "Residual bound" shows that every residual
\\(\lvert X Y - Z \rvert\\) is below \\(2^{2w}\\) on Boolean inputs. The proof therefore needs
\\(D = 2w\\) bits of headroom: \\(D = 128\\) when a doubleword class is present and 64 otherwise.

## The prime

The verifier fixes a prime \\(q < 2^{128 - r_{\max}}\\), where \\(r_{\max} \le 12\\) is the largest
number of row variables at one level of multi-level BitZ. This bound keeps every partial sum below
\\(2^{128}\\). The prime comes from one of two sources:

- **Fixed.** Let \\(q_0\\) be the largest prime of the form \\(h \cdot 2^{64} + 1\\) below
  \\(2^{128 - r_{\max}}\\). When \\(D < 127 - r_{\max}\\), as when only word classes are present,
  every nonzero residual is smaller than \\(q_0\\) and so nonzero modulo \\(q_0\\). The verifier takes
  \\(q = q_0\\), and the prime adds no error.
- **Sampled.** Otherwise the verifier samples `q` uniformly among primes in
  \\([(e/8) U, U)\\), \\(U = 2^{128 - r_{\max}}\\), for a public `e`. It draws odd candidates after the
  commitment and accepts the first that passes enough Miller–Rabin tests to bound the chance of a
  composite by \\(2^{-128}\\). The verifier caps the number of candidates and of raw draws, so the
  search fits in one squeeze phase of bounded length, which the hash term counts, and it rejects a
  proof whose search runs out. An honest prover whose search runs out grinds a new nonce for the
  projection before the draw and samples again.

A cheating prover wins only if `q` divides a nonzero residual \\(\Delta\\) that was fixed before
the draw. The paper's lemma "Bad primes" bounds this by \\(k/P_{\mathrm{lower}} + 2^{-128}\\), where
\\(k\\) is the largest integer with \\(L_q^k < 2^D\\) and \\(P_{\mathrm{lower}}\\) is an explicit lower
bound on the number of primes in the interval. For \\(D = 128\\), \\(k = 1\\). The bound does not
grow with the number of records, because one failing residual suffices.

## The integer query

With \\(\mathrm{eq}\\) taken over \\(\mathbb F_q\\), two sum-checks reduce all equations to one linear
query:

1. The verifier draws \\(\tau_q\\) and coefficients \\(\eta_e\\), and the prover and verifier run the
   zero-check \\(\sum_i \mathrm{eq}(\tau_q, i) \sum_e \eta_e \big(X_e(i) Y_e(i) - Z_e(i)\big) = 0\\)
   over the equation records `i`. It ends in claimed values of every \\(X_e\\), \\(Y_e\\) and
   \\(Z_e\\), each affine in `x`.
2. The verifier combines these values into one claim \\(v = \sum_s \Omega(s)\\, x_s\\), and a
   degree-2 sum-check over `s` ends at a point `r`.

What remains is the integer query \\(u \equiv \sum_s \mathrm{eq}(r, s)\\, x_s \pmod q\\). The paper's
lemma "Integer query" gives a total error of \\((3 m_{\mathrm{eq}} + 2n + 1 + [E > 1])/q\\), where
\\(2^{m_{\mathrm{eq}}}\\) is the number of equation records and `E` the number of equations per
record. Because these errors scale with \\(1/q\\), not \\(2^{-128}\\), the prover grinds before each
challenge over \\(\mathbb F_q\\) and before the prime draw. The plan keeps each such site within 22
bits.

## Multi-level BitZ with parity CRT

The integer query is a claim modulo `q`, but `F` can test equality of integers only through its
multiplicative group. Parity CRT closes the gap. Let \\(\theta \in F^\times\\) have order
\\(2^{128} - 1\\). For integers \\(A, B \in [0, 2^{128})\\), \\(A = B\\) if and only if
\\(\theta^A = \theta^B\\) and \\(A \equiv B \pmod 2\\) (paper lemma "Parity CRT"). The prover can
therefore commit 128-bit partial sums without range checks.

Baseline BitZ splits the variables of `x` into rows and columns and sends all \\(\sqrt N\\) partial
sums in the clear. Multi-level BitZ iterates the split. At level `l`, with row weights
\\(\bar a_y \in [0, q)\\), each column `j` has the partial sum
\\(A_{l,j} = \sum_y \bar a_y\\, x^{(l)}\_{y,j} < 2^{r_l} q < 2^{128}\\). A level can be nonterminal only
if it has \\(r_l \ge 8\\) row variables and at least one column variable. At a nonterminal level the
prover commits the 128 bits of each partial sum as the next bit table \\(x^{(l+1)}\\). The column
count then shrinks from \\(c_l\\) to \\(c_{l+1} = c_l + 7 - r_{l+1}\\), and after
\\(O(\log N)\\) levels the prover sends the few terminal sums in the clear. Let \\(B_{l,j}\\) be the
integer that the committed bits of column `j` encode. Each equality \\(A_{l,j} = B_{l,j}\\) splits
into an \\(\mathbb F_2\\)-linear parity identity and an equality of exponents:

\\[ \theta^{A_{l,j}} = \prod_y \big(1 + (\theta^{\bar a_y} + 1)\\, x^{(l)}\_{y,j}\big), \qquad
\theta^{B_{l,j}} = \prod_{h < 128} \big(1 + (\theta^{2^h} + 1)\\, x^{(l+1)}\_{h,j}\big). \\]

The partial-sum tables depend on `q` and `r`. The prover commits all of them in one auxiliary
commitment right after the sum-checks over \\(\mathbb F_q\\), which fixes every partial sum before
any challenge over `F`. One product circuit in the style of GKR proves every exponent forest at
once, with four children per gate, which halves the layers and gives degree-4 layer sum-checks. The
verifier combines the leaf and parity claims with fresh coefficients into one linear claim. The
prover splits it into a claim on `x`, which the bridge proves, and a claim on the auxiliary tables,
which an auxiliary reduction and the auxiliary opening prove.

Multi-level BitZ gives proof size and verifier time polylogarithmic in the number of bits `N`.
Because the bound \\(r_{\max} \le 12\\) holds for every `N`, the prime size and the grinding do not
grow with `N`. A single-level design, such as Nullstar's, needs a smaller prime and more grinding
before the prime draw as the number of committed bits grows.

## Checks over `F`

Three requirements lie outside the integer equations, and sum-checks over `F` prove them:

- **Comparisons without adders.** A comparison binds two keys \\(\mathsf L\\), \\(\mathsf R\\) and a
  target bit \\(\mathsf T\\). The trace's position `k` names the highest bit at which the keys
  differ, and `K` records whether they differ. When they differ, \\([\mathsf L < \mathsf R]\\) is
  bit `k` of \\(\mathsf R\\) (paper lemma "Comparison"). Signed `DIV` uses the complemented view of
  `B`.
- **Decoding packed advice.** The views `Q` and `G` of `REM` are read from `W` through the one-hot
  digits of the position `k`.
- **Sign extension.** One linear claim checks that a word class's result extends bit 31 through bits
  32 to 63.

The comparison and decoding checks end in claims on virtual sources, which the routing batches
prove. These checks must therefore finish before routing begins. They run as members of
`spartan.outer`, together with the auxiliary reduction. They raise its round degrees by
\\(\delta_{\mathrm{sp}} = 2 m_{\mathrm C} + \max(0, m_{\mathrm D} - m_{\mathrm C})\\) in total,
where \\(m_{\mathrm C}\\) and \\(m_{\mathrm D}\\) are the largest record exponents of the comparing
and `REM` classes. That is also the number of extra field elements in the proof.

## The bridge to the trace

BitZ and the checks over `F` leave linear claims on the virtual sources. The bridge groups them by
trace source `S` alone, not by class, which caps the gathers at ten however many classes execute.
Since the pointers are one-hot, a sum over records becomes a sum over cycles:

\\[ \sum_i \sum_b \omega_S(i, b)\\, X_S(\sigma_i, b) = \sum_{j, b} W_S(j, b)\\, X_S(j, b), \qquad
W_S(j, b) = \sum_i \omega_S(i, b) \prod_u e_u(i, j_u). \\]

The gathers' six word-bit rounds run with the first six rounds of `router.slots`, which fix
\\(r_{\mathrm{bit}}\\), and their cycle rounds run with `router.cycles`, which ends at \\(r_3\\).
Two further claims tie records to calls. Membership requires `Advice` = 1 and `Imm` equal to the
class code at each record's cycle, with independent coefficients for the two claims. With one shared
coefficient, a non-call cycle whose `Imm` differs from the code in its lowest bit would pass.
Coverage adds the M count to the shared equation at \\(r_3\\). A record check in `memory.bytecode`
proves the pushed weights \\(W_S(r_3, r_{\mathrm{bit}})\\) and the count from the committed
pointers, together with the mirror test and the padding check. Because the live mask folds into a
public weight, the record check has degree \\(\max(3, d + 1)\\).

The paper's proposition "Correctness from the checks" shows that one-hot pointers, coverage,
membership and the integer equations together make every M cycle write its RV64M result.

## The planner

A public, deterministic planner fixes every size and choice of the BitZ section from the declared
capacities, the classes' view widths and their residual bounds. It reads neither the live counts
nor any challenge, and the proof carries none of its outputs. The planner fixes:

- the layout of the equation records and of the view vector `x`;
- the residual bound `D` and the source of the prime, fixed or sampled, with its interval;
- \\(r_{\max}\\) and the row count \\(r_l\\) of every level;
- the code rate of the auxiliary commitment;
- the shape of the comparison and decoding checks in `spartan.outer`.

Every plan keeps the verifier's work, the grinding and the auxiliary table within public limits.
Because the plan depends only on capacities, a chunk with new live counts under the same
capacities keeps the same plan ([Planners](../implementation/planners.md)).

## Soundness

A wrong M result breaks a condition of "Correctness from the checks", and each condition has a
check:

| Condition | Check |
| --- | --- |
| One-hot pointers and zero padding | Mirror test and padding check in the record check |
| Coverage | Summed coverage at \\(r_3\\) |
| Membership | Claims on `Advice` and `Imm` |
| Integer equations | Prime, sum-checks over \\(\mathbb F_q\\), levels and product circuit |
| Comparisons, decoding, sign extension | Checks over `F` |

Grinding brings every challenge over \\(\mathbb F_q\\), and the prime draw, to error at most
\\(2^{-128}\\) per attempt. [Soundness parameters](../07-soundness.md) gives the error of the prime
draw and of a round over \\(\mathbb F_q\\). Lean proves the M batches sound for RV64IM and
RV64IM_Zicclsm over ideal commitments, assuming the published prime-count floors ([Formal
verification](../security/formal-verification.md)).

## Xbigint

Xbigint reuses the whole pipeline for 256-bit modular multiplication and inversion. Its equations
are \\(A B = Q p + C\\) and \\(C B = Q p + 1\\), each with the guard \\(C + S = p - 1\\), whose
committed \\(S \ge 0\\) forces \\(0 \le C < p\\). The operands come from RAM through memory ports
and stay virtual, and a record commits only `Q`, `S`, the output increment and its pointers. Every
residual is below \\(2^{2w + 1}\\) with \\(w = 256\\). Hence `D` is at most 513, the prime is always
sampled, and the "Bad primes" bound applies with \\(k = 4\\). When M and Xbigint are both present
they share one prime, one pair of sum-checks over \\(\mathbb F_q\\) and one product circuit. The
paper's proposition "Correctness of Xbigint" gives the result.

## In the code

The verifier side of BitZ is the `bitz` module of `binary-jolt-verifier`, and the planner is
`binary_jolt_verifier::bitz::plan`, which returns a `BitzPlan`. The class equations and views are
in `binary_jolt_arith::integer`. The prover side lives in `binary-jolt-prover`, and
`binary-jolt-integer` and `binary-jolt-xbigint` supply the prime-field and wide-integer arithmetic.
