# Appendix E: Notation and glossary

The book follows the paper's notation. This appendix collects the symbols that several chapters
use and defines the recurring terms.

## Conventions

- \\([n] = \\{0, \dots, n - 1\\}\\), and logarithms are to base 2.
- Bit strings, indices, points and digits are least significant first.
- A word is 64 bits. \\(\oplus\\) is XOR, and \\(\\|\\) concatenates strings or points.
- On field elements \\(+\\) is field addition, the XOR of coefficient vectors. On integers it is
  integer addition.

## Fields

| Symbol | Meaning |
| --- | --- |
| \\(\mathbb F\\) | \\(\mathbb F_2[x]/(x^{128} + x^7 + x^2 + x + 1)\\), the field of every challenge and claim, with no tower |
| \\(\theta\\) | The generator \\(x\\) of \\(\mathbb F\\), of order \\(2^{128} - 1\\) |
| \\(\mathrm{pack}(W)\\) | \\(\sum_{k < 64} W_k x^k\\), the injective linear map from a word into \\(\mathbb F\\) |
| \\(\mathbb F_q\\) | The prime field of the BitZ sum-checks, \\(q < 2^{128 - r_{\max}}\\) |

In characteristic 2, \\(a + a = 0\\). A nonzero polynomial of total degree \\(D\\) vanishes at a
uniform point with probability at most \\(D/2^{128}\\).

## Extensions and sum-check

| Symbol | Meaning |
| --- | --- |
| \\(\widetilde f\\) | The multilinear extension of a table \\(f\\). The tilde is often dropped |
| \\(\mathrm{eq}(r, x)\\) | \\(\prod_i (1 + r_i + x_i)\\) |
| \\(\mathsf{lt}(x, y)\\) | The extension of \\([x < y]\\) |
| \\(\mathsf{lift}(v, p)\\) | \\(\sum_{i < 64} v_i\\, \mathrm{eq}(p, i)\\) for a word \\(v\\) |
| \\(r_{\mathrm{bit}} \Vert r\\) | The point of a word claim, with \\(r_{\mathrm{bit}} \in \mathbb F^6\\) and \\(r \in \mathbb F^t\\) |
| \\(g_j, D_j, r_j\\) | The polynomial, degree and challenge of round \\(j\\) |
| \\(\tau\\) | The point of a zero-check |
| \\(\gamma_k\\) | The coefficients of a batch |
| \\(I_k\\) | The window of an instance, with factor \\(\prod_{i \notin I_k} (1 + z_i)\\) |

Sum-checks bind variables from low to high. A round of degree \\(D_j\\) sends \\(D_j\\)
coefficients. Every window ends at the last round unless a chapter says otherwise. The base PIOP
runs seven sum-checks: constraint (ending at \\(\rho_1, r_1\\)), slot-routing (\\(x\\)),
cycle-routing (\\(r_3\\)), read-checking (\\(a_{\mathrm{ram}}, r_4\\)), value-evaluation
(\\(r_5\\)), bytecode (\\(a_{\mathrm{bc}}\\)) and reduction (\\(r_6\\)). A committed program
adds an eighth sum-check, over its program image, when the chunk has no input snapshot.

## Trace and statement

| Symbol | Meaning |
| --- | --- |
| \\(\mathsf{Bits}\\) | The committed bit table, one row per cycle, columns before cycles |
| \\(T = 2^t\\) | The trace length, \\(t \le 31\\) |
| \\(2^{w_C}\\) | The committed columns, in sheets of 256. The base trace uses the first \\(\mathsf{used}\\) |
| \\(\mathsf{Inc}\\), \\(\Delta\\) | The 64-bit XOR increment of a cycle, shared by registers and RAM |
| \\(d_a, d_b\\) | The digits of the RAM and bytecode addresses |
| \\(s = (\mathsf{pc}, X, M)\\) | A machine state: PC, 32 registers, RAM |
| \\(K = 2^a\\), \\(L\\) | The RAM size in words and its base address |
| \\(B\\), \\(2^b\\), \\(\delta_B\\) | The bytecode, its rows and its step function |
| \\(I\\), \\(M_0\\), \\(V_{\mathrm{io}}\\) | The I/O word range, the initial RAM, the prescribed final I/O words |
| \\(v_{\mathrm T}, v_{\mathrm U}, c_{\mathrm T}\\) | Trusted and untrusted advice, and the trusted advice commitment |
| \\(\mathsf{rec}\\), \\(\mathsf{cap}\\) | The record declarations, and the capacity of one table |
| \\(g\\), \\(\sigma(g)\\), \\(m\\) | A record, the cycle of its call, and \\(\lceil \log \mathsf{cap} \rceil\\) |
| \\(s(g)\\) | The live mask of a table with a public live count \\(L\\), \\([g < L]\\) |
| \\(\mathcal R_{\mathrm{RV}}\\) | The RV64 execution relation |

A statement is
\\(x = (B, \mathsf{image}, \mathsf{layout}, \mathsf{in}, \mathsf{out}, \mathsf{panic}, \mathsf{pc}\_{\mathrm{entry}}, t, c_{\mathrm T};\\ a, \mathsf{rec}, \mathsf{pc}\_{\mathrm{final}})\\).
The prover chooses the part after the semicolon.

## Commitment and soundness

| Symbol | Meaning |
| --- | --- |
| \\(r_0, s\\) | A parameter set's initial rate \\(2^{-r_0}\\) and shrink, written `r1-s2` |
| \\((k_i, c_i, d_i)\\) | The fold rounds, message variables and domain exponent of level \\(i\\) |
| \\(Q_i\\), \\(\ell_i\\) | The queried positions and the Johnson list bound of level \\(i\\) |
| \\(\varepsilon_j\\), \\(g_j\\) | The error of challenge \\(j\\) and its grinding bits, with \\(2^{-g_j} \varepsilon_j \le 2^{-128}\\) |
| \\(\eta\\) | The largest error per query after grinding |
| \\(F_V\\) | The error of the verifier's own completion |
| \\(\delta\\) | The probability of the excluded hash events |
| \\(t_\psi, t_S\\) | The adversary's permutation and tree-hash queries |
| \\(\kappa\\) | Bits of security: success at most \\(Q/2^{\kappa}\\) for \\(Q \le 2^{\kappa}\\) queries |

## Continuations

| Symbol | Meaning |
| --- | --- |
| \\(N \le N_{\max}\\) | The chunk count and its declared bound |
| \\(t_c\\) | The real rows of a chunk, followed by the padding row at \\(\mathsf{pc}\_{\mathsf{pad}}\\) |
| \\(\mathsf{pc}\_{\mathrm{in}}, \mathsf{pc}\_{\mathrm{out}}\\), \\(R_{\mathrm{in}}, R_{\mathrm{out}}\\) | The boundary PCs and register files of a chunk |
| \\(S_c\\), \\(2^{n_c}\\) | The RAM snapshot before chunk \\(c\\), and its size in words |
| \\(\Gamma\\) | The execution context of a recursive run |

## Glossary

- **Add-on.** One of M, Zicclsm, Zbc, Xgf128, Xkeccak and Xbigint. A **configuration** is RV64I
  with a set of add-ons.
- **Admission.** The check that a registration descriptor lies inside what the verifier accepts.
- **Batch.** One sum-check that combines several instances.
- **BitZ.** The integer argument of M and Xbigint.
- **Capacity.** The declared record slots of a record type. The **live count** is the number of
  real records of a type. The statement binds it for every type except the two Keccak tables.
- **Class.** One record type of a family, such as one RV64M instruction or one straddling access
  kind at one byte offset.
- **Descriptor.** The record that fixes the hash suite, parameter set, configuration, program
  mode and size bounds that a proof may use.
- **Family.** A set of precompile operations proved by one table of **records**.
- **Gather.** The check that reads a record's virtual operands from register or RAM sources at the
  cycle that its pointer points to, instead of committing them in the record.
- **Grinding site.** A point where the prover supplies a nonce whose hash has \\(g\\) low
  zero bits.
- **Phase.** The squeezes after one absorb.
- **Port.** A memory port that reads or writes a block of RAM words in one cycle.
- **Program key.** The constant-size commitment to the bytecode and image in committed mode.
- **Router.** A public table that expresses a virtual word through a cycle's sources.
- **Seal.** Bytes squeezed from a chunk transcript after its last step.
- **Sheet.** A block of 256 committed columns with one row per cycle. **Growth sheets** follow the
  trace sheets and hold only records.
- **Straddle.** A misaligned access across a word boundary.
- **Tile.** A power-of-two block of record ranks that the verifier assigns to one class of a shared
  table from the public live counts.
- **Virtual.** Determined by committed data and therefore not committed.

The word *chunk* means both a one-hot address digit and a piece of a continuation. The letter
\\(k\\) denotes a digit width, a RAM word index or the fold rounds \\(k_i\\) of a level, and \\(g\\)
denotes a round polynomial, a number of grinding bits or a record. In the family and layout
chapters, \\(B\\) also denotes a record type's capacity, and \\(L\\) also denotes a table's live
count.
