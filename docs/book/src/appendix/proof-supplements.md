# Appendix D: Proof supplements

The paper proves Binary Jolt sound. The implementation also relies on the lemmas below, which the
paper either states without proof or does not contain. [Soundness proofs](../security/proofs.md)
gives the main argument and its notation. *Open* marks a condition that the code does not yet
meet.

## Grinding and hashing

- **Phase loss.** Let a phase draw its challenge groups independently and uniformly from \\(S\\),
  with no prover message between draws. If each false obligation survives only at a root of a
  nonzero polynomial in the groups of its relation, of degree at most each group's loss, the phase
  errs with probability at most \\(\mathrm{loss}(j)/|S|\\).
- **Shared-permutation transfer.** The paper's model treats the duplex permutation and the tree
  hash as independent, but one Keccak-f[1600] permutation serves both. Separating them costs about
  \\(2^{-252}\\) at \\(2^{128}\\) adversary calls. *Open:* this needs a bound on the verifier's
  Keccak-f calls in each domain.
- **Whole-run hash inventory.** Across all sessions of a continuation, the Merkle term is
  \\((1.5\\,T_S^2 + T_S M)/2^{256}\\) with \\(M = r\\,(t_\psi + K) + h\\), where \\(r\\) bounds the
  roots whose last byte lies in one rate block. It is at most \\(A\\,(q + V)^2\\) with leading
  coefficient \\(c_r/2^{256}\\), where \\(c_r = 3/2\\) for \\(r \le 3\\) and \\(r^2/(4r - 6)\\)
  above. A test that replays every session kind and continuation role finds at most three, so
  \\(r = 3\\) and the certificate's \\(3/2^{257}\\) applies. Four roots in one block would need
  \\(16/(5 \cdot 2^{257})\\).
- **Endpoint rule.** A bound \\(B(q) = \eta q + C + A\\,(q + V)^2\\) satisfies
  \\(B(q) \le q/2^{\kappa}\\) on \\([1, 2^{\kappa}]\\) if and only if it does at both ends, since
  \\(B(q)/q\\) is convex. If both ends pass at the largest certified chunk count, they pass at
  every smaller count.

## Commitment openings

- **Affine combiner at a free threshold.** The bound of Chiesa, Weissenberg, Yogev and Zheng that
  the paper's Mutual correlated agreement lemma applies holds for interleaved words, at every
  threshold the planner admits, and without their condition (3.1).
- **Face batching.** In committed-program mode, if a bytecode or image claim is false, the batched
  static claim holds with probability at most \\(128/2^{128}\\), or \\(127/2^{128}\\) when only the
  bytecode face is opened.
- **Two-request snapshot certificate.** A false request survives the first phase with probability
  at most \\((126 + 2\ell_0)/2^{128}\\) at a Johnson level 0 with list bound \\(\ell_0\\), and at
  most \\(128/2^{128}\\) at an exact level 0.

## Precompiles and BitZ

- **Register-pair arithmetic.** Except with the error of register read checking, the reflected
  reads of an Xgf128 cycle equal registers \\(\mathit{rs1}+1\\), \\(\mathit{rs2}+1\\) and
  \\(\mathit{rd}+1\\), and the record's high increment is the XOR increment of the high
  destination word.
- **Normalized equality-factored rounds.** If the prover sends each round polynomial without its
  equality factor and the verifier checks the terminal claim without that factor, a round of
  degree \\(d\\) costs only \\((d - 1)/|\mathbb K|\\). This gives the charges of the paper's
  Integer query lemma and of the product layers.
- **Challenges over the sampled prime.** An \\(\mathbb F_q\\) challenge is a uniform 320-bit
  integer reduced modulo \\(q\\), so each residue has probability below \\(1/q + 2^{-320}\\). For
  odd \\(q\\), the grinding rule for uniform challenges still meets \\(2^{-128}\\). The paper's
  Challenge decoding paragraph describes rejection sampling instead.
- **Prime sampler caps.** Under the paper's prime-density bound, an honest sampler reaches one of
  its caps with probability at most \\(2^{-128}\\).
- **Shared draws of multi-level BitZ.** A draw that several levels share costs the largest error
  among the obstructions it tests, not their sum.
- **Sparse prologue.** The comparison, `REM` decoding, sign-extension and auxiliary checks share one
  phase, and a false check survives it with probability at most the largest of their degrees over
  \\(2^{128}\\).

## Continuations

- **Pad suffix.** In a chunk with \\(t_c < T\\) real rows, if only the padding row has successor
  \\(\mathsf{pc}\_{\mathsf{pad}}\\) and the corrected successor identity holds, the padding row
  fills rows \\(t_c\\) onward and row \\(t_c - 1\\) has successor \\(\mathsf{pc}\_{\mathrm{out}}\\).
- **General initial state.** If every identity of a chunk holds with its incoming registers and
  snapshot as initial terms, its real rows execute from that state, reachable or not, and its
  padding rows change nothing.
- **Outgoing boundary residuals.** If the outgoing registers or snapshot differ from the state after
  the chunk, the final register identity holds at the verifier's point with probability at most
  \\(11/2^{128}\\), and the RAM identity with at most \\((a + 6)/2^{128}\\).
- **Joint outgoing coordinate.** At a coordinate that a native sum-check of degree \\(d\\) shares
  with the boundary residuals, all false obligations vanish together with probability at most
  \\(d/2^{128}\\), so the coordinate's own grinding suffices. The outgoing residual is affine in
  every address and bit coordinate, with every family's port writes included, so this holds for the
  scalar memory update and the memory ports alike.
