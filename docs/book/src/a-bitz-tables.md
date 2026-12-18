# Appendix A: BitZ tables

The BitZ planner reads a few constants from generated tables instead of computing them in every
proof. A Python reference planner computes the values, and a generator writes them as Rust.
[BitZ integer arithmetic](protocol/bitz.md) explains what each value does.

## Integer parameters

Epoch 1 fixes the BitZ version at 1 in the integer shape for M or Xbigint. The verifier checks
that version separately from the registration descriptor. The default planner has a work budget
of 262,144. The Xbigint configuration uses 131,072.

The protocol label is `binary-jolt/bitz-integer/unified-m/v1` when M has live records.
Otherwise the planner uses `binary-jolt/bitz-integer/bigint-fixture/v1` for Xbigint placement
and `binary-jolt/bitz-integer/default/v1` for the default configuration.

## What the tables contain

- for each level bound \\(r_{\max}\\) from 1 to 12, the fixed prime
  \\(q_0 = h_0 \cdot 2^{64} + 1\\), the largest of that form below \\(2^{128 - r_{\max}}\\), with a
  Proth witness of its primality;
- for each \\(r_{\max}\\) and each sampling interval \\([L_q, U_q)\\), the lower bound
  \\(P_{\mathrm{lower}}\\) on its number of primes and the expected work of the prime sampler;
- the constants of the sampler's trial division by small primes;
- the expected size of a Johnson-regime opening at each rate and size, which prices an opening of
  the auxiliary commitment.

The generated tables record digests of their inputs. The same generator writes test vectors: the
reference planner's decisions on a set of workloads, which the Rust tests replay field by field.
The reference model also reads the auxiliary schedules at rates \\(2^{-5}\\) to \\(2^{-10}\\),
copied from the schedule manifest of [Appendix B](appendix/planner-tables.md), and a file that pins
summary values of the model. The integer class catalogue and the per-configuration defaults are
ordinary code, not generated.

Regenerate the tables after any change to the reference planner, the schedule manifest or the
BitZ cost model. CI checks that the generated tables and vectors match the reference planner.

## In the code

The per-proof planner in the `bitz::plan` module of `binary-jolt-verifier` reads the tables. The
reference planner is `scripts/binary_jolt_bitz_planner.py`. The `binary-jolt-planner` README lists
the generated files and the commands that regenerate and check them.
