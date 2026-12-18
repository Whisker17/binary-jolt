# Security policy

Binary Jolt is research code and has not been audited. Its proofs are not zero-knowledge.

## Reporting a vulnerability

Report a suspected vulnerability privately by email to **jolt@a16z.com**. Do not open a public
issue or pull request for it.

A useful report names the commit you tested and describes the affected component, for example
the verifier, a proof or key encoding, the transcript, the WHIR commitment or the prover. Include
the steps or the proof bytes that reproduce the issue. A proof that the verifier accepts for a
false statement is the most serious class of bug.

## Scope

The verifier treats every proof byte as untrusted. It trusts its preprocessing (the program or
program key, the commitment setup and the admitted parameter row) and the public statement that
the caller supplies. The [book's introduction](docs/book/src/00-scope.md) states this threat model
in full. Reports of the following are in scope:

- the verifier accepting a proof of a false statement, or a proof that does not match its
  admitted parameter row;
- the verifier panicking, hanging or exhausting memory on malformed proof or key bytes;
- a security level below the one that the [soundness chapter](docs/book/src/07-soundness.md)
  states.

The lack of zero knowledge is a documented property, not a vulnerability.
