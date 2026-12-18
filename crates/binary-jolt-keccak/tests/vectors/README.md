# Keccak numeric test vectors

The primary source is the Keccak team's [XKCP repository](https://github.com/XKCP/XKCP), pinned at
`5585d0213203c0c5b2dfdf3b34f5da9275abc3e7` (retrieved 2026-11-06).

- [`KeccakF-1600-IntermediateValues.txt`](https://github.com/XKCP/XKCP/blob/5585d0213203c0c5b2dfdf3b34f5da9275abc3e7/tests/TestVectors/KeccakF-1600-IntermediateValues.txt)
  is preserved byte-for-byte (110,491 bytes). SHA256:
  `db0947545a5d91c20b2105aac75fac430deafe0ccaecb660af60044244df30d4`.
  It publishes all steps of all 24 rounds for the zero state and then its output.
  Matrices are rows of `y`, columns of `x`; lane index is `x + 5*y`.
- `hash64-states.txt` contains numeric outputs computed using the same revision's
  [CompactFIPS202.py](https://github.com/XKCP/XKCP/blob/5585d0213203c0c5b2dfdf3b34f5da9275abc3e7/Standalone/CompactFIPS202/Python/CompactFIPS202.py),
  whose SHA256 is `0b731097a4dfcf33fdaf395ac0bee81c6a6ebff2975590c35ad8cd8d6f3c204f`.
  Its SHA256 is `95c18fb915f2c3c2c9d3d09933da6a7a2822f11db15303631fc26738a7caeab5`.
  Each line names a domain/input and encodes all 200 output bytes in lane order,
  with little-endian bytes within each 64-bit lane. Inputs are 64 zero bytes or
  `00 01 ... 3f`. Initialize the 200-byte state with the input; put the domain byte
  at offset 64 (`06` for SHA3, `01` for Keccak), set byte 135 to `80`, then call
  XKCP's `KeccakF1600`. The first 32 output bytes are the SHA3-256 and Keccak-256 digests.
  Python `hashlib.sha3_256` independently confirms both SHA3 digests.

These files are numeric test data, not another production permutation implementation.
The depth-one witness test exposes upstream round boundaries only for inspection;
the production bridge continues to admit depth 12 exclusively.
