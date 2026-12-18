# Third-party notices

## Plonky3 Keccak kernels

The lane-transposed Keccak-f[1600] kernels in `src/` are adapted from
[Plonky3](https://github.com/Plonky3/Plonky3) at revision
`3152b14a89067c83775a8076cc262ffc48a1fd7c`. The MIT licence option is taken
from its MIT OR Apache-2.0 licensing.

| Local file | Source file | Modifications |
|---|---|---|
| `src/arm.rs` | `keccak/src/neon.rs` | Safe permutation entry point; trait adapters and upstream tests omitted; safety comments added. |
| `src/arm_sha3.rs` | `keccak/src/neon_sha3.rs` | Same adaptations, with compile-time SHA3 detection. |
| `src/x86.rs` | `keccak/src/avx2.rs` | Same adaptations, with compile-time AVX2 detection. |
| `src/x86_avx512.rs` | `keccak/src/avx512.rs` | Same adaptations, with compile-time AVX-512F detection. |

`../binary-jolt-pcs/src/arch/mod.rs` supplies selected-digest absorption,
padding, output extraction and scalar tails. This crate exports the shared
permutation without a dependency on the Plonky3 crates.

The MIT License (MIT)

Copyright (c) 2022 The Plonky3 Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
