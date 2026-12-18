// Copyright (c) spongefish contributors. MIT OR Apache-2.0.
// Test-only copy: spongefish 0.8.0 src/duplex_sponge.rs (crates.io).
// Original SHA-256: b947a3d4d1f9488771016b111602471f554b52c745fbb4d9cb052257816e97d4
// Changes: read-only `inspect`, lexical alloc/type imports, short imported names and no unit tests.
//! The duplex sponge construction.
//!
//! The alphabet of the duplex sponge is called [`Unit`]: it may be field elements, bytes, or any other data structure.
//! A [`Unit`] requires only [`Clone`] and [`Sized`], and has a
//! special element [`Unit::ZERO`] that denotes the default, neutral value to write on initialization and deletion.
//!
//! A [`DuplexSpongeInterface`] is the interface providing basic absorb/squeeze functions over [`Unit`]s.
//! On top of which we build the prover and verifier state.
//!
//! Many instantiations of [`DuplexSpongeInterface`] are provided in this crate.
//! While a formal analysis exists only for ideal permutations, i.e. a [`Permutation`] used with the [`DuplexSponge`] struct,
//! we also provide additional examples from generic XOFs implementing [`digest::ExtendableOutput`] and hash functions implementing [`digest::Digest`].

extern crate alloc;
use alloc::boxed::Box;
#[cfg(feature = "zeroize")]
use core::sync::atomic::Ordering;

#[cfg(feature = "zeroize")]
use zeroize::{Zeroize, ZeroizeOnDrop};

/// A trait denoting the requirements for the elements of the alphabet.
///
/// ```
/// # #[cfg(feature = "derive")]
/// # {
/// use spongefish::Unit;
///
/// #[derive(Clone, Debug, Unit, PartialEq, Eq)]
/// pub struct Rgb(pub u8, pub u8, pub u8);
///
/// assert_eq!(Rgb::ZERO, Rgb(0, 0, 0))
/// # }
/// ```
pub trait Unit: Clone + Sized {
    /// The zero element.
    const ZERO: Self;
}

/// Encoding of the session identifier as [`Unit`]s.
///
/// Algebraic hash functions need to implement this trait to map the (unique)
/// 32-byte session identifier into the alphabet of the duplex sponge.
///
/// # Security
///
/// The map has the same requirement of [`Encoding`][crate::Encoding] implementations.
///
/// [FS]: https://datatracker.ietf.org/doc/draft-irtf-cfrg-fiat-shamir/
pub trait EncodedSessionId: Unit {
    /// Read `bytes` as a string of units.
    fn encode_bytes(bytes: &[u8]) -> impl AsRef<[Self]>;
}

impl EncodedSessionId for u8 {
    fn encode_bytes(bytes: &[u8]) -> impl AsRef<[Self]> {
        bytes
    }
}

macro_rules! impl_integer_unit {
    ($($t:ty),*) => {$(
        impl Unit for $t {
            const ZERO: Self = 0;
        }
    )*};
}

impl_integer_unit!(u8, u32, u64, u128);
// NOTE: deliberately no `usize` impl (32- vs 64-bit targets).

/// A [`DuplexSpongeInterface`] is an abstract interface for absorbing and squeezing elements implementing [`Unit`].
///
/// # Security
///
/// Consider using the sponges already provided by this library.
/// Don't implement this trait unless you know what you are doing.
pub trait DuplexSpongeInterface: Clone {
    /// The type of elements over which this duplex sponge operates.
    ///
    /// In [[CO25]], this is called "alphabet".
    /// The alphabet must be a non-empty set.
    ///
    /// [CO25]: https://eprint.iacr.org/2025/536.pdf
    type U: Unit;

    /// Absorb new elements in the sponge.
    ///
    /// Calls to absorb are meant to be associative:
    /// calling this function multiple times is equivalent to calling it once
    /// on the concatenated inputs.
    fn absorb(&mut self, input: &[Self::U]) -> &mut Self;

    /// Squeeze out new elements.
    ///
    /// Calls to this function are meant to be associative:
    /// calling this function multiple times is equivalent to calling it once
    /// on a larger output array. However, an empty squeeze is not guaranteed
    /// to be a no-op. For example, `absorb("a"); squeeze(0); absorb("b")`
    /// might behave differently from `absorb("ab")`.
    ///
    /// Whether squeezing affects a subsequent absorb, and at what granularity,
    /// is left to the implementation. The session identifier MUST account for
    /// the absorb/squeeze pattern.
    fn squeeze(&mut self, output: &mut [Self::U]) -> &mut Self;

    /// Squeeze a fixed-length array of size `LEN`.
    fn squeeze_array<const LEN: usize>(&mut self) -> [Self::U; LEN] {
        let mut output = [Self::U::ZERO; LEN];
        self.squeeze(&mut output);
        output
    }

    /// Squeeze `len` elements into a freshly allocated array.
    fn squeeze_boxed(&mut self, len: usize) -> Box<[Self::U]> {
        let mut output = alloc::vec![Self::U::ZERO; len];
        self.squeeze(&mut output);
        output.into_boxed_slice()
    }
}

/// A permutation operating over an array of `WIDTH` [`Unit`]s.
pub trait Permutation<const WIDTH: usize>: Clone {
    /// The [`Unit`] defining the alphabet for the permutation function.
    type U: Unit;

    /// The permutation function, evaluated in place.
    fn permute_mut(&self, state: &mut [Self::U; WIDTH]);

    /// The permutation function.
    ///
    /// This is the functional analogue of [`Permutation::permute_mut`].
    fn permute(&self, state: &[Self::U; WIDTH]) -> [Self::U; WIDTH] {
        let mut permuted = state.clone();
        self.permute_mut(&mut permuted);
        permuted
    }
}

/// The duplex sponge construction from [[CO25], Construction 3.3], with minor changes.
///
/// Based on a [`Permutation`] for `WIDTH` elements, with rate `RATE`.
/// The rate segment is written in the first `RATE` units of the sponge;
/// the capacity segment is written in the last `WIDTH`-`RATE` units of the sponge.
/// Absorb and squeeze on empty/zero input are both NOP operations.
///
/// # Panics
///
/// Instantiation will panic if `WIDTH` is less than or equal to `RATE`, or if `RATE` is zero.
///
/// [CO25]: https://eprint.iacr.org/2025/536.pdf
#[derive(Clone, PartialEq, Eq)]
pub struct DuplexSponge<P, const WIDTH: usize, const RATE: usize>
where
    P: Permutation<WIDTH>,
{
    permutation: P,
    permutation_state: [P::U; WIDTH],
    absorb_pos: usize,
    squeeze_pos: usize,
}

impl<P, const WIDTH: usize, const RATE: usize> DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH>,
{
    fn with_permutation(permutation: P) -> Self {
        assert!(WIDTH > RATE, "capacity segment must be non-empty");
        assert!(RATE > 0, "rate segment must be non-empty");
        Self {
            permutation,
            permutation_state: [P::U::ZERO; WIDTH],
            absorb_pos: 0,
            squeeze_pos: RATE,
        }
    }
}

// Read-only test adapter; all construction and transitions above/below are upstream.
impl<P, const WIDTH: usize, const RATE: usize> DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH>,
{
    pub(super) fn inspect(&self) -> ([P::U; WIDTH], usize, usize) {
        (
            self.permutation_state.clone(),
            self.absorb_pos,
            self.squeeze_pos,
        )
    }
}

impl<P, const WIDTH: usize, const RATE: usize> Default for DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH> + Default,
{
    fn default() -> Self {
        P::default().into()
    }
}

impl<P, const WIDTH: usize, const RATE: usize> From<P> for DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH>,
{
    fn from(value: P) -> Self {
        Self::with_permutation(value)
    }
}

#[cfg(feature = "zeroize")]
impl<P, const WIDTH: usize, const RATE: usize> Zeroize for DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH> + Clone,
{
    fn zeroize(&mut self) {
        self.absorb_pos.zeroize();
        // `Unit` does not require `Zeroize`, so the state is cleared with a
        // plain fill; the fence keeps the optimizer from eliding the writes.
        self.permutation_state.as_mut().fill(P::U::ZERO);
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        self.squeeze_pos.zeroize();
    }
}

#[cfg(feature = "zeroize")]
impl<P, const WIDTH: usize, const RATE: usize> Drop for DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH>,
{
    fn drop(&mut self) {
        self.zeroize();
    }
}

#[cfg(feature = "zeroize")]
impl<P, const WIDTH: usize, const RATE: usize> ZeroizeOnDrop for DuplexSponge<P, WIDTH, RATE> where
    P: Permutation<WIDTH>
{
}

impl<P, const WIDTH: usize, const RATE: usize> DuplexSpongeInterface
    for DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH>,
{
    type U = P::U;

    fn absorb(&mut self, mut input: &[Self::U]) -> &mut Self {
        // Absorbing is associative, so absorbing the empty string is the
        // identity: it must not end an in-progress squeeze stream. Returning
        // early keeps this construction in step with the XOF instantiations,
        // which are no-ops on the empty input.
        if input.is_empty() {
            return self;
        }
        self.squeeze_pos = RATE;

        while !input.is_empty() {
            if self.absorb_pos == RATE {
                self.permutation.permute_mut(&mut self.permutation_state);
                self.absorb_pos = 0;
            } else {
                debug_assert!(self.absorb_pos < RATE);
                let chunk_len = usize::min(input.len(), RATE - self.absorb_pos);
                let (chunk, rest) = input.split_at(chunk_len);

                self.permutation_state[self.absorb_pos..self.absorb_pos + chunk_len]
                    .clone_from_slice(chunk);
                self.absorb_pos += chunk_len;
                input = rest;
            }
        }
        self
    }

    fn squeeze(&mut self, mut output: &mut [Self::U]) -> &mut Self {
        if output.is_empty() {
            return self;
        }
        self.absorb_pos = 0;

        // Iterative by construction: one rate block per iteration. A recursive
        // formulation costs one stack frame per block and overflows on large
        // squeezes.
        while !output.is_empty() {
            if self.squeeze_pos == RATE {
                self.squeeze_pos = 0;
                self.permutation.permute_mut(&mut self.permutation_state);
            }

            debug_assert!(self.squeeze_pos < RATE);
            let chunk_len = usize::min(output.len(), RATE - self.squeeze_pos);
            let (chunk, rest) = output.split_at_mut(chunk_len);
            chunk.clone_from_slice(
                &self.permutation_state[self.squeeze_pos..self.squeeze_pos + chunk_len],
            );
            self.squeeze_pos += chunk_len;
            output = rest;
        }
        self
    }
}

/// Duplex sponges that can be seeded from a 32-byte session identifier.
///
/// For the draft-irtf-cfrg-fiat-shamir suites
/// ([`Shake128`][crate::instantiations::Shake128],
/// [`TurboShake128`][crate::instantiations::TurboShake128]) this is the
/// draft's `Init(session_id)`: the identifier is absorbed padded with zeros to
/// fill exactly one rate block. Other instantiations absorb the identifier
/// under their own conventions and are **not** draft-compliant.
///
/// # Alphabets
///
/// A session identifier is a byte string, whatever the sponge's alphabet: the
/// draft derives it from an application tag with a byte-oriented hash, and it
/// is the caller who supplies it. A sponge over a non-byte alphabet therefore
/// needs one more thing — a way to read those 32 bytes as units — which is
/// [`EncodedSessionId`]. See the blanket implementation on [`DuplexSponge`]
/// below.
pub trait DuplexSpongeInit: DuplexSpongeInterface {
    /// Create a new duplex sponge state, seeded by the 32-byte `session_id`.
    fn init(session_id: &[u8; 32]) -> Self;

    /// Absorb auxiliary input such as RNG entropy mixes.
    ///
    /// The default implementation delegates to [`DuplexSpongeInterface::absorb`]
    /// without padding or alignment.
    ///
    /// The XOF suites append the input at the current absorb position, then zero-fill
    /// the rate segment.
    fn absorb_block(&mut self, input: &[Self::U]) {
        self.absorb(input);
    }
}

/// The overwrite-mode duplex sponge is seeded over **any** alphabet that a
/// byte string embeds into: the session identifier is absorbed as ordinary
/// input, through [`EncodedSessionId`].
///
/// Over bytes that embedding is the identity and borrows rather than
/// allocating, so this is the plain `absorb(session_id)` it replaces — same
/// transcript, same cost. Over a field alphabet, the crate defining the
/// [`Unit`] defines the embedding too (see `spongefish-circuit` for BabyBear).
impl<P, const WIDTH: usize, const RATE: usize> DuplexSpongeInit for DuplexSponge<P, WIDTH, RATE>
where
    P: Permutation<WIDTH> + Default,
    P::U: EncodedSessionId,
{
    /// Absorb the session identifier as ordinary input (overwrite-mode
    /// convention; not the draft's `Init`).
    fn init(session_id: &[u8; 32]) -> Self {
        let mut sponge = Self::with_permutation(P::default());
        sponge.absorb(P::U::encode_bytes(session_id).as_ref());
        sponge
    }
}
