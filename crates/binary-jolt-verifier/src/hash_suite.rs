//! The hash behind every digest a proof binds, selected per registration.
//!
//! SHA3-256 (FIPS 202) and Keccak-256 share Keccak-f[1600] and differ only in
//! the domain pad byte, so one build serves both. A registration descriptor
//! names its suite in its `hash_suite` field; unregistered proofs and legacy
//! keys use SHA3-256.

#[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
use jolt_platform::keccak::hash::{Hasher, Intrinsics};
#[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
use sha3::{Digest, Keccak256, Sha3_256};

use crate::sponge::RATE;

/// The digest hashes a descriptor can select. The discriminant is the
/// descriptor's `hash_suite` field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum HashSuite {
    /// SHA3-256 (FIPS 202) with the `0x06` pad byte.
    #[default]
    Sha3_256 = 1,
    /// Keccak-256 with the original `0x01` pad byte, the hash Ethereum uses.
    Keccak256 = 2,
}

/// Both digest suites append a final padded block, including at a rate boundary.
pub const fn digest_blocks(bytes: usize) -> usize {
    bytes / (RATE * size_of::<u64>()) + 1
}

impl HashSuite {
    /// Both suites, in identifier order.
    pub const ALL: [Self; 2] = [Self::Sha3_256, Self::Keccak256];

    /// The descriptor's `hash_suite` field.
    pub const fn id(self) -> u16 {
        self as u16
    }

    /// The suite a descriptor's `hash_suite` field names, if it names one.
    pub const fn from_id(id: u16) -> Option<Self> {
        match id {
            1 => Some(Self::Sha3_256),
            2 => Some(Self::Keccak256),
            _ => None,
        }
    }

    /// The suite whose domain pad byte is `pad`, if one has it.
    pub const fn from_domain_pad(pad: u8) -> Option<Self> {
        match pad {
            0x06 => Some(Self::Sha3_256),
            0x01 => Some(Self::Keccak256),
            _ => None,
        }
    }

    /// The domain pad byte absorbed after the message.
    pub const fn domain_pad(self) -> u8 {
        match self {
            Self::Sha3_256 => 0x06,
            Self::Keccak256 => 0x01,
        }
    }

    /// The word every transcript session identifier absorbs for this suite.
    pub const fn session_word(self) -> u64 {
        match self {
            Self::Sha3_256 => 0,
            Self::Keccak256 => 1,
        }
    }

    /// The byte a recursion join context binds for this suite.
    pub const fn context_byte(self) -> u8 {
        match self {
            Self::Sha3_256 => 0,
            Self::Keccak256 => 1,
        }
    }

    /// The 32-byte digest of `data`.
    pub fn digest(self, data: &[u8]) -> [u8; 32] {
        let mut hash = SuiteHasher::new(self);
        hash.update(data);
        hash.finalize()
    }
}

/// The suite of sub-protocol commitments: advice regions, continuation
/// snapshots and auxiliary integer roots. They hash with SHA3-256 under every
/// registration suite, so the prover and verifier never need a suite to open them.
pub const SUB_PROTOCOL_SUITE: HashSuite = HashSuite::Sha3_256;

/// An incremental hasher for one [`HashSuite`].
pub struct SuiteHasher(Inner);

#[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
type Inner = Hasher<Intrinsics>;

#[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
enum Inner {
    Sha3(Sha3_256),
    Keccak(Keccak256),
}

impl SuiteHasher {
    /// An empty hasher for `suite`.
    pub fn new(suite: HashSuite) -> Self {
        #[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
        let inner = match suite {
            HashSuite::Sha3_256 => Hasher::sha3_256(Intrinsics),
            HashSuite::Keccak256 => Hasher::keccak256(Intrinsics),
        };
        #[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
        let inner = match suite {
            HashSuite::Sha3_256 => Inner::Sha3(Sha3_256::new()),
            HashSuite::Keccak256 => Inner::Keccak(Keccak256::new()),
        };
        Self(inner)
    }

    /// Absorbs `data`.
    pub fn update(&mut self, data: impl AsRef<[u8]>) {
        let data = data.as_ref();
        #[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
        self.0.update(data);
        #[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
        match &mut self.0 {
            Inner::Sha3(hash) => Digest::update(hash, data),
            Inner::Keccak(hash) => Digest::update(hash, data),
        }
    }

    /// The digest of everything absorbed.
    pub fn finalize(self) -> [u8; 32] {
        #[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
        {
            let mut digest = [0; 32];
            for (bytes, lane) in digest
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(self.0.finalize())
            {
                *bytes = lane.to_le_bytes();
            }
            digest
        }
        #[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
        match self.0 {
            Inner::Sha3(hash) => hash.finalize().into(),
            Inner::Keccak(hash) => hash.finalize().into(),
        }
    }
}

#[cfg(test)]
#[expect(clippy::indexing_slicing, reason = "fixed test lengths")]
mod tests {
    use super::*;
    use sha3::{Digest, Keccak256, Sha3_256};

    // keep: (c) both suites match independent SHA3-256 and Keccak-256 digests across update cuts
    #[test]
    fn suites_match_independent_digests() {
        let input = (0..300)
            .map(|index| (index * 31 + 7) as u8)
            .collect::<Vec<_>>();
        for suite in HashSuite::ALL {
            assert_eq!(HashSuite::from_id(suite.id()), Some(suite));
            assert_eq!(HashSuite::from_domain_pad(suite.domain_pad()), Some(suite));
            for len in [0, 1, 135, 136, 137, 300] {
                let expected: [u8; 32] = match suite {
                    HashSuite::Sha3_256 => Sha3_256::digest(&input[..len]).into(),
                    HashSuite::Keccak256 => Keccak256::digest(&input[..len]).into(),
                };
                assert_eq!(suite.digest(&input[..len]), expected);
                let mut hash = SuiteHasher::new(suite);
                hash.update(&input[..len / 2]);
                hash.update(&input[len / 2..len]);
                assert_eq!(hash.finalize(), expected);
            }
        }
        assert_eq!(HashSuite::from_id(0), None);
        assert_eq!(HashSuite::from_id(3), None);
    }
}
