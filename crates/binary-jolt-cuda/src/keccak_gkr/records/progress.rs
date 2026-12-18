//! K's portion of the enclosing proof receipt. Only fixed-width integers
//! cross the ABI. The final consumer compares the drained image to the
//! current submission, never to the proof used to capture the graph.
#[cfg(any(feature = "cuda", test))]
use super::KeccakGkrError;
use super::{Identity, Plan};

pub(super) const OFFSET: u64 = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Invocation {
    proof: u64,
    cut: u64,
    generation: u64,
    history_token: u64,
    live: [u32; 2],
    revision: u64,
}

impl Identity {
    pub(super) fn invocation(&self, live: [u32; 2], revision: u64) -> Invocation {
        Invocation {
            proof: self.proof,
            cut: self.cut,
            generation: self.generation,
            history_token: self.history_token,
            live,
            revision,
        }
    }
}

impl Invocation {
    pub(crate) fn for_early(generation: u64, live: [u32; 2]) -> Self {
        Self {
            proof: generation,
            cut: 0,
            generation,
            history_token: generation.max(1),
            live,
            revision: 1,
        }
    }

    pub fn bytes(&self) -> [u8; 48] {
        // SAFETY: all fields are initialized little-endian integers, without padding.
        unsafe { std::mem::transmute(*self) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Progress {
    pub(super) id: Invocation,
    source: u64,
    phase: u32,
    placed: u32,
    native: u32,
    split: u32,
    gathers: [u32; 2],
    products: [u32; 12],
    binds: [u32; 12],
    triples: [u32; 12],
    rounds: [u32; 2],
    early: [u32; 2],
    vector: u32,
    nonce: u32,
}
const _: () = assert!(size_of::<Progress>() == 248);

impl Progress {
    pub(crate) fn registered_for_early(id: Invocation, source: u64) -> [u8; size_of::<Self>()] {
        let value = Self {
            id,
            source,
            phase: 3, // bjk::k2::Phase::Registered
            placed: 0,
            native: 0,
            split: 0,
            gathers: [0; 2],
            products: [0; 12],
            binds: [0; 12],
            triples: [0; 12],
            rounds: [0; 2],
            early: [0; 2],
            vector: 0,
            nonce: 0,
        };
        // SAFETY: all fields are initialized little-endian integers with no padding.
        unsafe { std::mem::transmute(value) }
    }
}

impl Plan {
    pub const fn completion_bytes() -> usize {
        size_of::<Progress>()
    }

    #[cfg(any(feature = "cuda", test))]
    pub(super) fn expected(
        &self,
        id: Invocation,
        source: u64,
        vector: u32,
        nonce: u32,
    ) -> Progress {
        Progress {
            id,
            source,
            phase: 5,
            placed: 1,
            native: 1,
            split: 1,
            products: [1; 12],
            binds: [self.native.geometry.shape.layer_rounds() as u32; 12],
            triples: [1; 12],
            gathers: [2, self.bits.iter().filter(|&&k| k != 0).count() as u32],
            rounds: self.bits,
            early: self.bits.map(|k| u32::from(k != 0)),
            vector,
            nonce,
        }
    }
}

#[cfg(any(feature = "cuda", test))]
impl Progress {
    fn decode(drained: &[u8]) -> Result<Self, KeccakGkrError> {
        if drained.len() != size_of::<Self>() {
            return Err(KeccakGkrError::Length {
                what: "completion receipt",
                expected: size_of::<Self>(),
                actual: drained.len(),
            });
        }
        // SAFETY: the full length was checked, every bit pattern is valid for
        // these integer fields and the proof drain need not align this slice.
        Ok(unsafe { drained.as_ptr().cast::<Self>().read_unaligned() })
    }

    fn check_invocation(&self, actual: &Self) -> Result<(), KeccakGkrError> {
        if actual.id != self.id || actual.source != self.source {
            return Err(KeccakGkrError::Order("stale Keccak completion"));
        }
        if actual.vector != self.vector || actual.nonce != self.nonce {
            return Err(KeccakGkrError::Order("Keccak proof writer position"));
        }
        Ok(())
    }

    fn check_native(&self, actual: &Self) -> Result<(), KeccakGkrError> {
        check_counts("product", self.products, actual.products)?;
        check_counts("bind", self.binds, actual.binds)?;
        check_counts("terminal triple", self.triples, actual.triples)?;
        check_counts("native proof", [self.native], [actual.native])?;
        check_counts("split", [self.split], [actual.split])?;
        check_counts("RAM endpoint", self.gathers, actual.gathers)
    }

    pub(super) fn check(&self, (status, drained): (u32, &[u8])) -> Result<u32, KeccakGkrError> {
        if status != 0 {
            return Err(KeccakGkrError::Driver {
                operation: "Keccak record completion",
                status: status as i32,
            });
        }
        let actual = Self::decode(drained)?;
        self.check_invocation(&actual)?;
        check_counts("placement", [self.placed], [actual.placed])?;
        self.check_native(&actual)?;
        check_counts("hosted round", self.rounds, actual.rounds)?;
        check_counts("hosted batch", self.early, actual.early)?;
        if actual.phase != self.phase {
            return Err(KeccakGkrError::Order("incomplete Keccak execution"));
        }
        Ok(status)
    }
}

#[cfg(any(feature = "cuda", test))]
fn check_counts<const N: usize>(
    operation: &'static str,
    expected: [u32; N],
    actual: [u32; N],
) -> Result<(), KeccakGkrError> {
    for (index, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
        if actual != expected {
            return Err(KeccakGkrError::Completion {
                operation,
                index,
                expected,
                actual,
            });
        }
    }
    Ok(())
}
