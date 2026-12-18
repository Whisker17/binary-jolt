//! Tail 6 retains the native openings and endpoint factors.
//! Tail 7 consumes the updated duplex once.

use std::sync::LazyLock;

use binary_jolt_arith::{keccak::KeccakPartition, records::KeccakRecord};
use binary_jolt_isa::{PortAccess, PortCall};
use binary_jolt_verifier::stages::link::keccak::{ram::weight_offset, Routing};

use super::{resident::Binding, KeccakGkrError};
use crate::device::schedule::ram::ports::history::KeccakPartitionExt;

#[cfg(all(test, feature = "test-utils"))]
pub(super) mod tests;

pub type Field = [u64; 2];

/// The point supplies the first `bits[provider]` record coordinates and six
/// bit coordinates starting at n+6 for RamPre or n+5 for RamPost.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Weight {
    pub provider: u32,
    pub offset: u32,
    pub endpoint: u32,
    pub point: u32,
    pub factor: Field,
}

/// Kind zero opens S12 with the point's bit weights and the first 25 lane
/// weights, in the 16, 8, 1 rectangles. Kinds one and two open the flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Tensor {
    pub provider: u32,
    pub kind: u32,
    pub point: u32,
    pub bits: u32,
    pub value: Field,
}

/// Only the declared prefixes are live. Point order is middle, input, output.
/// Registration writes only the final three arrays and the completion flag.
/// Each scaled factor remains paired with its own local record and bit point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Receipt {
    pub fields: u32,
    pub endpoints: u32,
    pub weights: u32,
    pub tensors: u32,
    pub bits: [u32; 2],
    pub n: u32,
    pub registered: u32,
    pub proof: [Field; 8],
    pub value: [Field; 4],
    pub point: [[Field; 44]; 3],
    pub lanes: [[Field; 32]; 3],
    pub weight: [Weight; 129],
    pub tensor: [Tensor; 10],
    pub coefficient: [Field; 4],
    pub gather: [Field; 2],
    pub scaled: [Field; 129],
    pub stamp: [u64; 6],
}
const _: () = assert!(size_of::<Receipt>() == 10_528);

/// A zero exponent denotes absence. Headers and restored words have no gaps
/// between the live prefixes. Evaluations hold 25 lanes and two flags per corner.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Split {
    pub bits: [u32; 2],
    pub live: [u32; 2],
    pub headers: u64,
    pub s12: u64,
    pub evaluations: u64,
    pub receipt: u64,
    pub(super) vector: u32,
    pub(super) nonce: u32,
    pub(super) expected: [u16; 2],
}
const _: () = assert!(size_of::<Split>() == 64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct Port {
    offset: u8,
    first: u8,
    reads: u8,
    writes: u8,
    old: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
struct Partition {
    init: [[u64; 25]; 2],
    ports: [Port; 3],
    call: [u8; 2],
    count: [u8; 2],
    stride: u8,
    delta: u8,
    writer: u8,
}

// Projection and registration share the ISA lane map. Z packs old words
// consecutively, whereas RAM gathers reserve delta_words offsets per port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Padding {
    middle: [u64; 32],
    output: [u64; 32],
    parts: [Partition; 2],
}
const _: () = assert!(size_of::<Padding>() == 1360);

pub(super) fn padding() -> Result<&'static Padding, KeccakGkrError> {
    static PADDING: LazyLock<Option<Padding>> = LazyLock::new(|| {
        let [short, sponge] = KeccakPartition::ALL.map(Partition::lower);
        Some(Padding {
            middle: KeccakRecord::DEAD.s12,
            output: KeccakRecord::DEAD_OUTPUT,
            parts: [short?, sponge?],
        })
    });
    PADDING
        .as_ref()
        .ok_or(KeccakGkrError::Order("invalid Keccak port layout"))
}

impl Partition {
    fn lower(part: KeccakPartition) -> Option<Self> {
        let calls = part.flavours();
        let mut ports = [Port::default(); 3];
        let (writer, output) = part.writer()?;
        for (i, p) in part.ports().enumerate() {
            let (old, _) = part.offsets(part.full_flavour(), i, 0).ok()?;
            ports[i] = Port {
                offset: weight_offset(output.words, i, 0)? as u8,
                first: p.record_first_word as u8,
                reads: if matches!(p.access, PortAccess::Write(_)) {
                    0
                } else {
                    p.words as u8
                },
                writes: if p.access.writes() { p.words as u8 } else { 0 },
                old: old as u8,
            };
        }
        Some(Self {
            init: calls.map(|call| {
                let base = KeccakRecord::input_from_ports(call, &[]);
                std::array::from_fn(|i| base[i])
            }),
            ports,
            call: calls.map(|c| c as u8),
            count: calls.map(|c| PortCall::Keccak(c).ports().count() as u8),
            stride: part.stride() as u8,
            delta: part.old_words() as u8,
            writer: writer as u8,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Split,
    Register,
}

// SAFETY: the repr(C) argument layouts match split.cuh. The backend copies
// the launch record and the immutable padding and port descriptors synchronously.
unsafe extern "C" {
    #[cfg(feature = "cuda")]
    fn bjk_cuda_split(
        binding: *const Binding,
        job: *const Split,
        pad: *const Padding,
        stream: u64,
        registration: u32,
    ) -> i32;
    #[cfg(feature = "test-utils")]
    fn bjk_host_split(
        binding: *const Binding,
        job: *const Split,
        pad: *const Padding,
        registration: u32,
    ) -> i32;
}

impl Padding {
    pub(super) fn counts(&self, bits: [u32; 2]) -> [u16; 2] {
        let mut terms = 0;
        let mut claims = 0;
        for kind in KeccakPartition::ALL {
            let p = kind.index();
            if bits[p] != 0 {
                claims += Routing::terminal_count(kind) as u16;
                for port in self.parts[p].ports {
                    terms += 2 * u16::from(port.reads) + u16::from(port.writes);
                }
            }
        }
        [terms, claims]
    }
}

impl Split {
    /// # Safety
    /// Plan::bind checked the immutable ranges. Keep those leases through
    /// the stream drain. Stream zero is reserved for synchronous host fixtures.
    pub(super) unsafe fn dispatch(
        &self,
        binding: &Binding,
        stream: u64,
        op: Operation,
    ) -> Result<(), KeccakGkrError> {
        let pad = padding()?;
        let register = u32::from(matches!(op, Operation::Register));
        let status = match stream {
            #[cfg(feature = "cuda")]
            1.. => {
                // SAFETY: the caller retains the device ranges through stream drain.
                unsafe { bjk_cuda_split(binding, self, pad, stream, register) }
            }
            #[cfg(feature = "test-utils")]
            0 => {
                // SAFETY: the fixture retains the GKR ranges during this synchronous call.
                unsafe { bjk_host_split(binding, self, pad, register) }
            }
            #[cfg(not(all(feature = "cuda", feature = "test-utils")))]
            _ => return Err(KeccakGkrError::Order("split backend unavailable")),
        };
        if status == 0 {
            Ok(())
        } else {
            Err(KeccakGkrError::Driver {
                operation: match op {
                    Operation::Split => "native split",
                    Operation::Register => "register RAM",
                },
                status,
            })
        }
    }
}
