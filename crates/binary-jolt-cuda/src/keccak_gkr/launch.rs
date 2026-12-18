//! Launch records shared with `cuda/keccak_gkr/kernels.cuh`, and the driver seam that runs
//! them on a CUDA device or on the host reference build.

use super::KeccakGkrError;
use crate::device::{keccak::Groups, DeviceTable};

/// A device address in the driver's address space.
pub(super) type Address = u64;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Extent {
    pub words: Address,
    pub groups: Groups,
    pub depth: u32,
    pub segments: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct WitnessLaunch {
    pub extent: Extent,
    pub counts: [u64; 2],
    pub point: Address,
    pub outputs: Address,
    pub low: u32,
}

impl WitnessLaunch {
    pub(super) fn new(extent: Extent, counts: [usize; 2]) -> Self {
        Self {
            extent,
            counts: counts.map(|n| n as u64),
            point: 0,
            outputs: 0,
            low: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct WalkLaunch {
    pub extent: Extent,
    pub from: u32,
    pub to: u32,
}

/// Concatenated tables `eq(point[k..len])` for `k` in `first..=last`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct EqLaunch {
    pub point: Address,
    pub out: Address,
    pub len: u32,
    pub first: u32,
    pub last: u32,
    pub opening_stride: u32,
    pub groups: Groups,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct MiddleLaunch {
    pub extent: Extent,
    pub point: Address,
    pub eq_high: Address,
    pub out: Address,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct ProductsLaunch {
    pub extent: Extent,
    pub embed: Address,
    pub weights: Address,
    pub point: Address,
    pub eq_high: Address,
    pub out: Address,
    pub ones: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct SkipLaunch {
    pub extent: Extent,
    pub embed: Address,
    pub weights: Address,
    pub powers: Address,
    pub eq_group: Address,
    pub out: Address,
    pub ones: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct BuildLaunch {
    pub extent: Extent,
    pub nibbles: Address,
    pub weights: Address,
    pub constants: Address,
    pub eq_high: Address,
    pub rows: Address,
    pub sums: Address,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct FoldLaunch {
    pub src: Address,
    pub dst: Address,
    pub weights: Address,
    pub constants: Address,
    pub eq: Address,
    pub sums: Address,
    pub rho_lo: u64,
    pub rho_hi: u64,
    pub source: Groups,
    pub target: Groups,
    pub src_rows: u32,
    pub with_round: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct InputsLaunch {
    pub extent: Extent,
    pub point: Address,
    pub eq_high: Address,
    pub out: Address,
}

/// One kernel launch. Every address lies in an allocation of the driver that runs it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Launch {
    Witness(WitnessLaunch),
    Walk(WalkLaunch),
    Eq(EqLaunch),
    Middle(MiddleLaunch),
    Products(ProductsLaunch),
    Skip(SkipLaunch),
    Build(BuildLaunch),
    Fold(FoldLaunch),
    Inputs(InputsLaunch),
}

/// Stream-ordered device memory and kernels. Downloads and `synchronize` wait for all
/// earlier work. A successful `Launch::Walk` also waits for the in-place write to finish.
/// Uploads may return before their copy lands, and the caller may release the
/// source slice as soon as `upload` returns. The driver owns every allocation until a free of
/// it succeeds, and frees the rest when it drops.
pub(super) trait Driver: Send {
    fn arena(&self) -> Option<&DeviceTable<u8>> {
        None
    }
    fn alloc(&mut self, bytes: usize) -> Result<Address, KeccakGkrError>;
    #[cfg(test)]
    fn free(&mut self, address: Address) -> Result<(), KeccakGkrError>;
    fn upload(&mut self, dst: Address, bytes: &[u8]) -> Result<(), KeccakGkrError>;
    fn download(&mut self, src: Address, out: &mut [u8]) -> Result<(), KeccakGkrError>;
    fn zero(&mut self, dst: Address, bytes: usize) -> Result<(), KeccakGkrError>;
    fn launch(&mut self, launch: &Launch) -> Result<(), KeccakGkrError>;
    fn synchronize(&mut self) -> Result<(), KeccakGkrError>;
}
