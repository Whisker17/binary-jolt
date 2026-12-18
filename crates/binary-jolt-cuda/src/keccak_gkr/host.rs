//! The host reference driver: allocations are host vectors and kernels run the shared
//! arithmetic of `cuda/keccak_gkr/kernels.cuh` sequentially.

use std::collections::BTreeMap;

use super::launch::{
    Address, BuildLaunch, Driver, EqLaunch, FoldLaunch, InputsLaunch, Launch, MiddleLaunch,
    ProductsLaunch, SkipLaunch, WalkLaunch, WitnessLaunch,
};
use super::KeccakGkrError;
use crate::device::DeviceTable;
#[cfg(all(test, not(feature = "cuda")))]
use crate::device::HOST_ARENA_ALLOCATIONS;

unsafe extern "C" {
    fn bjk_host_witness(launch: *const WitnessLaunch);
    fn bjk_host_walk(launch: *const WalkLaunch);
    fn bjk_host_eq(launch: *const EqLaunch);
    fn bjk_host_middle(launch: *const MiddleLaunch);
    fn bjk_host_products(launch: *const ProductsLaunch);
    fn bjk_host_skip(launch: *const SkipLaunch);
    fn bjk_host_build(launch: *const BuildLaunch);
    fn bjk_host_fold(launch: *const FoldLaunch);
    fn bjk_host_inputs(launch: *const InputsLaunch);
}

const ALIGN: usize = size_of::<u128>();

/// Allocations by base address, each a 16-byte aligned host vector.
#[derive(Default)]
pub(super) struct HostDriver {
    arena: Option<DeviceTable<u8>>,
    allocations: BTreeMap<Address, (Vec<u128>, usize)>,
}

impl HostDriver {
    #[cfg(all(test, not(feature = "cuda")))]
    pub(super) fn new(arena: Option<DeviceTable<u8>>) -> Result<Self, KeccakGkrError> {
        if let Some(table) = &arena {
            let _ = table
                .host_address()
                .ok_or(KeccakGkrError::Driver {
                    operation: "host arena",
                    status: 1,
                })?
                .expose_provenance();
        }
        Ok(Self {
            arena,
            ..Self::default()
        })
    }

    fn region(&self, address: Address, bytes: usize) -> Result<*mut u8, KeccakGkrError> {
        let fault = || KeccakGkrError::Driver {
            operation: "host access",
            status: 1,
        };
        let (base, len) = if let Some(table) = &self.arena {
            (table.device().addr() as Address, table.len())
        } else {
            let (&base, (_, len)) = self
                .allocations
                .range(..=address)
                .next_back()
                .ok_or_else(fault)?;
            (base, *len)
        };
        if address
            .checked_sub(base)
            .and_then(|offset| offset.checked_add(bytes as u64))
            .is_none_or(|end| end > len as u64)
        {
            return Err(fault());
        }
        Ok(std::ptr::with_exposed_provenance_mut(address as usize))
    }
}

impl Driver for HostDriver {
    fn arena(&self) -> Option<&DeviceTable<u8>> {
        self.arena.as_ref()
    }

    fn alloc(&mut self, bytes: usize) -> Result<Address, KeccakGkrError> {
        #[cfg(all(test, not(feature = "cuda")))]
        HOST_ARENA_ALLOCATIONS.update(|n| n + 1);
        let mut memory = vec![0u128; bytes.div_ceil(ALIGN).max(1)];
        let address = memory.as_mut_ptr().expose_provenance() as Address;
        let _previous = self.allocations.insert(address, (memory, bytes));
        Ok(address)
    }

    #[cfg(test)]
    fn free(&mut self, address: Address) -> Result<(), KeccakGkrError> {
        self.allocations
            .remove(&address)
            .map(drop)
            .ok_or(KeccakGkrError::Driver {
                operation: "host free",
                status: 1,
            })
    }

    fn upload(&mut self, dst: Address, bytes: &[u8]) -> Result<(), KeccakGkrError> {
        let base = self.region(dst, bytes.len())?;
        // SAFETY: `region` checked that the range lies inside the live allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base, bytes.len());
        }
        Ok(())
    }

    fn download(&mut self, src: Address, out: &mut [u8]) -> Result<(), KeccakGkrError> {
        let base = self.region(src, out.len())?;
        // SAFETY: `region` checked that the range lies inside the live allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(base, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    fn zero(&mut self, dst: Address, bytes: usize) -> Result<(), KeccakGkrError> {
        let base = self.region(dst, bytes)?;
        // SAFETY: `region` checked that the range lies inside the live allocation.
        unsafe { std::ptr::write_bytes(base, 0, bytes) };
        Ok(())
    }

    fn launch(&mut self, launch: &Launch) -> Result<(), KeccakGkrError> {
        // SAFETY: the engine builds every launch from addresses of live allocations of this
        // driver, sized for the kernel's reads and writes.
        unsafe {
            match launch {
                Launch::Witness(l) => bjk_host_witness(l),
                Launch::Walk(l) => bjk_host_walk(l),
                Launch::Eq(l) => bjk_host_eq(l),
                Launch::Middle(l) => bjk_host_middle(l),
                Launch::Products(l) => bjk_host_products(l),
                Launch::Skip(l) => bjk_host_skip(l),
                Launch::Build(l) => bjk_host_build(l),
                Launch::Fold(l) => bjk_host_fold(l),
                Launch::Inputs(l) => bjk_host_inputs(l),
            }
        }
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), KeccakGkrError> {
        Ok(())
    }
}
