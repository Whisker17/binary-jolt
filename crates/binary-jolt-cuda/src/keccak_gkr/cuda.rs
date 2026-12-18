//! The CUDA driver: one non-blocking stream on one device, kernels from
//! `cuda/keccak_gkr/device.cu`. The runtime calls sit behind [`Runtime`], so host tests can
//! fail chosen calls and check what the driver still owns.

use std::collections::BTreeSet;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

use super::launch::{Address, Driver, Launch};
#[cfg(feature = "cuda")]
use super::launch::{
    BuildLaunch, EqLaunch, FoldLaunch, InputsLaunch, MiddleLaunch, ProductsLaunch, SkipLaunch,
    WalkLaunch, WitnessLaunch,
};
use super::KeccakGkrError;
use crate::device::DeviceTable;

#[cfg(feature = "cuda")]
// SAFETY: device.cu uses these C signatures, opaque stream handles and repr(C) launch records.
unsafe extern "C" {
    fn bjk_cuda_bind(device: i32) -> i32;
    fn bjk_cuda_stream_create(stream: *mut u64) -> i32;
    fn bjk_cuda_stream_destroy(stream: u64) -> i32;
    fn bjk_cuda_malloc(address: *mut u64, bytes: u64) -> i32;
    fn bjk_cuda_free(address: u64) -> i32;
    fn bjk_cuda_upload(stream: u64, dst: u64, src: *const c_void, bytes: u64) -> i32;
    fn bjk_cuda_download(stream: u64, dst: *mut c_void, src: u64, bytes: u64) -> i32;
    fn bjk_cuda_zero(stream: u64, dst: u64, bytes: u64) -> i32;
    fn bjk_cuda_synchronize(stream: u64) -> i32;
    fn bjk_cuda_witness(stream: u64, launch: *const WitnessLaunch) -> i32;
    fn bjk_cuda_walk(stream: u64, launch: *const WalkLaunch) -> i32;
    fn bjk_cuda_eq(stream: u64, launch: *const EqLaunch) -> i32;
    fn bjk_cuda_middle(stream: u64, launch: *const MiddleLaunch) -> i32;
    fn bjk_cuda_products(stream: u64, launch: *const ProductsLaunch) -> i32;
    fn bjk_cuda_skip(stream: u64, launch: *const SkipLaunch) -> i32;
    fn bjk_cuda_build(stream: u64, launch: *const BuildLaunch) -> i32;
    fn bjk_cuda_fold(stream: u64, launch: *const FoldLaunch) -> i32;
    fn bjk_cuda_inputs(stream: u64, launch: *const InputsLaunch) -> i32;
}

fn check(operation: &'static str, status: i32) -> Result<(), KeccakGkrError> {
    if status == 0 {
        Ok(())
    } else {
        Err(KeccakGkrError::Driver { operation, status })
    }
}

/// The CUDA runtime calls the driver makes. Each returns a CUDA status, zero on success.
pub(super) trait Runtime: Send {
    fn bind(&mut self, device: i32) -> i32;
    fn stream_create(&mut self, stream: &mut u64) -> i32;
    fn stream_destroy(&mut self, stream: u64) -> i32;
    fn malloc(&mut self, address: &mut Address, bytes: usize) -> i32;
    /// Waits until the stream has no queued work, whatever status it then reports.
    fn synchronize(&mut self, stream: u64) -> i32;
    /// # Safety
    /// `address` came from `malloc`, is not yet freed, and no queued work uses it.
    unsafe fn free(&mut self, address: Address) -> i32;
    /// Queues a copy of `bytes` bytes from `src` to `dst`.
    ///
    /// # Safety
    /// `src` stays readable until the stream synchronizes, and `dst` holds `bytes` bytes.
    unsafe fn upload(&mut self, stream: u64, dst: Address, src: *const u8, bytes: usize) -> i32;
    /// Copies `bytes` bytes from `src` to `dst`, then synchronizes the stream.
    ///
    /// # Safety
    /// `dst` is writable for `bytes` bytes, and `src` holds them.
    unsafe fn download(&mut self, stream: u64, dst: *mut u8, src: Address, bytes: usize) -> i32;
    /// # Safety
    /// `dst` holds `bytes` bytes.
    unsafe fn zero(&mut self, stream: u64, dst: Address, bytes: usize) -> i32;
    /// # Safety
    /// Every address in `launch` lies in a live allocation sized for the kernel.
    unsafe fn launch(&mut self, stream: u64, launch: &Launch) -> i32;
}

/// The CUDA runtime, through the entry points of `cuda/keccak_gkr/device.cu`.
#[cfg(feature = "cuda")]
pub(super) struct CudaRuntime;

#[cfg(feature = "cuda")]
impl Runtime for CudaRuntime {
    fn bind(&mut self, device: i32) -> i32 {
        // SAFETY: selects a device; no memory is touched.
        unsafe { bjk_cuda_bind(device) }
    }

    fn stream_create(&mut self, stream: &mut u64) -> i32 {
        // SAFETY: writes one stream handle.
        unsafe { bjk_cuda_stream_create(stream) }
    }

    fn stream_destroy(&mut self, stream: u64) -> i32 {
        // SAFETY: the driver destroys its own stream once, after its last use.
        unsafe { bjk_cuda_stream_destroy(stream) }
    }

    fn malloc(&mut self, address: &mut Address, bytes: usize) -> i32 {
        // SAFETY: writes one device address.
        unsafe { bjk_cuda_malloc(address, bytes as u64) }
    }

    fn synchronize(&mut self, stream: u64) -> i32 {
        // SAFETY: waits on a stream; no memory is touched.
        unsafe { bjk_cuda_synchronize(stream) }
    }

    unsafe fn free(&mut self, address: Address) -> i32 {
        // SAFETY: the caller guarantees `address` is a live, idle allocation.
        unsafe { bjk_cuda_free(address) }
    }

    unsafe fn upload(&mut self, stream: u64, dst: Address, src: *const u8, bytes: usize) -> i32 {
        // SAFETY: the caller keeps `src` readable until the copy completes and sizes `dst`.
        unsafe { bjk_cuda_upload(stream, dst, src.cast(), bytes as u64) }
    }

    unsafe fn download(&mut self, stream: u64, dst: *mut u8, src: Address, bytes: usize) -> i32 {
        // SAFETY: the call synchronizes the stream before returning, so `dst` outlives the copy.
        unsafe { bjk_cuda_download(stream, dst.cast(), src, bytes as u64) }
    }

    unsafe fn zero(&mut self, stream: u64, dst: Address, bytes: usize) -> i32 {
        // SAFETY: the caller sizes `dst` for `bytes`.
        unsafe { bjk_cuda_zero(stream, dst, bytes as u64) }
    }

    unsafe fn launch(&mut self, stream: u64, launch: &Launch) -> i32 {
        // SAFETY: the caller builds every launch from live allocations; the launch record is
        // copied into the kernel parameters before the call returns.
        unsafe {
            match launch {
                Launch::Witness(l) => bjk_cuda_witness(stream, l),
                Launch::Walk(l) => bjk_cuda_walk(stream, l),
                Launch::Eq(l) => bjk_cuda_eq(stream, l),
                Launch::Middle(l) => bjk_cuda_middle(stream, l),
                Launch::Products(l) => bjk_cuda_products(stream, l),
                Launch::Skip(l) => bjk_cuda_skip(stream, l),
                Launch::Build(l) => bjk_cuda_build(stream, l),
                Launch::Fold(l) => bjk_cuda_fold(stream, l),
                Launch::Inputs(l) => bjk_cuda_inputs(stream, l),
            }
        }
    }
}

/// A stream on one CUDA device. The driver owns each allocation until a free of it succeeds,
/// and frees the rest when it drops.
pub(super) struct CudaDriver<R: Runtime> {
    runtime: R,
    device: i32,
    stream: u64,
    arena: Option<DeviceTable<u8>>,
    allocations: BTreeSet<Address>,
    /// Copies of upload sources that queued copies may still read. The driver releases them
    /// once the stream synchronizes.
    staging: Vec<Box<[u8]>>,
}

#[cfg(feature = "cuda")]
impl CudaDriver<CudaRuntime> {
    #[cfg(test)]
    pub(super) fn stream(&self) -> u64 {
        self.stream
    }

    pub(super) fn in_arena(table: DeviceTable<u8>) -> Self {
        let device = table.ctx.device();
        Self {
            runtime: CudaRuntime,
            device: device.ordinal,
            stream: device.compute.addr() as u64,
            arena: Some(table),
            allocations: BTreeSet::new(),
            staging: Vec::new(),
        }
    }

    pub(super) fn open(device: i32) -> Result<Self, KeccakGkrError> {
        Self::with_runtime(CudaRuntime, device)
    }
}

impl<R: Runtime> CudaDriver<R> {
    fn with_runtime(mut runtime: R, device: i32) -> Result<Self, KeccakGkrError> {
        let mut stream = 0;
        check("cudaSetDevice", runtime.bind(device))?;
        check("cudaStreamCreate", runtime.stream_create(&mut stream))?;
        Ok(Self {
            runtime,
            device,
            stream,
            arena: None,
            allocations: BTreeSet::new(),
            staging: Vec::new(),
        })
    }

    /// Makes this driver's device current on the calling thread.
    fn bind(&mut self) -> Result<(), KeccakGkrError> {
        check("cudaSetDevice", self.runtime.bind(self.device))
    }
}

impl<R: Runtime> Driver for CudaDriver<R> {
    fn arena(&self) -> Option<&DeviceTable<u8>> {
        self.arena.as_ref()
    }

    fn alloc(&mut self, bytes: usize) -> Result<Address, KeccakGkrError> {
        self.bind()?;
        let mut address = 0;
        check("cudaMalloc", self.runtime.malloc(&mut address, bytes))?;
        let _inserted = self.allocations.insert(address);
        Ok(address)
    }

    #[cfg(test)]
    fn free(&mut self, address: Address) -> Result<(), KeccakGkrError> {
        if !self.allocations.contains(&address) {
            return Err(KeccakGkrError::Driver {
                operation: "cudaFree",
                status: 1,
            });
        }
        // Queued work may still use the allocation. On any failure the driver keeps the
        // address and frees it when it drops.
        self.synchronize()?;
        // SAFETY: `address` came from `malloc`, is still tracked so not yet freed, and the
        // stream is idle.
        check("cudaFree", unsafe { self.runtime.free(address) })?;
        let _removed = self.allocations.remove(&address);
        Ok(())
    }

    fn upload(&mut self, dst: Address, bytes: &[u8]) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // The copy may read its source after this call returns, so it reads a copy that the
        // driver keeps until the stream synchronizes, not the caller's slice.
        let source: Box<[u8]> = bytes.into();
        let (src, len) = (source.as_ptr(), source.len());
        self.staging.push(source);
        // SAFETY: `src` stays in `staging` until the stream synchronizes; the engine sizes `dst`.
        check("cudaMemcpyAsync", unsafe {
            self.runtime.upload(self.stream, dst, src, len)
        })
    }

    fn download(&mut self, src: Address, out: &mut [u8]) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the call synchronizes the stream before returning, so `out` outlives the copy.
        check("cudaMemcpyAsync", unsafe {
            self.runtime
                .download(self.stream, out.as_mut_ptr(), src, out.len())
        })?;
        self.staging.clear();
        Ok(())
    }

    fn zero(&mut self, dst: Address, bytes: usize) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the engine sizes `dst` for `bytes`.
        check("cudaMemsetAsync", unsafe {
            self.runtime.zero(self.stream, dst, bytes)
        })
    }

    fn launch(&mut self, launch: &Launch) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the engine builds every launch from live allocations of this driver.
        check("kernel launch", unsafe {
            self.runtime.launch(self.stream, launch)
        })
    }

    fn synchronize(&mut self) -> Result<(), KeccakGkrError> {
        self.bind()?;
        check(
            "cudaStreamSynchronize",
            self.runtime.synchronize(self.stream),
        )?;
        self.staging.clear();
        Ok(())
    }
}

impl<R: Runtime> Drop for CudaDriver<R> {
    fn drop(&mut self) {
        if let Some(table) = &self.arena {
            // The context owns the stream. Drain it before releasing the lease.
            if table.ctx.sync().is_err() {
                std::mem::forget(std::mem::take(&mut self.staging));
            }
            return;
        }
        if self.bind().is_err() {
            // Queued copies may still read the staging, so it leaks with the device memory.
            std::mem::forget(std::mem::take(&mut self.staging));
            return;
        }
        let _ = self.runtime.synchronize(self.stream);
        self.staging.clear();
        for address in std::mem::take(&mut self.allocations) {
            // SAFETY: every tracked address came from `malloc` and is freed once, after the
            // stream went idle.
            let _ = unsafe { self.runtime.free(address) };
        }
        let _ = self.runtime.stream_destroy(self.stream);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::{Address, CudaDriver, Driver, Launch, Runtime};

    #[derive(Default)]
    struct Log {
        freed: Vec<Address>,
        copied: Vec<Vec<u8>>,
    }

    /// A runtime that fails the next bind or free once when asked, records frees, and reads
    /// each queued upload's source only when the stream synchronizes.
    #[derive(Default)]
    struct Fake {
        fail_bind: bool,
        fail_free: bool,
        next: Address,
        queued: Vec<(usize, usize)>,
        log: Arc<Mutex<Log>>,
    }

    impl Runtime for Fake {
        fn bind(&mut self, _device: i32) -> i32 {
            i32::from(std::mem::take(&mut self.fail_bind))
        }

        fn stream_create(&mut self, stream: &mut u64) -> i32 {
            *stream = 1;
            0
        }

        fn stream_destroy(&mut self, _stream: u64) -> i32 {
            0
        }

        fn malloc(&mut self, address: &mut Address, _bytes: usize) -> i32 {
            self.next += 0x100;
            *address = self.next;
            0
        }

        fn synchronize(&mut self, _stream: u64) -> i32 {
            for (src, len) in self.queued.drain(..) {
                // SAFETY: the driver keeps every upload source until the stream synchronizes.
                let bytes = unsafe {
                    std::slice::from_raw_parts(std::ptr::with_exposed_provenance(src), len)
                };
                self.log.lock().unwrap().copied.push(bytes.to_vec());
            }
            0
        }

        unsafe fn free(&mut self, address: Address) -> i32 {
            if std::mem::take(&mut self.fail_free) {
                return 2;
            }
            self.log.lock().unwrap().freed.push(address);
            0
        }

        unsafe fn upload(&mut self, _: u64, _: Address, src: *const u8, bytes: usize) -> i32 {
            self.queued.push((src.expose_provenance(), bytes));
            0
        }

        unsafe fn download(&mut self, stream: u64, _: *mut u8, _: Address, _: usize) -> i32 {
            self.synchronize(stream)
        }

        unsafe fn zero(&mut self, _: u64, _: Address, _: usize) -> i32 {
            0
        }

        unsafe fn launch(&mut self, _: u64, _: &Launch) -> i32 {
            0
        }
    }

    fn driver() -> (CudaDriver<Fake>, Arc<Mutex<Log>>) {
        let fake = Fake::default();
        let log = Arc::clone(&fake.log);
        (CudaDriver::with_runtime(fake, 0).unwrap(), log)
    }

    // keep: (a) a failed bind or cudaFree keeps the allocation, and teardown frees it once
    #[test]
    fn failed_free_leaves_the_allocation_to_teardown() {
        for fail_bind in [true, false] {
            let (mut driver, log) = driver();
            let (kept, freed) = (driver.alloc(64).unwrap(), driver.alloc(64).unwrap());
            driver.free(freed).unwrap();
            driver.runtime.fail_bind = fail_bind;
            driver.runtime.fail_free = !fail_bind;
            assert!(driver.free(kept).is_err());
            assert_eq!(log.lock().unwrap().freed, [freed]);
            drop(driver);
            assert_eq!(log.lock().unwrap().freed, [freed, kept]);
        }
    }

    // keep: (b) a queued upload reads its bytes after the caller has released its source
    #[test]
    fn upload_sources_outlive_the_call() {
        let (mut driver, log) = driver();
        let address = driver.alloc(8).unwrap();
        // Each source is a heap temporary that the statement frees once `upload` returns.
        for (byte, len) in [(7u8, 8), (9, 4)] {
            driver
                .upload(address, &std::iter::repeat_n(byte, len).collect::<Vec<_>>())
                .unwrap();
        }
        assert_eq!(driver.staging.len(), 2);
        driver.synchronize().unwrap();
        assert_eq!(driver.staging.len(), 0);
        assert_eq!(log.lock().unwrap().copied, [vec![7; 8], vec![9; 4]]);
    }
}
