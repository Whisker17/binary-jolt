#[path = "support/continuation/cpu.rs"]
mod continuation_cpu;
#[path = "support/continuation/stream.rs"]
mod continuation_stream;
#[cfg(feature = "continuation-heap")]
#[path = "support/continuation/heap.rs"]
mod heap;
#[cfg(not(feature = "continuation-heap"))]
use continuation_cpu::allocator::CountingAllocator;
#[cfg(feature = "continuation-heap")]
use heap::{HeapSpans, TrackingAllocator};
#[path = "support/ethblock/config.rs"]
#[cfg_attr(
    not(feature = "trace-timing"),
    expect(
        dead_code,
        reason = "the Keccak source profile is used by trace-timing diagnostics"
    )
)]
mod ethblock_config;
use continuation_cpu::{Device, Options};
use continuation_stream::{BenchResult, CudaStreamOutcome, CudaStreamRequest, StreamDevice};
use std::error::Error;

struct CpuDevice;

impl StreamDevice for CpuDevice {
    fn check_options(&self, options: &Options) -> BenchResult<()> {
        if options.device != Device::Cpu {
            return Err("expected --device cpu".into());
        }
        Ok(())
    }

    fn prove_cuda(&self, request: CudaStreamRequest<'_, '_, '_>) -> BenchResult<CudaStreamOutcome> {
        let CudaStreamRequest {
            options,
            preprocessing,
            statement,
            setup,
            config,
            decode,
            elf,
            input,
            process_start,
            output,
        } = request;
        let _ = (
            options,
            preprocessing,
            statement,
            setup,
            config,
            decode,
            elf,
            input,
            process_start,
            output,
        );
        Err("expected --device cpu".into())
    }
}

#[cfg(feature = "continuation-heap")]
#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;
#[cfg(not(feature = "continuation-heap"))]
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    if std::env::args().any(|arg| arg == "--stream") {
        let result = continuation_stream::run_with_device(&CpuDevice);
        #[cfg(feature = "continuation-heap")]
        HeapSpans::finish()?;
        return result;
    }
    continuation_cpu::run()
}
