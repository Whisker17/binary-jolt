//! Runtime services for the maintained verifier guest.

#[cfg(not(feature = "compact"))]
use crate::envelope::INPUT_LIMIT as REQUEST_LIMIT;
use crate::envelope::{input_address_with_output, LENGTH_WORD_BYTES, OUTPUT_BYTES};
use std::slice;

#[cfg(not(census_heap_boundary_test))]
use crate::guest_main as entry;
#[cfg(census_heap_boundary_test)]
use test_heap_boundary as entry;

#[cfg(feature = "compact")]
const REQUEST_LIMIT: usize = match usize::from_str_radix(env!("BINARY_JOLT_CENSUS_INPUT_BYTES"), 10)
{
    Ok(limit) => limit,
    Err(_) => panic!("invalid linked input aperture"),
};
const INPUT_LIMIT: usize = REQUEST_LIMIT + LENGTH_WORD_BYTES;
const INPUT_ADDRESS: usize = input_address_with_output(INPUT_LIMIT, OUTPUT_BYTES);
const OUTPUT_ADDRESS: usize = INPUT_ADDRESS + INPUT_LIMIT;

const TRACK_ALLOCATOR_STATS: bool = cfg!(feature = "ledger");

include!("runtime_core.rs");

#[cfg(census_heap_boundary_test)]
extern "C" fn test_heap_boundary() -> ! {
    use std::hint::black_box;

    let start = ptr::addr_of!(__heap_start).addr();
    let end = ptr::addr_of!(__heap_end).addr();
    let capacity = end - start - size_of::<Block>();
    let alignment = align_of::<Block>();
    let fits = black_box(Layout::from_size_align(capacity, alignment).unwrap());
    let too_large = black_box(Layout::from_size_align(capacity + 1, alignment).unwrap());
    // SAFETY: the entry point runs on an empty arena before the verifier starts.
    unsafe {
        assert!(ALLOCATOR.alloc(too_large).is_null());
        let pointer = ALLOCATOR.alloc(fits);
        assert!(!pointer.is_null() && pointer.addr() + capacity == end);
        assert!(ALLOCATOR
            .realloc(pointer, fits, black_box(capacity + 1))
            .is_null());
        ALLOCATOR.dealloc(pointer, fits);
    }
    crate::guest_main()
}

#[cfg(feature = "ledger")]
pub fn stats() -> Stats {
    // SAFETY: the guest has one hart and no interrupt handlers.
    unsafe { STATS }
}

pub fn input() -> Result<&'static [u8], u64> {
    // SAFETY: the first aligned aperture word holds the outer public input length.
    let supplied = unsafe { ptr::read_volatile(INPUT_ADDRESS as *const u64) } as usize;
    if !(LENGTH_WORD_BYTES..=REQUEST_LIMIT).contains(&supplied) {
        return Err(1);
    }
    let address = INPUT_ADDRESS + LENGTH_WORD_BYTES;
    // SAFETY: the checked length stays inside the immutable public input aperture.
    let bytes = unsafe { slice::from_raw_parts(ptr::with_exposed_provenance(address), supplied) };
    let declared = u64::from_le_bytes(*bytes.first_chunk().ok_or(1u64)?) as usize;
    if declared < LENGTH_WORD_BYTES {
        return Err(1);
    }
    let (request, suffix) = bytes.split_at_checked(declared).ok_or(1u64)?;
    if suffix.iter().any(|&byte| byte != 0) {
        return Err(2);
    }
    Ok(request)
}

fn report_failure() {}

#[no_mangle]
pub extern "C" fn sys_rand(_buffer: *mut u32, _words: usize) {
    census_abort();
}
