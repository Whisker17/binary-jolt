//! MMIO for the node's public statement and untrusted advice stream.

use crate::{guest_main as entry, recursion_union::Status};
use binary_jolt_verifier::join::union::NodePublicInput;
use std::slice;

const TRACK_ALLOCATOR_STATS: bool = false;

include!(concat!(env!("OUT_DIR"), "/node-io.rs"));
include!("runtime_core.rs");

pub fn input() -> Result<(&'static [u8], &'static [u8]), Status> {
    // SAFETY: the aligned input aperture always contains its first word.
    let length = unsafe { ptr::read_volatile(INPUT_ADDRESS as *const u64) };
    let length = usize::try_from(length).map_err(|_| Status::Frame)?;
    if !(size_of::<u64>()..=INPUT_BYTES).contains(&length) {
        return Err(Status::Frame);
    }
    // SAFETY: the checked length fits in the immutable MMIO input aperture.
    let public =
        unsafe { slice::from_raw_parts(ptr::with_exposed_provenance(INPUT_ADDRESS), length) };
    let request = NodePublicInput::parse(public).map_err(|_| Status::Frame)?;
    let advice_bytes = usize::try_from(request.advice_bytes).map_err(|_| Status::Frame)?;
    if advice_bytes > ADVICE_BYTES || !advice_bytes.is_multiple_of(size_of::<u64>()) {
        return Err(Status::Frame);
    }
    // SAFETY: the checked length fits the immutable advice aperture. The linker
    // aligns its start for direct borrowing of the stream's padded word slices.
    let advice = unsafe {
        slice::from_raw_parts(ptr::with_exposed_provenance(ADVICE_ADDRESS), advice_bytes)
    };
    Ok((public, advice))
}

fn report_failure() {}

#[no_mangle]
pub extern "C" fn sys_rand(_buffer: *mut u32, _words: usize) {
    census_abort();
}
