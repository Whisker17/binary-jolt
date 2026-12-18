#![no_std]
#![no_main]

#[path = "../binperf.rs"]
mod binperf;
#[path = "../common.rs"]
mod common;

use binperf::{INNER, PRECOMPILE};

#[no_mangle]
extern "C" fn guest_main() -> ! {
    common::finish(binperf::run::<INNER, PRECOMPILE>(common::input()))
}
