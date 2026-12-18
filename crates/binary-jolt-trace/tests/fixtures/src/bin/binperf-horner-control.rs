#![no_std]
#![no_main]

#[path = "../binperf.rs"]
mod binperf;
#[path = "../common.rs"]
mod common;

use binperf::{CONTROL, HORNER};

#[no_mangle]
extern "C" fn guest_main() -> ! {
    common::finish(binperf::run::<HORNER, CONTROL>(common::input()))
}
