use libc::{getrusage, rusage, RUSAGE_SELF};
use std::{io::Error, mem::MaybeUninit};

pub(crate) fn peak_rss() -> Result<u64, Error> {
    let mut usage = MaybeUninit::<rusage>::uninit();
    // SAFETY: getrusage initializes the pointed-to rusage on success.
    if unsafe { getrusage(RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(Error::last_os_error());
    }
    // SAFETY: the successful call initialized every field of usage.
    let usage = unsafe { usage.assume_init() };
    let bytes = u64::try_from(usage.ru_maxrss).map_err(Error::other)?;
    Ok(bytes * if cfg!(target_os = "macos") { 1 } else { 1024 })
}
