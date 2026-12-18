use std::{
    io::Error,
    process::Command,
    sync::mpsc::{channel, RecvTimeoutError},
    thread,
    time::Duration,
};

use crate::PipelineResult;

fn rss() -> PipelineResult<u64> {
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()?;
    if !output.status.success() {
        return Err(Error::other("ps could not sample node RSS").into());
    }
    let kib = std::str::from_utf8(&output.stdout)?.trim().parse::<u64>()?;
    Ok(kib
        .checked_mul(1024)
        .ok_or_else(|| Error::other("node RSS overflow"))?)
}

pub(super) fn measure<T>(prove: impl FnOnce() -> PipelineResult<T>) -> PipelineResult<(T, u64)> {
    let initial = rss()?;
    let (done, samples) = channel::<()>();
    thread::scope(|scope| {
        let sampler = scope.spawn(move || {
            let mut peak = initial;
            while samples.recv_timeout(Duration::from_millis(50)) == Err(RecvTimeoutError::Timeout)
            {
                peak = peak.max(rss().map_err(|error| error.to_string())?);
            }
            Ok::<_, String>(peak)
        });
        let result = prove();
        drop(done);
        let peak = sampler
            .join()
            .map_err(|_| Error::other("node RSS sampler stopped"))??;
        Ok((result?, peak))
    })
}
