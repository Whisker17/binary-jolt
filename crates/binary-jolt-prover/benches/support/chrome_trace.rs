use libc::{clock_gettime, clockid_t as ClockId, timespec as Timespec, CLOCK_THREAD_CPUTIME_ID};
use std::{
    error::Error,
    fs::File,
    io::{BufWriter, Write},
    sync::{Arc, Mutex, PoisonError},
};
use tracing::{span::Id, Subscriber};
use tracing_subscriber::{
    layer::{Context, Layer},
    registry::LookupSpan,
};

type BenchError = Box<dyn Error + Send + Sync>;

type CpuEvent = (String, &'static str, char, u64);

#[derive(Clone, Default)]
pub(super) struct TraceCpu(Arc<Mutex<Vec<CpuEvent>>>);

impl TraceCpu {
    pub(super) fn write_sidecar(&self, path: &str) {
        if let Err(error) = File::create(format!("{path}.cpu.json"))
            .map_err(BenchError::from)
            .and_then(|file| self.write(BufWriter::new(file)))
        {
            let _ = writeln!(
                std::io::stderr().lock(),
                "CPU trace sidecar {path}.cpu.json could not be written: {error}"
            );
        }
    }

    pub(super) fn write(&self, mut output: impl Write) -> Result<(), BenchError> {
        serde_json::to_writer(
            &mut output,
            &*self.0.lock().unwrap_or_else(PoisonError::into_inner),
        )?;
        output.flush()?;
        Ok(())
    }

    fn record<S: Subscriber + for<'a> LookupSpan<'a>>(
        &self,
        id: &Id,
        context: Context<'_, S>,
        phase: char,
    ) {
        let Some(span) = context.span(id) else { return };
        if let Some(cpu_ns) = cpu_time(CLOCK_THREAD_CPUTIME_ID) {
            self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
                std::thread::current().name().map_or_else(
                    || format!("unnamed-{:?}", std::thread::current().id()),
                    str::to_owned,
                ),
                span.name(),
                phase,
                cpu_ns,
            ));
        }
    }
}

pub(super) fn cpu_time(clock: ClockId) -> Option<u64> {
    let mut time = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime initializes a valid timespec at this writable address.
    (unsafe { clock_gettime(clock, &raw mut time) } == 0)
        .then(|| time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64)
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for TraceCpu {
    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        self.record(id, context, 'B');
    }
    fn on_exit(&self, id: &Id, context: Context<'_, S>) {
        self.record(id, context, 'E');
    }
}
