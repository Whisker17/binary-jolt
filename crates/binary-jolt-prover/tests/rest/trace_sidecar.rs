#![expect(
    clippy::unwrap_used,
    reason = "fixture setup and trace failures fail the regression"
)]

#[path = "../../benches/support/chrome_trace.rs"]
mod chrome_trace;

use chrome_trace::TraceCpu;
use serde_json::Value;
use std::{
    fs::File,
    io::{Error as IoError, ErrorKind, Result as IoResult, Write},
    time::{SystemTime, UNIX_EPOCH},
};
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::{layer::SubscriberExt, registry::Registry};

#[derive(Clone, Copy)]
enum Failure {
    Write,
    Flush,
}

impl Write for Failure {
    fn write(&mut self, bytes: &[u8]) -> IoResult<usize> {
        match self {
            Self::Write => Err(IoError::new(ErrorKind::PermissionDenied, "write failed")),
            Self::Flush => Ok(bytes.len()),
        }
    }

    fn flush(&mut self) -> IoResult<()> {
        match self {
            Self::Write => Ok(()),
            Self::Flush => Err(IoError::other("flush failed")),
        }
    }
}

#[test]
fn sidecar_writer_reports_write_and_flush_failures() {
    for failure in [Failure::Write, Failure::Flush] {
        assert!(TraceCpu::default().write(failure).is_err());
    }
}

#[test]
fn sidecar_creation_failure_preserves_primary_trace() {
    let directory = std::env::temp_dir().join(format!(
        "binary-jolt-sidecar-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let trace = directory.join("trace.json");
    let sidecar = directory.join("trace.json.cpu.json");
    std::fs::create_dir(&sidecar).unwrap();
    let cpu = TraceCpu::default();
    let (layer, guard) = ChromeLayerBuilder::new()
        .writer(File::create(&trace).unwrap())
        .include_locations(false)
        .build();
    let subscriber = Registry::default().with(cpu.clone()).with(layer);
    tracing::subscriber::with_default(subscriber, || {
        let _span = tracing::info_span!("sidecar.regression").entered();
    });
    drop(guard);
    cpu.write_sidecar(trace.to_str().unwrap());
    let events: Value = serde_json::from_reader(File::open(&trace).unwrap()).unwrap();
    let events = events.as_array().unwrap();
    assert!(events
        .iter()
        .any(|event| { event["name"] == "sidecar.regression" && event["ph"] == "B" }));
    assert!(events
        .iter()
        .any(|event| { event["name"] == "sidecar.regression" && event["ph"] == "E" }));
    assert!(sidecar.is_dir());
    std::fs::remove_dir_all(directory).unwrap();
}
