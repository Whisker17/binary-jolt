//! Manual advice benchmark, run once per process with the external benchmark lock.
//!
//! Build with native CPU code generation and release-equivalent assertions, then run
//! `rest --exact advice::benchmark::measure_advice --ignored --nocapture` under
//! `RAYON_NUM_THREADS=4` and the benchmark lock. Select `BJ_ADVICE_BENCH_LOG_T=22|24`
//! and `BJ_ADVICE_BENCH_BYTES=0|32|4096`. The reserved capacity is always 4096 bytes.
use super::Fixture;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    prover::{prove, prove_with_untrusted_advice},
};
use binary_jolt_verifier::format::{ProofKind, FORMAT_EPOCH};
use binary_jolt_verifier::{advice::AdvicePolicy, verifier::Single};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::{Arc, Mutex},
    time::Instant,
};
use tracing::{span::Id, Subscriber};
use tracing_subscriber::{
    filter::filter_fn,
    layer::{Context, Layer, SubscriberExt},
    registry::{LookupSpan, Registry},
};

const PHASES: [&str; 5] = [
    "rv64i.memory.read",
    "rv64i.memory.value",
    "rv64i.advice.commit",
    "rv64i.advice.reduction",
    "rv64i.advice.opening",
];

#[derive(Clone, Default)]
struct PhaseTiming(Arc<Mutex<BTreeMap<&'static str, f64>>>);

struct Started(Instant);

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for PhaseTiming {
    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        let span = context.span(id).unwrap();
        span.extensions_mut().insert(Started(Instant::now()));
    }

    fn on_exit(&self, id: &Id, context: Context<'_, S>) {
        let span = context.span(id).unwrap();
        let start = span.extensions_mut().remove::<Started>().unwrap();
        let elapsed = start.0.elapsed().as_secs_f64() * 1000.0;
        *self
            .0
            .lock()
            .unwrap()
            .entry(span.metadata().name())
            .or_default() += elapsed;
    }
}

impl PhaseTiming {
    fn milliseconds(&self, name: &str) -> f64 {
        self.0
            .lock()
            .unwrap()
            .get(name)
            .copied()
            .unwrap_or_default()
    }
}

// keep: (a) the manual benchmark proves and verifies each supported advice size
#[test]
#[ignore = "manual benchmark under the benchmark lock, see module instructions"]
#[expect(
    clippy::print_stdout,
    reason = "the benchmark emits one machine-readable measurement"
)]
#[expect(
    clippy::assertions_on_constants,
    reason = "the run guard lets debug builds compile the ignored benchmark"
)]
fn measure_advice() {
    assert!(
        !cfg!(debug_assertions),
        "build with CARGO_PROFILE_TEST_DEBUG_ASSERTIONS=false"
    );
    let log_t = std::env::var("BJ_ADVICE_BENCH_LOG_T")
        .unwrap()
        .parse::<u8>()
        .unwrap();
    assert!(matches!(log_t, 22 | 24));
    let byte_length = std::env::var("BJ_ADVICE_BENCH_BYTES")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    assert!(matches!(byte_length, 0 | 32 | 4096));
    assert_eq!(rayon::current_num_threads(), 4);
    let phases = PhaseTiming::default();
    let layer = phases
        .clone()
        .with_filter(filter_fn(|metadata| PHASES.contains(&metadata.name())));
    let subscriber = Registry::default().with(layer);
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let mut bytes = vec![0; byte_length];
    bytes.iter_mut().take(32).for_each(|byte| *byte = 0x23);
    let fixture = Fixture::new(&bytes, 4096, log_t, None, true);
    let backend = BinaryJoltBackend::optimized();
    let policy = if bytes.is_empty() {
        AdvicePolicy::Forbid
    } else {
        AdvicePolicy::Require
    };
    let started = Instant::now();
    let proof = if bytes.is_empty() {
        prove(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            &backend,
        )
    } else {
        prove_with_untrusted_advice(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            &backend,
            &bytes,
        )
    }
    .unwrap();
    let prove_total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    fixture.verify(&proof, Single(policy)).unwrap();
    let verify_ms = started.elapsed().as_secs_f64() * 1000.0;
    let wire = proof;
    let header =
        binary_jolt_verifier::proof::inspect(&wire, &fixture.preprocessing, &fixture.statement)
            .unwrap();
    let execution_digest = header.advice().map(|advice| {
        let mut hex = String::with_capacity(64);
        for byte in advice.digest {
            write!(hex, "{byte:02x}").unwrap();
        }
        hex
    });
    println!(
        "BENCHMARK_JSON={}",
        json!({
            "log_T": log_t,
            "advice_bytes": byte_length,
            "capacity_bytes": 4096,
            "format_epoch": FORMAT_EPOCH,
            "proof_kind": ProofKind::inspect(&wire).unwrap().0 as u8,
            "n_max": header.advice().map(|advice| advice.n_max),
            "execution_digest": execution_digest,
            "log_W_words": header.advice().map(|advice| advice.identity.region().log_words()),
            "metrics": {
                "prove_total_ms": prove_total_ms,
                "verify_ms": verify_ms,
                "memory_read_ms": phases.milliseconds(PHASES[0]),
                "memory_value_ms": phases.milliseconds(PHASES[1]),
                "advice_commit_ms": phases.milliseconds(PHASES[2]),
                "advice_reduce_ms": phases.milliseconds(PHASES[3]),
                "advice_open_ms": phases.milliseconds(PHASES[4]),
                "proof_bytes": wire.len(),
            }
        })
    );
}
