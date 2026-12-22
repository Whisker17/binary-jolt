use super::{perfetto, Lifetime, Profile, Sample, SpanProfiler};
use crate::{
    backend::BinaryJoltBackend,
    prover::{prove_owned, CpuBackend},
    witness_fixtures::{
        asm,
        bigint_fixture::{trace_configured_calls_with_m, Call, MBlock},
        binary_fixture::{self, binary_word, Prepared},
    },
};
use binary_jolt_arith::FamilyKind;
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ALL_XBIGINT},
        Admission,
    },
    program::ProgramMode,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use serde_json::Value;
use std::{
    error::Error,
    time::{Duration, Instant},
};
use tracing::{field::Empty, info_span, subscriber, Span};
use tracing_subscriber::{filter::LevelFilter, layer::SubscriberExt, Registry};

fn check_profile(prepared: Prepared<WhirBits>, stages: &[&str]) -> Result<(), Box<dyn Error>> {
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = prepared;
    let backend = BinaryJoltBackend::optimized();
    let profiler = SpanProfiler::default();
    let subscriber = Registry::default()
        .with(LevelFilter::INFO)
        .with(profiler.clone());
    let (proof, elapsed) = subscriber::with_default(subscriber, || {
        let start = Instant::now();
        let proof = prove_owned(
            &preprocessing,
            &statement,
            witness,
            &backend,
            &CpuBackend,
            |_| {},
        );
        (proof, start.elapsed())
    });
    let proof = proof?;
    let report = profiler.finish(elapsed);
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    for &name in stages {
        assert!(
            report
                .top_level_spans
                .iter()
                .any(|s| s.name == name && s.metrics.wall_ms > 0.0),
            "missing stage {name}"
        );
    }
    for family in [FamilyKind::CarrylessMultiply, FamilyKind::GfMultiply] {
        let name = format!("{family:?}");
        assert!(
            report.spans.iter().any(|s| {
                s.name.starts_with("mext.binary.")
                    && s.fields.get("family").and_then(Value::as_u64)
                        == Some(u64::from(family.code()))
                    && s.fields.get("family_name").and_then(Value::as_str) == Some(name.as_str())
                    && s.enters > 0
                    && s.metrics.wall_ms > 0.0
            }),
            "missing {family:?} work"
        );
    }
    assert!(
        report.unaccounted_ms.abs() / report.prove_ms <= 0.05,
        "{} ms unaccounted out of {} ms",
        report.unaccounted_ms,
        report.prove_ms
    );
    Ok(())
}

// keep: (c) The six live add-ons and the recursion node's binary families have distinct measured work.
#[test]
fn full_and_node_profiles_account_for_proving() -> Result<(), Box<dyn Error>> {
    let extensions = [
        binary_word(0x33, 5, 1, 16, 5, 6),    // clmul
        binary_word(0x0b, 0x60, 0, 18, 4, 6), // fmul128
        asm::auipc(20, 1),
        asm::sd(20, 7, 7),
        asm::ld(21, 20, 7),
    ];
    let full = trace_configured_calls_with_m(
        8,
        &[Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0]), Call::Keccak],
        RV64IM_ALL_XBIGINT,
        MBlock::Run(&extensions),
        &Admission::fixture::<WhirBits>(RV64IM_ALL_XBIGINT, ProgramMode::Public),
    );
    check_profile(
        full,
        &[
            "rv64i.commit",
            "rv64i.bitz",
            "rv64i.bigint",
            "rv64i.keccak.native_stream",
            "rv64i.spartan.outer",
            "rv64i.reduce.cycles",
            "rv64i.open",
        ],
    )?;

    let node = rows::node()?.fields().configuration;
    assert!(node.xgf128());
    let mode = ProgramMode::Committed;
    let guest = binary_fixture::prepare_with_scheme::<WhirBits>(
        node,
        mode,
        (),
        &Admission::fixture::<WhirBits>(node, mode),
    );
    check_profile(
        guest,
        &["rv64i.commit", "rv64i.reduce.cycles", "rv64i.open"],
    )
}

// keep: (a) startup profiling excludes segment work and ends before proof profiling
#[test]
fn scoped_prefix_keeps_only_startup_phases() {
    let profiler = SpanProfiler::default();
    let start = Instant::now();
    {
        let _guard = profiler.scoped_prefix("continuation.block.pre.");
        let _scout = info_span!("continuation.block.pre.scout").entered();
        let _segment = info_span!("trace.scout").entered();
        let _cut = info_span!("continuation.block.pre.size_cut", chunk = 1).entered();
    }
    info_span!("continuation.block.pre.after").in_scope(|| ());
    let profile = profiler.finish(start.elapsed());
    assert_eq!(profile.spans.len(), 2);
    assert_eq!(profile.spans[0].name, "continuation.block.pre.scout");
    assert_eq!(profile.spans[1].parent_id, Some(profile.spans[0].id));
    assert_eq!(profile.spans[1].fields["chunk"], 1);
}

// keep: (c) Concurrent worker entries count once and preserve late fields.
#[test]
fn worker_entries_share_active_time() {
    let profiler = SpanProfiler::default();
    let start = Instant::now();
    subscriber::with_default(Registry::default().with(profiler.clone()), || {
        let _proof = info_span!("rv64i.prove").entered();
        let stage = info_span!("rv64i.commit", kind = "cpu", opcode = Empty);
        let _entered = stage.enter();
        let _marker = info_span!("unentered");
        let first = info_span!("worker", family = "gf");
        let second = info_span!("worker", family = "carryless");
        let _ = first.in_scope(|| rayon::join(|| first.in_scope(|| ()), || first.in_scope(|| ())));
        second.in_scope(|| ());
        let _ = stage.record("opcode", 7_u64);
    });
    let report = profiler.finish(start.elapsed());
    assert_eq!(report.top_level_spans.len(), 1);
    let stage = &report.spans[report.top_level_spans[0].id];
    assert_eq!(stage.name, "rv64i.commit");
    assert_eq!(stage.fields["opcode"], 7);
    let workers: Vec<_> = report.spans.iter().filter(|s| s.name == "worker").collect();
    assert_eq!(workers.len(), 2);
    assert_eq!(workers[0].enters, 3);
    assert_eq!(workers[0].parent_id, Some(stage.id));
    assert_ne!(workers[0].fields["family"], workers[1].fields["family"]);
    let workers_ms: f64 = workers.iter().map(|s| s.metrics.wall_ms).sum();
    assert!((stage.self_ms + workers_ms - stage.metrics.wall_ms).abs() < 1e-6);
    let marker = &report.spans[2];
    assert_eq!(marker.name, "unentered");
    assert_eq!(marker.enters, 0);
    assert_eq!(marker.metrics.wall_ms, 0.0);
    assert_eq!(marker.self_ms, 0.0);
    assert_eq!(marker.metrics.ri_cycles, None);
    assert_eq!(marker.metrics.rss_delta_bytes, None);
}

// keep: (b) Snapshot handles coexist across the join even when their closures run sequentially.
#[test]
fn disjoint_entries_leave_idle_time_on_the_parent() {
    let profiler = SpanProfiler::default();
    let start = Instant::now();
    let (first_ms, second_ms, idle_ms) =
        subscriber::with_default(Registry::default().with(profiler.clone()), || {
            let _parent = info_span!("rv64i.prove").entered();
            let first = info_span!("incoming");
            let second = info_span!("outgoing");
            let measure = |span: &Span| {
                let begin = Instant::now();
                span.in_scope(|| ());
                begin.elapsed().as_secs_f64() * 1e3
            };
            let second_ms = measure(&second);
            let gap = Instant::now();
            let _idle = info_span!("marker");
            let idle_ms = gap.elapsed().as_secs_f64() * 1e3;
            let first_ms = measure(&first);
            (first_ms, second_ms + measure(&second), idle_ms)
        });
    let report = profiler.finish(start.elapsed());
    let parent = &report.spans[0];
    assert!(parent.self_ms >= idle_ms);
    assert_eq!(report.top_level_spans.len(), 2);
    assert_eq!(report.overlap_ms, 0.0);
    for (stage, limit) in report.top_level_spans.iter().zip([second_ms, first_ms]) {
        let span = &report.spans[stage.id];
        assert!(span.metrics.wall_ms > 0.0 && span.metrics.wall_ms <= limit);
        assert!((span.self_ms - span.metrics.wall_ms).abs() < 1e-6);
        assert_eq!(stage.metrics.wall_ms, span.metrics.wall_ms);
    }
    let active = report.spans[1].metrics.wall_ms + report.spans[2].metrics.wall_ms;
    assert!((parent.self_ms + active - parent.metrics.wall_ms).abs() < 1e-6);
    assert!((report.prove_ms - report.unaccounted_ms - active).abs() < 1e-6);
}

// keep: (a) Every benchmark summary enforces the same inclusive two-sided coverage limit.
#[test]
fn reporting_requires_positive_elapsed_and_at_most_five_percent_unaccounted() {
    for (elapsed, residual, accepted) in [
        (100.0, 5.0, true),
        (100.0, -5.0, true),
        (100.0, 6.0, false),
        (100.0, -6.0, false),
        (0.0, 0.0, false),
    ] {
        let report = Profile {
            spans: Vec::new(),
            top_level_spans: Vec::new(),
            prove_ms: elapsed,
            unaccounted_ms: residual,
            overlap_ms: 0.0,
            timeline: Default::default(),
            omit_lifetime_peak: false,
        };
        let mut summary = Value::Null;
        assert_eq!(report.add_to(&mut summary).is_ok(), accepted);
        assert_eq!(summary.is_object(), accepted);
    }
}

// keep: (c) Triple overlap counts once and a contained interval contributes no disjoint time.
#[test]
fn overlapping_stages_preserve_disjoint_wall_time() -> Result<(), Box<dyn Error>> {
    let profiler = SpanProfiler::default();
    let origin = Instant::now();
    {
        let mut run = profiler.0.lock().map_err(|_| "poisoned profiler")?;
        for name in ["rv64i.prove", "first", "second", "nested", "last"] {
            run.spans.push(Lifetime {
                name,
                parent_id: (name != "rv64i.prove").then_some(0),
                enters: 1,
                ..Lifetime::default()
            });
        }
        for (ms, id, entering) in [
            (0, 0, true),
            (0, 1, true),
            (2, 2, true),
            (3, 3, true),
            (4, 3, false),
            (6, 1, false),
            (7, 4, true),
            (8, 2, false),
            (9, 4, false),
            (10, 0, false),
        ] {
            run.transition(
                id,
                entering,
                Sample {
                    at: origin + Duration::from_millis(ms),
                    process: Default::default(),
                },
            );
        }
    }
    let profile = profiler.finish(Duration::from_millis(10));
    assert_eq!(profile.overlap_ms, 5.0);
    assert_eq!(profile.unaccounted_ms, 1.0);
    let wall: Vec<_> = profile
        .top_level_spans
        .iter()
        .map(|s| s.metrics.wall_ms)
        .collect();
    assert_eq!(wall, [6.0, 2.0, 1.0]);
    Ok(())
}

// keep: (b) Non-LIFO exits must preserve each interval without crossings on a Perfetto track.
#[test]
fn perfetto_preserves_crossing_entries() -> Result<(), Box<dyn Error>> {
    let profiler = SpanProfiler::default();
    let origin = Instant::now();
    let at = |us| origin + Duration::from_micros(us);
    {
        let mut run = profiler.0.lock().map_err(|_| "poisoned profiler")?;
        for name in ["outer", "first", "second", "child"] {
            run.spans.push(Lifetime {
                name,
                parent_id: (name == "child").then_some(2),
                ..Lifetime::default()
            });
        }
        let timeline = &mut run.timeline;
        timeline.enter(0, at(0));
        timeline.enter(1, at(1));
        timeline.enter(2, at(2));
        timeline.enter(3, at(3));
        timeline.enter(2, at(3));
        timeline.exit(2, at(4));
        timeline.exit(3, at(4));
        timeline.exit(1, at(5));
        timeline.exit(2, at(7));
        timeline.finish(at(8));
    }
    let profile = profiler.finish(Duration::from_micros(8));
    let mut bytes = Vec::new();
    perfetto::write_trace(&mut bytes, &[&profile])?;
    let trace: Value = serde_json::from_slice(&bytes)?;
    let events = trace["traceEvents"].as_array().ok_or("missing events")?;
    let spans: Vec<_> = events.iter().filter(|e| e["ph"] == "X").collect();
    let expected = [(0, 0, 8), (1, 1, 4), (2, 2, 5), (3, 3, 1), (2, 3, 1)];
    assert_eq!(spans.len(), expected.len());
    for (event, (id, start, duration)) in spans.iter().zip(expected) {
        assert_eq!(event["args"]["span_id"], id);
        assert_eq!(event["ts"], f64::from(start));
        assert_eq!(event["dur"], f64::from(duration));
    }
    assert_eq!(spans[0]["tid"], spans[1]["tid"]);
    assert_ne!(spans[1]["tid"], spans[2]["tid"]);
    assert_eq!(spans[2]["tid"], spans[3]["tid"]);
    Ok(())
}

// keep: (a) Perfetto needs one complete event per entry, named threads and live memory counters.
#[test]
fn perfetto_trace_events() -> Result<(), Box<dyn Error>> {
    let profiler = SpanProfiler::default();
    let start = Instant::now();
    subscriber::with_default(Registry::default().with(profiler.clone()), || {
        let span = info_span!("router.stage", part = "input");
        span.in_scope(|| ());
        span.in_scope(|| ());
    });
    let report = profiler.finish(start.elapsed());
    let mut bytes = Vec::new();
    perfetto::write_trace(&mut bytes, &[&report])?;
    let trace: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(trace["displayTimeUnit"], "ms");
    let events = trace["traceEvents"].as_array().ok_or("missing events")?;
    let thread = events
        .iter()
        .find(|e| e["ph"] == "M")
        .ok_or("missing thread")?;
    assert_eq!(thread["name"], "thread_name");
    assert!(thread["args"]["name"].is_string());
    let spans: Vec<_> = events.iter().filter(|e| e["ph"] == "X").collect();
    assert_eq!(spans.len(), 2);
    for event in spans {
        assert_eq!(event["name"], "router.stage");
        assert_eq!(event["cat"], "router");
        assert_eq!(event["tid"], thread["tid"]);
        for key in ["ts", "dur", "pid", "tid"] {
            assert!(event[key].is_number());
        }
        let args = &event["args"];
        assert_eq!(args["fields"]["part"], "input");
        assert_eq!(args["enters"], 2);
        for key in ["self_ms", "rss_delta_mib", "max_phys_mib"] {
            assert!(args[key].is_number());
        }
    }
    for name in ["phys_mib", "rss_mib"] {
        assert!(events.iter().any(|e| e["ph"] == "C"
            && e["name"] == name
            && e["ts"].is_number()
            && e["args"]["value"].is_number()));
    }
    Ok(())
}

// keep: (a) warm per-request metrics omit lifetime peak while cold keeps base fields.
#[test]
fn take_process_lifetime_peak_strips_warm_per_request_metrics() -> Result<(), Box<dyn Error>> {
    let profiler = SpanProfiler::default();
    let start = Instant::now();
    subscriber::with_default(Registry::default().with(profiler.clone()), || {
        let _unentered = info_span!("cold.unentered");
        info_span!("warm.stage").in_scope(|| ());
    });
    let mut report = profiler.finish(start.elapsed());

    let cold_json = serde_json::to_value(&report)?;
    let cold_unentered = cold_json["spans"][0]
        .as_object()
        .ok_or("missing cold unentered span")?;
    assert_eq!(cold_unentered["name"], "cold.unentered");
    assert_eq!(cold_unentered.get("max_phys_kib"), Some(&Value::Null));
    let cold_span = cold_json["spans"][1]
        .as_object()
        .ok_or("missing cold entered span")?;
    assert_eq!(cold_span["name"], "warm.stage");
    assert!(cold_span["max_phys_kib"].is_number());
    let cold_stage = cold_json["top_level_spans"][0]
        .as_object()
        .ok_or("missing cold stage")?;
    assert_eq!(cold_stage["name"], "warm.stage");
    assert!(cold_stage["max_phys_kib"].is_number());

    let mut cold_perfetto = Vec::new();
    perfetto::write_trace(&mut cold_perfetto, &[&report])?;
    let cold_trace: Value = serde_json::from_slice(&cold_perfetto)?;
    let cold_events = cold_trace["traceEvents"]
        .as_array()
        .ok_or("missing cold events")?;
    let cold_x_events: Vec<_> = cold_events.iter().filter(|e| e["ph"] == "X").collect();
    assert_ne!(cold_x_events, [] as [&Value; 0]);
    for event in cold_x_events {
        assert!(event["args"]["max_phys_mib"].is_number());
    }

    let saved_peak = report.spans[1].metrics.max_phys_kib.take();
    let mut cold_null_perfetto = Vec::new();
    perfetto::write_trace(&mut cold_null_perfetto, &[&report])?;
    let cold_null_trace: Value = serde_json::from_slice(&cold_null_perfetto)?;
    let cold_null_events = cold_null_trace["traceEvents"]
        .as_array()
        .ok_or("missing cold null events")?;
    for event in cold_null_events.iter().filter(|e| e["ph"] == "X") {
        let args = event["args"].as_object().ok_or("bad cold null args")?;
        assert_eq!(args.get("max_phys_mib"), Some(&Value::Null));
    }
    report.spans[1].metrics.max_phys_kib = saved_peak;

    let lifetime_peak = report.take_process_lifetime_peak_kib();
    assert!(lifetime_peak.is_some());

    let warm_json = serde_json::to_value(&report)?;
    let warm_spans = warm_json["spans"].as_array().ok_or("missing warm spans")?;
    assert_eq!(warm_spans.len(), 2);
    for span in warm_spans {
        let obj = span.as_object().ok_or("warm span is not an object")?;
        assert!(obj.get("max_phys_kib").is_none());
    }
    let warm_stages = warm_json["top_level_spans"]
        .as_array()
        .ok_or("missing warm stages")?;
    assert_eq!(warm_stages.len(), 1);
    for stage in warm_stages {
        let obj = stage.as_object().ok_or("warm stage is not an object")?;
        assert!(obj.get("max_phys_kib").is_none());
    }
    let warm_spans_json = report.spans_json();
    let warm_spans_arr = warm_spans_json.as_array().ok_or("missing spans_json")?;
    assert_eq!(warm_spans_arr.len(), 2);
    for span in warm_spans_arr {
        let obj = span.as_object().ok_or("bad spans_json entry")?;
        assert!(obj.get("max_phys_kib").is_none());
    }

    let mut bytes = Vec::new();
    perfetto::write_trace(&mut bytes, &[&report])?;
    let trace: Value = serde_json::from_slice(&bytes)?;
    let events = trace["traceEvents"].as_array().ok_or("missing events")?;
    let warm_x_events: Vec<_> = events.iter().filter(|e| e["ph"] == "X").collect();
    assert_ne!(warm_x_events, [] as [&Value; 0]);
    for event in warm_x_events {
        let args = event["args"]
            .as_object()
            .ok_or("warm event args is not an object")?;
        assert!(args.get("max_phys_mib").is_none());
    }
    Ok(())
}
