//! The continuation benchmark accepts Keccak streaming with the parallel
//! source tracer, and still requires streaming for the parallel tracer.
#![cfg(feature = "test-utils")]
#![expect(clippy::expect_used, reason = "option-parser fixture assertions")]

use crate::continuation_cpu::{CompleteModeConflict, Options};
use std::error::Error;

fn parse(flags: &[&str]) -> Result<Options, Box<dyn Error + Send + Sync>> {
    let base = ["--guest", "jeth", "--elf", "unused"];
    Options::parse(
        base.iter()
            .chain(flags)
            .map(|arg| arg.to_string())
            .collect(),
    )
}

#[test]
fn keccak_parallel_trace_is_accepted_in_both_orders() {
    for flags in [
        ["--stream", "--keccak", "--parallel-trace"],
        ["--stream", "--parallel-trace", "--keccak"],
    ] {
        let options = parse(&flags);
        assert!(
            options
                .as_ref()
                .is_ok_and(|options| options.trace_parallel && options.configuration.xkeccak()),
            "{flags:?}"
        );
    }
    assert!(parse(&["--keccak", "--parallel-trace"]).is_err());
}

#[test]
fn jeth_integer_sample_requires_the_benchmark_descriptor() {
    let mut flags = [
        "--stream",
        "--keccak",
        "--chunks",
        "2",
        "--sample-chunks",
        "1",
        "--family-protocol",
        "bitz",
    ];
    assert!(parse(&flags).is_err());
    flags[7] = "staged";
    assert!(parse(&flags).is_ok());
}

#[test]
fn complete_staged_run_requires_the_cpu_block_configuration() {
    let complete = [
        "--stream",
        "--keccak",
        "--family-protocol",
        "staged",
        "--complete",
    ];
    let options = parse(&complete).expect("complete benchmark route");
    assert!(options.complete_staged());
    assert_eq!(options.chunks, None);

    for (rejected, expected) in [
        (
            ["--configuration", "rv64im"],
            CompleteModeConflict::Configuration,
        ),
        (
            ["--sample-chunks", "0"],
            CompleteModeConflict::SelectedChunk,
        ),
        (["--command", "census"], CompleteModeConflict::Command),
    ] {
        let error = parse(&[complete.as_slice(), &rejected].concat())
            .err()
            .expect("complete mode option conflict");
        assert!(
            error.downcast_ref::<CompleteModeConflict>() == Some(&expected),
            "wrong error for {rejected:?}: {error:?}"
        );
        assert_eq!(
            format!("{error:?}"),
            r#""staged requires CPU streaming M+Keccak with isolated --sample-chunks or RV64IM+Zicclsm with --complete""#
        );
    }
}

#[test]
fn complete_portable_integer_stream_defaults_to_the_staged_route() {
    let portable = [
        "--stream",
        "--guest",
        "fibonacci",
        "--elf",
        "unused",
        "--log-t",
        "26",
    ];
    for completion in [&["--complete"][..], &["--scale", "2"]] {
        let options = Options::parse(
            portable
                .iter()
                .chain(completion)
                .map(|arg| arg.to_string())
                .collect(),
        )
        .expect("complete portable benchmark route");
        assert!(options.complete_staged());
        assert!(!options.configuration.xkeccak());
    }
}

// keep: (a) retired and unknown command names fail before any setup
#[test]
fn unsupported_commands_are_rejected() {
    for command in ["kit2", "kit2-precheck", "no-such-command"] {
        for stream in [&[][..], &["--stream"]] {
            let error = parse(&[stream, &["--command", command]].concat())
                .err()
                .expect("unsupported command");
            assert!(
                error.to_string().starts_with("unknown --command"),
                "{command}: {error}"
            );
        }
    }
    assert!(parse(&["--command", "whir", "--device", "cpu"]).is_ok());
}

// keep: (a) selected-chunk sampling accepts the production family protocol
#[test]
fn selected_chunk_sampling_accepts_the_production_protocol() {
    let flags = [
        "--stream",
        "--keccak",
        "--chunks",
        "2",
        "--sample-chunks",
        "1",
        "--family-protocol",
        "production",
    ];
    let options = parse(&flags).expect("production sample");
    assert_eq!(options.family_protocol, "production");
    assert_eq!(options.command, "sample");
}

#[cfg(feature = "trace-timing")]
#[test]
fn xbigint_requires_the_complete_advised_cpu_configuration() {
    let flags = [
        "--stream",
        "--keccak",
        "--family-protocol",
        "staged",
        "--complete",
        "--untrusted-advice",
        "--xbigint",
    ];
    let options = parse(&flags).expect("mixed advised CPU run");
    assert!(options.configuration.xbigint());
    assert!(options.configuration.xkeccak());
    assert!(options.configuration.zicclsm());
    assert!(options.configuration.m());
    assert!(options.complete_staged());
    for missing in ["--keccak", "--complete", "--untrusted-advice", "--stream"] {
        let rejected = flags
            .iter()
            .copied()
            .filter(|flag| *flag != missing)
            .collect::<Vec<_>>();
        assert!(parse(&rejected).is_err(), "accepted without {missing}");
    }
    assert!(parse(&[flags.as_slice(), &["--configuration", "rv64im"]].concat()).is_err());
}
