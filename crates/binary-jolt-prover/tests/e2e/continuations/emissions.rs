//! Every producer of an execution emits the frozen bytes of the batch prover.
use std::{fmt::Write as _, sync::mpsc::sync_channel, thread};

use binary_jolt_prover::continuation::handoff;
use sha2::{Digest, Sha256};

use super::*;

const FROZEN_PUBLIC: (usize, &str) = (
    11,
    "278b5349376435f37937551a74bf3f7362e00f415fc8a22f2649d6ca03870fe7",
);

fn assert_frozen(emitted: &[Vec<u8>]) {
    let mut digest = Sha256::new();
    for bytes in emitted {
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(bytes);
    }
    let digest = digest
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            write!(out, "{byte:02x}").unwrap();
            out
        });
    assert_eq!((emitted.len(), digest.as_str()), FROZEN_PUBLIC);
}

// keep: (d) batch and streamed chunks emit the same bytes, which are frozen for the public program
#[test]
fn frozen_rv64i_chunk_emissions() {
    for (mode, log_t, sizes) in [
        (ProgramMode::Public, LOG_12, None),
        (ProgramMode::Public, LOG_10, None),
        (ProgramMode::Committed, LOG_10, None),
        (ProgramMode::Public, LOG_10, Some(SHRINKING)),
        (ProgramMode::Committed, LOG_10, Some(SHRINKING)),
    ] {
        let e = rv64i(mode);
        let (p, s) = (&e.preprocessing, &e.statement);
        let batch = Run::prove(p, s, cut(p, s, log_t, &e.facts, sizes).unwrap()).emitted();
        let builder = builder(p, s, log_t, sizes).unwrap();
        assert_eq!(batch, Run::stream(p, s, builder, &e.facts).emitted());
        if mode == ProgramMode::Public && log_t == LOG_10 && sizes.is_none() {
            assert_frozen(&batch);
        }
    }
}

// keep: (d) chunks built ahead of their predecessor's proof, or cut during its build, keep their bytes
#[test]
fn overlapped_chunks_emit_the_frozen_bytes() {
    let e = rv64i(ProgramMode::Public);
    let (p, s, facts) = (&e.preprocessing, &e.statement, &e.facts);
    for staged in [false, true] {
        let mut run = Run::new(p, s, 0);
        let (mut builder, mut sealer) = builder(p, s, LOG_10, None)
            .unwrap()
            .into_prover(backend())
            .into_parts();
        let seal = |chunk| {
            let output = sealer.prove(chunk).map_err(|e| e.to_string())?;
            run.chunks.push(output.chunk);
            run.certificates.extend(output.certificate);
            Ok::<_, String>(())
        };
        if staged {
            let (mut cutter, mut assembler) = builder.into_stages();
            let (cuts, received) = sync_channel(0);
            thread::scope(|scope| {
                let cutting = scope.spawn(move || {
                    let mut rest = &facts[..];
                    while !rest.is_empty() {
                        let (cut, tail) = cutter.extend(rest).unwrap();
                        rest = tail;
                        if let Some(cut) = cut {
                            cuts.send(cut).unwrap();
                        }
                    }
                    cuts.send(cutter.finish(None).unwrap()).unwrap();
                });
                handoff::run(
                    move |publish| {
                        for cut in received {
                            publish(assembler.build(cut).map_err(|e| e.to_string())?)?;
                        }
                        Ok(())
                    },
                    seal,
                )
                .unwrap();
                cutting.join().unwrap();
            });
        } else {
            handoff::run(
                move |publish| {
                    for &fact in facts {
                        if let Some(chunk) = builder.push(fact).map_err(|e| e.to_string())? {
                            publish(chunk)?;
                        }
                    }
                    publish(builder.finish().map_err(|e| e.to_string())?)
                },
                seal,
            )
            .unwrap();
        }
        assert_frozen(&run.joined().emitted());
    }
}
