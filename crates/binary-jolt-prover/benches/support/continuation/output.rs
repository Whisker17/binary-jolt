//! Verification, publication and telemetry for completed chunks.

use super::{emit, hex, peak_rss, recursion, BenchResult, CountingAllocator, Output};
use crate::continuation_cpu::digest;
use binary_jolt_arith::{keccak::KeccakNative, FamilyKind};
use binary_jolt_prover::{
    continuation::{stream::CertificateWire, ProvenChunk},
    prover::ProverPreprocessing,
};
use binary_jolt_verifier::{
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    continuation::{Continuation, Role},
    join::{compose, ChunkProof, ExecutionStatement, FlatDecoded, NoObserver},
    key::FamilyEntry,
    proof::{inspect, Header},
    snapshot::{verify_certificate, SnapshotCertificate, SnapshotContext},
    statement::Statement,
    transcript::Identity,
    verifier::VerifiedChunk,
    whir::WhirBits,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path, time::Instant};

pub(super) struct ChunkDigest {
    index: usize,
    proof_bytes: usize,
    proof_sha256: String,
    certificate: Option<(usize, String)>,
}

pub(crate) struct PreparedMetrics {
    spans: BTreeMap<String, f64>,
    trace_s: f64,
    started_s: f64,
    device_times: Option<Value>,
}

impl Output<'_> {
    pub(crate) fn prepared_metrics(
        &self,
        spans: BTreeMap<String, f64>,
        trace_s: f64,
        started: Instant,
        device_times: Option<Value>,
    ) -> BenchResult<PreparedMetrics> {
        Ok(PreparedMetrics {
            spans,
            trace_s,
            started_s: started.duration_since(self.start).as_secs_f64(),
            device_times,
        })
    }

    pub(crate) fn record(
        &mut self,
        mut output: ProvenChunk,
        final_cycles: usize,
        prepared: PreparedMetrics,
        advice: Option<&CheckedAdvisedExecution>,
    ) -> BenchResult<()> {
        let index = output
            .chunk
            .statement
            .continuation
            .as_ref()
            .map_or(0, Continuation::index) as usize;
        let times = ChunkTimes::new(self.spans.take(Some(index)), prepared)?;
        if self.options.untrusted_advice && advice.is_none() {
            return Err("missing committed advice context".into());
        }
        let certificate = output.take_certificate_wire()?;
        let chunk = &output.chunk;
        let header = inspect(
            &chunk.proof,
            self.preprocessing.verifier(),
            &chunk.statement,
        )?;
        let cycles = chunk
            .statement
            .continuation
            .as_ref()
            .and_then(|c| c.t_c())
            .map_or(final_cycles, |c| c as usize);
        let verification = Instant::now();
        let receipt = output.verify_receipt(self.preprocessing.verifier(), advice)?;
        let link_verified = self.verify_seam(
            index,
            chunk,
            &receipt,
            certificate.as_ref().map(|wire| &wire.decoded),
            header.parameter_set(),
        )?;
        let decoded_verify_s = verification.elapsed().as_secs_f64();
        let bytes = self.persist(index, chunk, certificate)?;
        self.cycles += cycles;
        self.trace_s += times.trace_s;
        self.prove_s += times.prove_s;
        self.core_prove_s += times.core_prove_s;
        self.verify_s += times.verify_s + decoded_verify_s;
        self.glue_s += times.glue_s;
        self.bytes += bytes;
        let check = ChunkCheck {
            cycles,
            bytes,
            link_verified,
            decoded_verify_s,
        };
        emit(self.chunk_telemetry(index, chunk, &header, &times, check, advice)?)?;
        self.chunks.push(output.chunk);
        self.receipts.push(receipt);
        Ok(())
    }

    /// Checks the seam when the previous cut was also proved.
    fn verify_seam(
        &self,
        index: usize,
        chunk: &ChunkProof,
        receipt: &VerifiedChunk,
        certificate: Option<&SnapshotCertificate>,
        parameter_set: u8,
    ) -> BenchResult<bool> {
        let predecessor = self
            .chunks
            .last()
            .zip(self.receipts.last())
            .filter(|(left, _)| {
                left.statement
                    .continuation
                    .as_ref()
                    .is_some_and(|block| block.index() as usize + 1 == index)
            });
        let Some(certificate) = certificate else {
            return if predecessor.is_some() {
                Err("missing incoming certificate".into())
            } else {
                Ok(false)
            };
        };
        let (left, previous) = predecessor.ok_or("missing predecessor receipt")?;
        let before = left.statement.continuation.as_ref().ok_or("missing cut")?;
        let after = chunk
            .statement
            .continuation
            .as_ref()
            .ok_or("missing successor")?;
        if before.pc_out() != Some(after.pc_in())
            || before.r_out() != after.r_in()
            || before.snapshot_out() != after.snapshot_in()
        {
            return Err("prefix seam mismatch".into());
        }
        let program = self.preprocessing.verifier().program();
        let context = SnapshotContext {
            identity: Identity::new(self.options.configuration, program.mode(), parameter_set),
            key_digest: self.preprocessing.verifier().snapshot_key_digest(),
            cut: index as u32,
        };
        verify_certificate(
            &context,
            previous.request_out().ok_or("missing export")?,
            receipt.request_in().ok_or("missing import")?,
            &[
                previous.seal().ok_or("missing seal")?,
                receipt.seal().ok_or("missing seal")?,
            ],
            certificate,
        )?;
        Ok(true)
    }

    /// Chains, writes and retains the proof and its certificate; returns their byte count.
    fn persist(
        &mut self,
        index: usize,
        chunk: &ChunkProof,
        certificate: Option<CertificateWire>,
    ) -> BenchResult<usize> {
        let wire = &chunk.proof;
        self.chain.update((wire.len() as u64).to_le_bytes());
        self.chain.update(wire);
        let record_digests = self.options.proof_digests.is_some();
        let proof_sha256 = record_digests.then(|| hex(&Sha256::digest(wire)));
        if let Some(path) = &self.options.directory {
            fs::write(path.join(format!("chunk-{index}.bin")), wire)?;
            fs::write(
                path.join(format!("statement-{index}.txt")),
                format!("{:?}", chunk.statement),
            )?;
        }
        let mut bytes = wire.len();
        let mut cert_digest = None;
        if let Some(certificate) = certificate {
            self.chain
                .update((certificate.bytes.len() as u64).to_le_bytes());
            self.chain.update(&certificate.bytes);
            bytes += certificate.bytes.len();
            self.certificate_bytes += certificate.bytes.len();
            if record_digests {
                cert_digest = Some((
                    certificate.bytes.len(),
                    hex(&Sha256::digest(&certificate.bytes)),
                ));
            }
            if let Some(path) = &self.options.directory {
                fs::write(
                    path.join(format!("certificate-{index}.bin")),
                    certificate.bytes,
                )?;
            }
            self.certificates.push(certificate.decoded);
        }
        if let Some(proof_sha256) = proof_sha256 {
            self.digests.push(ChunkDigest {
                index,
                proof_bytes: wire.len(),
                proof_sha256,
                certificate: cert_digest,
            });
        }
        Ok(bytes)
    }

    fn chunk_telemetry(
        &self,
        index: usize,
        chunk: &ChunkProof,
        header: &Header<'_>,
        times: &ChunkTimes,
        check: ChunkCheck,
        advice: Option<&CheckedAdvisedExecution>,
    ) -> BenchResult<Value> {
        let ChunkTimes {
            spans,
            started_s,
            build_s,
            trace_s,
            prove_s,
            core_prove_s,
            verify_s,
            glue_s,
            device_times,
        } = times;
        let ChunkCheck {
            cycles,
            bytes,
            link_verified,
            decoded_verify_s,
        } = check;
        let mut receipt = json!({"host_build_s":build_s,"chunk_started_s":started_s,"chunk_finished_s":self.start.elapsed().as_secs_f64(),"device_times":device_times,"kind":"chunk","link_verified":link_verified,"decoded_verify_s":decoded_verify_s,"proof_sha3":digest(&chunk.proof),"live_requested_bytes":CountingAllocator::live_bytes(),"peak_requested_bytes":CountingAllocator::peak_bytes(),"certificate_bytes":self.certificate_bytes,"guest":self.options.guest,"configuration":self.options.configuration.to_string(),"log_T":self.options.log_T,"index":index,"cycles":cycles,"trace_s":trace_s,"prove_s":prove_s,"core_prove_s":core_prove_s,"spans":spans,"log_K_ram":header.log_K_ram(),"family_exponents":header.exponents(),"snapshot_out_n":chunk.statement.continuation.as_ref().and_then(|c| c.snapshot_out()).map(|s| s.n()),"verify_s":verify_s,"peak_rss_bytes":peak_rss()?,"proof_bytes":bytes,"glue_s":glue_s,"glue_share":glue_s/prove_s,"receipt_verified":true});
        if let Some(common) = advice {
            receipt["advice_root"] = json!(hex(&common.identity().commitment().root));
            receipt["advised_execution_digest"] = json!(hex(common.digest()));
            if self.options.directory.is_some() {
                receipt["m_records"] = json!(recursion::m_records(header));
            }
        }
        if self.options.scoped_row {
            receipt["proof_header"] = scoped_proof_header(chunk, header, self.preprocessing)?;
        }
        Ok(receipt)
    }

    /// Verifies the joined execution, then exports recursion requests from a verified advised run.
    /// Returns the join's seconds, which exclude the export.
    pub(super) fn finish_execution(
        &self,
        statement: Statement,
        chunk_cap: u32,
        policy: AdvicePolicy,
        advised_execution: Option<&CheckedAdvisedExecution>,
    ) -> BenchResult<f64> {
        let verify_start = Instant::now();
        let execution = ExecutionStatement {
            statement,
            n_max: chunk_cap,
        };
        compose(
            FlatDecoded {
                preprocessing: self.preprocessing.verifier(),
                execution: &execution,
                chunks: &self.chunks,
                certificates: &self.certificates,
                policy,
                expected_halt_pc: None,
            },
            NoObserver,
        )?;
        let join_s = verify_start.elapsed().as_secs_f64();
        if let (Some(path), Some(common)) = (self.options.directory.as_deref(), advised_execution) {
            recursion::export(path, self, &execution.statement, common)?;
        }
        Ok(join_s)
    }

    /// Writes per-chunk proof/certificate SHA-256 digests and the chained digest
    /// without device- or timing-specific fields, so CPU and CUDA outputs compare directly.
    pub(super) fn write_proof_digests(&self, path: &Path, chain_sha256: &str) -> BenchResult<()> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let mut text = String::new();
        for entry in &self.digests {
            write!(
                text,
                "chunk {} proof_bytes={} proof_sha256={}",
                entry.index, entry.proof_bytes, entry.proof_sha256
            )?;
            if let Some((cert_bytes, cert_sha256)) = &entry.certificate {
                write!(text, " cert_bytes={cert_bytes} cert_sha256={cert_sha256}")?;
            }
            text.push('\n');
        }
        writeln!(
            text,
            "total chunks={} proof_bytes={} certificate_bytes={} chain_sha256={chain_sha256}",
            self.chunks.len(),
            self.bytes,
            self.certificate_bytes,
        )?;
        fs::write(path, text)?;
        Ok(())
    }
}

fn scoped_proof_header(
    chunk: &ChunkProof,
    proof: &Header<'_>,
    preprocessing: &ProverPreprocessing<WhirBits>,
) -> BenchResult<Value> {
    let configuration = preprocessing.bytecode().configuration();
    let wire = &chunk.proof;
    let header = proof.counts().ok_or("missing Xbigint header")?;
    let families = BTreeMap::from([
        (1, "Xgf128"),
        (2, "Xkeccak"),
        (3, "M-direct"),
        (4, "Zbc"),
        (5, "M-general"),
        (6, "Xbigint"),
        (9, "StraddleLoad"),
        (10, "StraddleStore"),
    ]);
    let entries = FamilyEntry::of(configuration);
    let wire_exponents = FamilyEntry::exponent_slots(&entries)
        .zip(proof.exponents().iter().copied())
        .map(|((entry, slot), exponent)| {
            let name = if entry.kind == FamilyKind::Keccak.code() {
                ["XkeccakShort", "XkeccakSponge"].get(slot).copied()
            } else {
                families.get(&entry.kind).copied()
            };
            Ok((name.ok_or("unexpected proof family slot")?, exponent))
        })
        .collect::<BenchResult<BTreeMap<_, _>>>()?;
    let exponent = |key| {
        wire_exponents
            .get(key)
            .copied()
            .ok_or("missing family exponent")
    };
    let exponents = json!({
        "Zicclsm": exponent("StraddleLoad")?.max(exponent("StraddleStore")?),
        "Xkeccak": KeccakNative::from_entries(proof.records()).map_or(0, |batch| batch.n() + 1),
        "Xgf128": exponent("Xgf128")?,
        "Zbc": exponent("Zbc")?,
    });
    let classes: BTreeMap<_, _> = (13..).zip(header.counts).collect();
    Ok(json!({
        "exact": {"M": header.integer_counts.iter().sum::<u64>(), "Xbigint": header.counts.iter().sum::<u64>()},
        "bigint_classes": classes,
        "integer_classes": header.integer_counts,
        "exponents": exponents,
        "wire_exponents": wire_exponents,
        "proof_sha256": hex(&Sha256::digest(wire)),
        "wire_prefix_hex": hex(wire.get(..wire.len().min(1024)).ok_or("missing proof prefix")?),
        "ram_exponent": proof.log_K_ram(),
        "entry_pc": chunk.statement.continuation.as_ref().map_or(preprocessing.program().metadata().entry_pc, Continuation::pc_in),
        "final_pc": proof.final_pc(),
        "continuation_pc_out": chunk.statement.continuation.as_ref().and_then(Continuation::pc_out),
        "log_t": proof.log_T().get(),
        "role": format!("{:?}", chunk.statement.continuation.as_ref().map_or(Role::Single, Continuation::role)),
    }))
}

/// Phase times of one chunk, from its spans and its producer's metrics.
struct ChunkTimes {
    spans: BTreeMap<String, f64>,
    started_s: f64,
    build_s: f64,
    trace_s: f64,
    prove_s: f64,
    core_prove_s: f64,
    verify_s: f64,
    glue_s: f64,
    device_times: Option<Value>,
}

impl ChunkTimes {
    fn new(mut spans: BTreeMap<String, f64>, prepared: PreparedMetrics) -> BenchResult<Self> {
        spans.extend(prepared.spans);
        let phase = |name: &str| {
            spans
                .iter()
                .filter(|(k, _)| k.ends_with(name))
                .map(|(_, v)| v)
                .sum::<f64>()
        };
        let build_s = phase(":continuation.chunk");
        let proof_s = phase(":continuation.prove.total");
        let core_prove_s = phase(":core_prove");
        let verify_s = phase(":continuation.verify");
        let glue_s =
            phase(":continuation.snapshot.total") + phase(":continuation.certificate.open");
        let prove_s = build_s + proof_s - verify_s - phase(":continuation.certificate.submit")
            + phase(":continuation.certificate.worker");
        if core_prove_s <= 0.0 || core_prove_s > prove_s {
            return Err("invalid core interval".into());
        }
        Ok(Self {
            spans,
            started_s: prepared.started_s,
            build_s,
            trace_s: prepared.trace_s,
            prove_s,
            core_prove_s,
            verify_s,
            glue_s,
            device_times: prepared.device_times,
        })
    }
}

/// Verification and size results of one recorded chunk.
struct ChunkCheck {
    cycles: usize,
    bytes: usize,
    link_verified: bool,
    decoded_verify_s: f64,
}
