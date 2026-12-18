#![expect(
    clippy::unwrap_used,
    reason = "the synthetic block and its mutations are test inputs"
)]

use std::{
    fmt::Write,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

use binary_jolt_recursion::{
    scoped_eth::{block, sha256, PinError},
    PipelineResult,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP, AdmissionError, DescriptorPolicy,
    },
    format::FORMAT_EPOCH,
    hash_suite::HashSuite,
    proof::header_probe,
};
use common::constants::RAM_START_ADDRESS;
use serde_json::{json, Value};
use tempfile::TempDir;

#[path = "../src/scoped_eth/block/experimental/eth_block.rs"]
mod eth_block;

const OUTPUT: [u8; 8] = 14_u64.to_le_bytes();
const BLOCK_NUMBER: u64 = 26_437_503;
const HEAD: &str = "0123456789abcdef0123456789abcdef01234567";

type EditBytes = fn(&mut Vec<u8>);

fn campaign() -> Value {
    let role = serde_json::json!({"mask": 63, "profile_word": 64});
    serde_json::json!({
        "campaign_epoch": 3,
        "format_epoch": FORMAT_EPOCH,
        "namespace": "Production",
        "roles": {"base": role, "node": role},
        "gf": "pair",
        "bigint_flavours": 10,
        "miller_rabin_bases": 70,
    })
}

struct Block {
    directory: TempDir,
    approved: PathBuf,
    pins: PathBuf,
    bundle: PathBuf,
    prove_receipt: Value,
}

impl Block {
    fn prove() -> Self {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        let write = |path, bytes: &[u8]| {
            fs::write(root.join(path), bytes).unwrap();
            sha256(bytes)
        };
        let approved = root.join("approved.json");
        let policy = campaign();
        let inputs = json!({
            "approved_sha256": write("approved.json", &serde_json::to_vec(&policy).unwrap()),
            "plan": {
                "parent": "", "candidate": "", "commit": "", "tree": "", "rustc": "",
                "features": [],
                "memory": [0, 8, 0, 8, 256, 16384],
                "trace_exponent": 6, "trace_limit": 256, "ram_exponent": null,
                "chunk_count": 3,
                "expected_output": OUTPUT, "halt_pc": RAM_START_ADDRESS + 0x210,
            },
            "elf": "fixture.elf",
            "elf_sha256": write("fixture.elf", &eth_block::partition_elf(false)),
            "advice": "advice.bin",
            "advice_sha256": write("advice.bin", &1_u64.to_le_bytes()),
        });
        let _ = write("inputs.json", &serde_json::to_vec(&inputs).unwrap());
        let output = root.join("output");
        fs::create_dir(&output).unwrap();
        fs::write(output.join("run.log"), b"keep this log").unwrap();
        let proved = cli()
            .arg("prove-block")
            .arg(&approved)
            .arg(root.join("inputs.json"))
            .arg(&output)
            .args(["--head", HEAD, "--block", &BLOCK_NUMBER.to_string()])
            .output()
            .unwrap();
        Self {
            approved,
            pins: output.join("pins.json"),
            bundle: output.join("bundle"),
            prove_receipt: receipt(&proved),
            directory,
        }
    }

    fn verify_pinned(&self) -> PipelineResult<Value> {
        block::verify_flat_with_policy(
            HashSuite::Sha3_256,
            &self.pins,
            &self.bundle,
            DescriptorPolicy::with_continuations(256),
            |_| {},
        )
    }

    fn verifier(&self) -> Command {
        let mut command = cli();
        let _ = command
            .arg("verify-flat")
            .arg(&self.approved)
            .arg(&self.pins)
            .arg(&self.bundle);
        command
    }

    fn verify(&self) -> Output {
        self.verifier()
            .args(["--head", HEAD, "--block", &BLOCK_NUMBER.to_string()])
            .arg("--events")
            .arg(self.directory.path().join("events.jsonl"))
            .output()
            .unwrap()
    }

    fn read(&self, path: &str) -> Vec<u8> {
        fs::read(self.bundle.join(path)).unwrap()
    }

    fn repin(&self, update: impl FnOnce(&mut Value)) {
        let inventory = String::from_utf8(self.read("SHA256SUMS")).unwrap();
        let mut replacement = String::new();
        for line in inventory.lines() {
            let (_, path) = line.split_once("  ").unwrap();
            writeln!(replacement, "{}  {path}", sha256(&self.read(path))).unwrap();
        }
        fs::write(self.bundle.join("SHA256SUMS"), &replacement).unwrap();
        let mut pins: Value = serde_json::from_slice(&fs::read(&self.pins).unwrap()).unwrap();
        pins["inventory_sha256"] = json!(sha256(replacement.as_bytes()));
        update(&mut pins);
        fs::write(&self.pins, serde_json::to_vec(&pins).unwrap()).unwrap();
    }

    /// Changes one bundle member without updating the inventory.
    fn edit(&self, path: &str, change: impl FnOnce(&mut Vec<u8>)) {
        let mut bytes = self.read(path);
        change(&mut bytes);
        fs::write(self.bundle.join(path), bytes).unwrap();
    }

    /// Changes one plan field in the index and the pins, and rehashes the bundle.
    fn repin_plan(&self, field: &str, value: Value) {
        self.edit("index.json", |bytes| {
            let mut index: Value = serde_json::from_slice(bytes).unwrap();
            index["plan"][field] = value.clone();
            *bytes = serde_json::to_vec(&index).unwrap();
        });
        self.repin(|pins| pins[field] = value);
    }

    fn assert_rejected(&self, case: &str, reason: &str) {
        let result = self.verify();
        assert!(!result.status.success(), "{case}");
        assert_eq!(result.stdout, b"", "{case}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(reason), "{case}: {stderr}");
        let path = self.directory.path().join("events.jsonl");
        let events = fs::read_to_string(&path).unwrap();
        assert!(
            events
                .lines()
                .all(|line| serde_json::from_str::<Value>(line).unwrap()["kind"] != "total"),
            "{case}"
        );
        fs::remove_file(path).unwrap();
    }
}

/// The receipt a successful CLI run prints.
fn receipt(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli() -> Command {
    Command::new(
        std::env::var_os("BINARY_JOLT_ETH_BIN")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_binary-jolt-eth").into()),
    )
}

// keep: (d) writes the serialized policy that the production CLI consumes.
#[test]
#[ignore = "set BINARY_JOLT_APPROVED_OUT and run cargo nextest run --locked -p binary-jolt-recursion --test eth_flat --run-ignored only -E 'test(=write_production_approved_policy)'"]
fn write_production_approved_policy() {
    let path = std::env::var_os("BINARY_JOLT_APPROVED_OUT").unwrap();
    let policy = campaign();
    let bytes = serde_json::to_vec(&policy).unwrap();
    fs::write(path, bytes).unwrap();
}

// keep: (a) release admission verifies all chunks and seams of a production block
#[test]
#[ignore = "requires BINARY_JOLT_BLOCK_INPUTS with the archived plan, ELF and advice"]
fn flat_release_verifies_production_block() -> PipelineResult<()> {
    let inputs = PathBuf::from(std::env::var("BINARY_JOLT_BLOCK_INPUTS")?);
    let output = TempDir::new()?;
    let root = output.path();
    let suite = HashSuite::Sha3_256;
    let block = block::prove_base(suite, &inputs, root)?;
    let receipt = block::verify_flat(suite, &root.join("pins.json"), &root.join("bundle"), |_| {})?;
    assert!(receipt["chunks"].as_u64().is_some_and(|n| n > 1));
    assert_eq!(receipt["chunks"], block.receipt()["chunks"]);
    assert_eq!(receipt["verified"], true);
    assert_eq!(receipt["output_checked"], true);
    Ok(())
}

// keep: (b) the directory census, byte-bound check and proof verification each read every header once.
#[test]
fn flat_production_projects_classes_once_per_header_read() {
    let block = Block::prove();
    let (verified, projections) = header_probe::observe_class_projections(|| block.verify_pinned());
    let receipt = verified.unwrap();
    let chunks = receipt["chunks"].as_u64().unwrap();
    assert_eq!(block.prove_receipt["chunks"], chunks);
    assert_eq!(projections as u64, 3 * chunks);
}

// keep: (a) the default CLI admits certified blocks and enforces explicit cap overrides
#[test]
fn flat_cli_round_trip() {
    let block = Block::prove();
    assert!(!block.bundle.join("node").exists());
    assert!(!block.bundle.join("nodes").exists());
    let files = fs::read_to_string(block.bundle.join("SHA256SUMS")).unwrap();
    assert!(files.contains("chunks/0/statement.bin"));
    assert!(!files.contains("request.bin"));
    assert!(!files.contains("context.bin"));
    assert_eq!(
        fs::read(block.directory.path().join("output/run.log")).unwrap(),
        b"keep this log"
    );
    let limit = CONTINUATION_ADVICE_CHUNK_CAP;
    let cap = limit + 1;
    let refusal = block::verify_flat_with_policy(
        HashSuite::Sha3_256,
        &block.pins,
        &block.bundle,
        DescriptorPolicy::with_continuations(cap),
        |_| {},
    )
    .unwrap_err();
    assert_eq!(
        refusal.downcast_ref(),
        Some(&AdmissionError::ChunkCapExceeded { cap, limit })
    );
    let root = block.directory.path();
    let args = ["--experimental-chunk-cap", &cap.to_string()];
    for refused in [
        cli()
            .arg("prove-block")
            .args(args)
            .arg(&block.approved)
            .arg(root.join("inputs.json"))
            .arg(root.join("excessive"))
            .output()
            .unwrap(),
        block.verifier().args(args).output().unwrap(),
    ] {
        assert!(!refused.status.success());
        assert!(String::from_utf8_lossy(&refused.stderr).contains("ChunkCapExceeded"));
    }
    let opt_in = block
        .verifier()
        .args(["--experimental-chunk-cap", "256"])
        .output()
        .unwrap();
    let opt_in = receipt(&opt_in);
    let receipt = receipt(&block.verify());
    let proofs: Vec<_> = (0..3)
        .flat_map(|index| block.read(&format!("chunks/{index}/proof.bin")))
        .collect();
    let digest = sha256(&proofs);
    assert_eq!(receipt["aggregate_sha256"], digest);
    assert_eq!(opt_in["aggregate_sha256"], digest);
    assert_eq!(receipt["proof_bytes"], proofs.len());
    assert_eq!(receipt["chunks"], 3);
    assert_eq!(receipt["output_hex"], hex::encode(OUTPUT));
    let events = fs::read_to_string(block.directory.path().join("events.jsonl")).unwrap();
    let rows: Vec<Value> = events
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let kinds: Vec<_> = rows
        .iter()
        .map(|row| row["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["chunk", "chunk", "seam", "chunk", "seam", "total"]);
    assert_eq!(
        rows.last().unwrap(),
        &json!({
            "kind": "total", "verified": true, "complete": true, "output_checked": true,
            "sha256": digest, "chunks": 3,
        })
    );
}

// keep: (d) both CLI receipts supply the keys and authenticated digests used by the freeze builder.
#[test]
fn flat_cli_receipt_keys() {
    let block = Block::prove();
    let verify_receipt = receipt(&block.verify());
    let keys = |receipt: &Value| {
        let mut keys: Vec<_> = receipt.as_object().unwrap().keys().cloned().collect();
        keys.sort_unstable();
        keys
    };
    assert_eq!(
        keys(&block.prove_receipt),
        [
            "base_chunk_prove_seconds",
            "block",
            "chunks",
            "elf_sha256",
            "head",
            "inventory_sha256",
            "prove_peak_rss_gib",
            "prove_wall_s",
        ]
    );
    assert_eq!(
        keys(&verify_receipt),
        [
            "aggregate_sha256",
            "approved_sha256",
            "block",
            "chunk_s",
            "chunks",
            "elf_sha256",
            "head",
            "inventory_sha256",
            "join_s",
            "output_checked",
            "output_hex",
            "peak_rss_gib",
            "proof_bytes",
            "status",
            "verified",
            "wall_s",
        ]
    );
    for receipt in [&block.prove_receipt, &verify_receipt] {
        assert_eq!(receipt["head"], HEAD);
        assert_eq!(receipt["block"], BLOCK_NUMBER);
        assert_eq!(
            receipt["inventory_sha256"],
            sha256(&block.read("SHA256SUMS"))
        );
    }
    assert_eq!(
        verify_receipt["approved_sha256"],
        sha256(&fs::read(&block.approved).unwrap())
    );
}

enum Refusal {
    /// The CLI fails with this text and reports no total event.
    Cli(&'static str),
    Pin(PinError),
}

// keep: (e) a tampered bundle is refused even when its inventory and pins are rehashed.
#[test]
fn flat_verifier_rejects_tampered_bundles() {
    const STATEMENT: &str = "chunks/0/statement.bin";
    let block = Block::prove();
    let inventory = String::from_utf8(block.read("SHA256SUMS")).unwrap();
    let mut originals: Vec<_> = inventory
        .lines()
        .map(|line| line.split_once("  ").unwrap().1)
        .chain(["SHA256SUMS"])
        .map(|path| (block.bundle.join(path), block.read(path)))
        .collect();
    originals.push((block.pins.clone(), fs::read(&block.pins).unwrap()));
    let check = |case: &str, refusal: Refusal, tamper: &dyn Fn()| {
        tamper();
        match refusal {
            Refusal::Cli(reason) => block.assert_rejected(case, reason),
            Refusal::Pin(expected) => {
                let error = block.verify_pinned().unwrap_err();
                assert_eq!(error.downcast_ref(), Some(&expected), "{case}");
            }
        }
        for (path, bytes) in &originals {
            fs::write(path, bytes).unwrap();
        }
    };

    check("swapped proof", Refusal::Cli("Chunk"), &|| {
        let other = block.read("chunks/1/proof.bin");
        block.edit("chunks/0/proof.bin", |proof| *proof = other);
        block.repin(|_| {});
    });
    check("modified seam", Refusal::Cli("Certificate"), &|| {
        block.edit("chunks/1/predecessor.bin", |certificate| {
            *certificate.last_mut().unwrap() ^= 1;
        });
        block.repin(|_| {});
    });
    check("reordered chunks", Refusal::Cli("Partition"), &|| {
        let chunks = block.bundle.join("chunks");
        for (from, to) in [("1", "swap"), ("2", "1"), ("swap", "2")] {
            fs::rename(chunks.join(from), chunks.join(to)).unwrap();
        }
        block.repin(|_| {});
    });
    check("wrong output", Refusal::Cli("Chunk"), &|| {
        block.repin_plan("expected_output", json!(15_u64.to_le_bytes()));
    });
    check("wrong halt PC", Refusal::Cli("HaltPc"), &|| {
        block.repin_plan("halt_pc", json!(RAM_START_ADDRESS + 0x214));
    });
    check("unhashed statement", Refusal::Cli("Inventory"), &|| {
        block.edit(STATEMENT, |statement| statement[0] ^= 1);
    });

    // A compact statement encodes the exact admitted endpoints with no trailing bytes.
    let statements: [(&str, EditBytes); 3] = [
        ("wrong entry", |bytes| bytes[0] ^= 4),
        ("wrong cycles", |bytes| {
            bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        }),
        ("trailing byte", |bytes| bytes.push(0)),
    ];
    for (case, change) in statements {
        check(case, Refusal::Pin(PinError::Partition), &|| {
            block.edit(STATEMENT, change);
            block.repin(|_| {});
        });
    }

    // Last, because the restore does not delete the added file.
    check("extra member", Refusal::Pin(PinError::Inventory), &|| {
        fs::write(block.bundle.join("extra"), b"extra member").unwrap();
        block.edit("SHA256SUMS", |inventory| {
            inventory.extend(format!("{}  extra\n", sha256(b"extra member")).into_bytes());
        });
        block.repin(|_| {});
    });
}

// keep: (a) caller-controlled block counts and output capacities fail with typed errors.
#[test]
fn flat_production_rejects_out_of_range_geometry() {
    let fixture = Block::prove();
    let input_path = fixture.directory.path().join("inputs.json");
    let mut inputs: Value = serde_json::from_slice(&fs::read(&input_path).unwrap()).unwrap();
    let mut index: Value = serde_json::from_slice(&fixture.read("index.json")).unwrap();
    inputs["frame_jef"] = json!(true);
    index["frame_jef"] = json!(true);
    let bundle_index = fixture.bundle.join("index.json");
    let destination = fixture.directory.path().join("invalid");
    let mut check = |field: &str, value: Value, expected: PinError| {
        let original = std::mem::replace(&mut inputs["plan"][field], value.clone());
        index["plan"][field] = value;
        fs::write(&input_path, serde_json::to_vec(&inputs).unwrap()).unwrap();
        fs::write(&bundle_index, serde_json::to_vec(&index).unwrap()).unwrap();
        fixture.repin(|_| {});
        let prove = block::prove_base(HashSuite::Sha3_256, &input_path, &destination)
            .err()
            .unwrap();
        let verify =
            block::verify_flat(HashSuite::Sha3_256, &fixture.pins, &fixture.bundle, |_| {})
                .unwrap_err();
        assert_eq!(prove.downcast_ref(), Some(&expected));
        assert_eq!(verify.downcast_ref(), Some(&expected));
        assert!(!destination.exists());
        inputs["plan"][field] = original.clone();
        index["plan"][field] = original;
    };
    for count in [0, 1, (1_u32 << 20) + 1, 1 << 31, u32::MAX] {
        check("chunk_count", json!(count), PinError::Partition);
    }
    for size in [0, 1 << 30, 1 << 63, u64::MAX] {
        // Force frame sizing to account for the caller's complete output capacity.
        check(
            "memory",
            json!([0, size, 0, 8, 256, 16384]),
            PinError::Results,
        );
    }
}
