#![expect(clippy::unwrap_used, reason = "tests")]

use super::Census;
use crate::{Error, Event};
use sha2::{Digest, Sha256};
use std::fmt::Write;

#[test]
fn profiling_contract_has_native_shards_and_source_memory_not_vm_memory() {
    for (k, warm_products) in [(9, 11_721), (14, 11_961), (18, 12_153)] {
        let c = Census::family(k).unwrap();
        assert_eq!(c.shards, 1);
        assert_eq!(c.arithmetic.native_warm_multiplications, warm_products);
        assert_eq!(c.arithmetic.wrapper_first_scalar_multiplications, 0);
        assert_eq!(c.arithmetic.external_boundary_split_multiplications, 4);
        assert_eq!(c.arithmetic.cold_word_tail_inversions, 7);
        assert_eq!(c.arithmetic.cold_word_tail_multiplications, 12);
        assert_eq!(c.arithmetic.subfield_test_squares_per_layer, 64);
        assert_eq!(c.native_returned_openings_per_shard, 3);
        assert_eq!(c.routed_targets_per_shard, 5);
        assert_eq!(c.direct_targets_per_family, 1);
        assert!(
            c.verifier_buffers.wrapper_schedule_capacity_bytes
                >= c.verifier_buffers.wrapper_schedule_len * std::mem::size_of::<Event>()
        );
    }
    let c = Census::family(9).unwrap();
    assert_eq!(c.arithmetic.initial, 73);
    assert_eq!(c.arithmetic.per_layer, 694);
    assert_eq!(c.arithmetic.middle_opening, 80);
    assert_eq!(c.arithmetic.input_and_output_openings, 3620);
    assert_eq!(c.verifier_buffers.first_claim_fields, 47);
    assert_eq!(c.verifier_buffers.preceding_layer_claim_fields, 53);
    assert_eq!(c.verifier_buffers.product_fields, 0);
    assert_eq!(c.verifier_buffers.local_equality_fields, 96);
    assert_eq!(c.verifier_buffers.chi_weights_fields, 25);
    assert_eq!(c.verifier_buffers.transpose_weights_fields, 31);
    assert_eq!(c.verifier_buffers.transpose_columns_fields, 5);
    assert_eq!(c.verifier_buffers.slot_rows_fields, 0);
    assert_eq!(c.verifier_buffers.slot_first_fold_fields, 0);
    assert_eq!(c.verifier_buffers.layer_live_fields, 219);
    assert_eq!(c.verifier_buffers.opening_live_fields, 239);
    assert_eq!(c.verifier_buffers.peak_logical_fields, 239);
    assert_eq!(c.traffic.slot_opening_reads, 6839);
    assert_eq!(c.traffic.slot_opening_writes, 406);

    let c = Census::family(24).unwrap();
    assert_eq!(c.native_log_instances, 24);
    assert_eq!(c.shards, 1);
    assert_eq!(
        c.routed_targets_per_shard * c.shards + c.direct_targets_per_family,
        6
    );
    assert_eq!(c.prover_memory.input_bytes, 3_355_443_200);
    assert_eq!(c.prover_memory.extent_bytes, 6_710_886_400);
    assert_eq!(c.prover_memory.committed_boundary_bytes, 8_589_934_592);
    assert_eq!(c.prover_memory.main_scratch_bytes, 4_194_304_000);
    assert_eq!(c.prover_memory.caller_group_equality_bytes, 268_435_456);
    assert_eq!(
        c.prover_memory.retained_and_main_scratch_bytes,
        23_119_003_648
    );
    for n in [0, 8, 33, usize::MAX] {
        assert_eq!(Census::family(n), Err(Error::Shape));
    }
}

#[test]
fn transpose_traffic_counts_only_lane_and_word_point_copies() {
    let c = Census::family(9).unwrap();
    assert_eq!(c.traffic.transpose_reads, 372);
    assert_eq!(c.traffic.transpose_writes, 372);
    assert_eq!(c.traffic.transpose_xors, 0);
}

// keep: (b) the census used to count F128 copies as field conversions
#[test]
fn field_conversions_are_zero() {
    let c = Census::family(9).unwrap();
    assert_eq!(c.wrapper_field_to_jolt_conversions_per_shard, 0);
    assert_eq!(c.wrapper_jolt_to_field_conversions_per_shard, 0);
    assert_eq!(c.routing.shard_jolt_to_field_conversions, 0);
    assert_eq!(c.routing.returned_field_to_jolt_conversions, 0);
    assert!(c.native_observe_calls_per_shard > 0);
    assert!(c.native_sample_calls_per_shard > 0);
    assert!(c.routing.split_transcript_fields > 0);
    assert!(c.routing.retained_tensor_endpoints > 0);
}

// keep: (a) the profiler reports the source-level cost of one F128 inversion
#[test]
fn inversion_cost_matches_f128() {
    use jolt_field::{CanonicalEncoding, F128};
    use std::{path::Path, process::Command, str};

    fn body<'a>(source: &'a str, signature: &str, closing_brace: &str) -> &'a str {
        let (_, rest) = source.split_once(signature).unwrap();
        rest.split_once(closing_brace).unwrap().0.trim()
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let resolved = Command::new("python3")
        .args(["-B", "scripts/locked_jolt.py"])
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        resolved.status.success(),
        "{}",
        str::from_utf8(&resolved.stderr).unwrap()
    );
    let binary = Path::new(str::from_utf8(&resolved.stdout).unwrap().trim_end())
        .join("crates/jolt-algebra/src/binary");
    let f128 = std::fs::read_to_string(binary.join("f128.rs")).unwrap();
    let binary = std::fs::read_to_string(binary.join("mod.rs")).unwrap();
    assert_eq!(
        body(&f128, "fn inverse(&self) -> Option<Self> {", "\n    }"),
        "inverse(*self)"
    );
    let loop_body = body(
        &binary,
        "fn inverse<F: Field + CanonicalEncoding>(value: F) -> Option<F> {",
        "\n}",
    );
    assert_sha256(
        loop_body.as_bytes(),
        "4e328b9d6609d88897e5053ed1fc483833b0275c618eac7ba7f81f7165161448",
    );
    let model = Census::family(9).unwrap().arithmetic;
    let iterations = F128::MODULUS_BITS as usize - 3;
    assert_eq!(model.multiplications_per_inversion, iterations);
    assert_eq!(model.squares_per_inversion, iterations + 1);
}

#[test]
fn source_model_is_pinned_to_the_verifier_it_counts() {
    // Changes to these sources require re-establishing the external profiling
    // contract, including the operator counts and logical buffer lifetimes.
    for (bytes, digest) in [
        (
            include_bytes!("../../../binary-jolt-keccak-gkr/src/verify.rs").as_slice(),
            "bbf133ce3a089e4eb24460ae0300cfe30c770a1515e1c4004efb8cdc67c9c07e",
        ),
        (
            include_bytes!("../../../binary-jolt-keccak-gkr/src/verify/weights.rs").as_slice(),
            "f1f9303b046a5001d703521a76933752207553e6ccbe05d646914044ea7cd8ae",
        ),
        (
            include_bytes!("../../../binary-jolt-keccak-gkr/src/claims.rs").as_slice(),
            "cc5faa27c9d4fe962648944e465acda0d2e777b66e026a7e709615a9256936ae",
        ),
        (
            include_bytes!("../../../binary-jolt-keccak-gkr/src/primitives/multilinear.rs")
                .as_slice(),
            "7dd21f56229152838c84f7aa964cebac1121efd5beac39630a8fb7c2c6398a71",
        ),
        (
            include_bytes!("../../../binary-jolt-keccak-gkr/src/keccak.rs").as_slice(),
            "130f1d9f6f7b3af3dbed9b2fc3075a61a14ebfb935a449d4cca031b07d2bc77e",
        ),
        (
            include_bytes!("../../../binary-jolt-keccak-gkr/src/transcript.rs").as_slice(),
            "10dd1bc086287f86812e2e550ab83016592ef97a54d5b6f1d23c04b4c271f6cc",
        ),
    ] {
        assert_sha256(bytes, digest);
    }
}

#[track_caller]
fn assert_sha256(bytes: &[u8], digest: &str) {
    let mut actual = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(actual, "{byte:02x}").unwrap();
    }
    assert_eq!(actual, digest);
}

#[cfg(feature = "prover")]
#[test]
fn verified_nonce_inventory_accounts_for_every_actual_wire_byte() {
    use crate::{prove, verify, OutputClaim, PermutationStatement, Shape, Witness};
    use binary_jolt_transcript::LaneKeccak;
    use jolt_field::{Zero, F128};
    use jolt_transcript::prover_transcript;
    let shape = Shape::new(9, 12).unwrap();
    let inputs = vec![[0; 25]; shape.n()];
    let witness = Witness::generate(shape, &inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, &inputs, vec![F128::zero(); 9]).unwrap();
    let statement = PermutationStatement::new(shape, output).unwrap();
    let mut prover = prover_transcript::<LaneKeccak>(&[0x71; 32], &[9u64, 1]);
    let mut verifier = prover_transcript::<LaneKeccak>(&[0x71; 32], &[9u64, 1]);
    let (proof, claims) = prove(&mut prover, &statement, &witness).unwrap();
    assert_eq!(verify(&mut verifier, &statement, &proof).unwrap(), claims);
    let c = Census::family(9).unwrap();
    let sites = c.verified_nonces(&proof).unwrap();
    assert_eq!(sites.len(), 246);
    assert_eq!(
        sites.iter().map(|site| site.encoded_bytes).sum::<usize>(),
        proof.nonces.len()
    );
    let mut histogram = [0; 7];
    for site in sites {
        histogram[site.difficulty as usize] += 1;
    }
    assert_eq!(histogram, c.difficulty_histogram_per_shard);
}
