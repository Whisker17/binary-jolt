#[test]
#[expect(
    clippy::unwrap_used,
    reason = "a refused mixed proof fails the smoke test"
)]
fn real_program_keccak_mix() {
    use super::{Options, WhirBits};
    for (cell, count, bitz) in [
        ("real_programs/m-keccak-mix@rv64im_xkeccak", "1024", true),
        ("real_programs/aligned-loop@rv64i_xkeccak", "1", false),
        ("real_programs/aligned-loop@rv64i_zbc_xkeccak", "1", false),
    ] {
        let options = Options::parse_args(
            [
                cell,
                "--threads",
                "4",
                "--iterations",
                count,
                "--samples",
                "1",
            ]
            .into_iter()
            .chain(bitz.then_some("--bitz"))
            .chain(bitz.then_some("--details"))
            .map(str::to_owned),
        )
        .unwrap();
        options.run::<WhirBits>(|| ((), ())).unwrap();
    }
}

// keep: (b) every M-free runner cell, Keccak included, selects a committed benchmark row
#[test]
#[expect(clippy::unwrap_used, reason = "a refused runner cell fails the test")]
fn real_program_m_free_cells_select_committed_rows() {
    use super::{Configuration, Options};
    for configuration in Configuration::ALL.into_iter().filter(|c| !c.m()) {
        let cell = format!("real_programs/aligned-loop@{configuration}");
        let options = Options::parse_args([cell].into_iter()).unwrap();
        let row = options.benchmark_row(&options.cells[0]).unwrap();
        assert_eq!(row.fields().configuration, configuration);
        assert_eq!(row.fields().program_modes, 2);
        assert_eq!(row.fields().commitment_backend, 1);
    }
}

#[test]
#[expect(clippy::unwrap_used, reason = "benchmark failures fail the smoke test")]
fn real_program_cli_arms() {
    use super::{BenchmarkOpening, Options, WhirBits};
    use binary_jolt_prover::key::ProgramKeyError;
    use binary_jolt_verifier::{
        admission::descriptor::DomainError, error::KeyError, whir::error::WhirError,
    };

    let elf = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/guests/mext/modmul256/guest-m.elf"
    );
    for (opening, flag) in [
        (BenchmarkOpening::Default, None),
        (BenchmarkOpening::BitZ, Some("--bitz")),
    ] {
        let args = [
            "real_programs/m-modmul256@rv64im",
            "--elf",
            elf,
            "--threads",
            "4",
            "--iterations",
            "1",
            "--samples",
            "1",
        ];
        let options = Options::parse_args(
            args.into_iter()
                .chain(flag)
                .chain((opening == BenchmarkOpening::BitZ).then_some("--details"))
                .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(options.opening, opening);
        let result = options.run::<WhirBits>(|| ((), ()));
        if opening == BenchmarkOpening::Default {
            let error = result.unwrap_err();
            assert!(matches!(
                error.downcast_ref::<ProgramKeyError<WhirError>>(),
                Some(ProgramKeyError::Key(KeyError::Descriptor(
                    DomainError::NotAdmitted
                )))
            ));
            continue;
        }
        result.unwrap();
    }
}
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "digest command must produce every fixture configuration"
)]
fn binary_digest_command_uses_the_preparation_fixture_rows() {
    super::binary_digests().unwrap();
}
