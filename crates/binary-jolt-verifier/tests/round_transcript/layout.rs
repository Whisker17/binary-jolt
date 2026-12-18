#![expect(
    clippy::unwrap_used,
    reason = "literal aggregate nonce schedules must be valid"
)]

// keep: (d) aggregate nonce order with and without a memory image
#[test]
fn round_nonces_keep_aggregate_envelope_order() {
    use binary_jolt_verifier::grinding::{FrontEndSite, PhaseSite, PhaseTable, RoundBatch};
    for (image, expected) in [
        (
            None,
            vec![
                FrontEndSite::Phase(PhaseSite::F2),
                FrontEndSite::Round {
                    batch: RoundBatch::Outer,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Slots,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Cycles,
                    index: 0,
                },
                FrontEndSite::Phase(PhaseSite::Output),
                FrontEndSite::Round {
                    batch: RoundBatch::Read,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Value,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Bytecode,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Reduction,
                    index: 0,
                },
            ],
        ),
        (
            Some(2),
            vec![
                FrontEndSite::Phase(PhaseSite::F2),
                FrontEndSite::Round {
                    batch: RoundBatch::Outer,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Slots,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Cycles,
                    index: 0,
                },
                FrontEndSite::Phase(PhaseSite::Output),
                FrontEndSite::Round {
                    batch: RoundBatch::Read,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Image,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Value,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Bytecode,
                    index: 0,
                },
                FrontEndSite::Round {
                    batch: RoundBatch::Reduction,
                    index: 0,
                },
            ],
        ),
    ] {
        let plan = PhaseTable::new(2, 2, 5, image).unwrap();
        let groups: Vec<_> = plan
            .nonce_sites()
            .filter(|(site, _)| !matches!(site,FrontEndSite::Round{index,..} if *index!=0))
            .map(|(site, _)| site)
            .collect();
        assert_eq!(groups, expected);
    }
}
