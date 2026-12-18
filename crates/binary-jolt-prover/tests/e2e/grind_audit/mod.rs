//! Replay the same registered routes that regenerate the grinding ledger.
use crate::{
    binary_fixture, bitz::support::population::default_gate_fixture, certify::certify,
    keccak_fixture, wire,
};

mod replay;
pub(super) use replay::check_front_census;

// keep: (c) recorded routes pin grinding shortfalls and PT0 price, execution and squeeze parity
#[test]
fn every_route_phase_meets_the_loss_rule_or_is_listed() {
    replay::every_route_phase_meets_the_loss_rule_or_is_listed();
}

// keep: (c) the ordered BASE replay covers the public joint M and Xbigint fixture
#[test]
fn public_m_and_bigint_replay() {
    replay::public_m_and_bigint_replay();
}

mod routes {
    use super::replay::routes;

    // keep: (d) the registered Zicclsm proof pins the wire and grind schedule for both straddle families
    #[test]
    fn route_7_zicclsm() {
        routes::route_7_zicclsm();
    }

    // keep: (d) the registered RV64IM proof pins the wire and grind schedule for MUL and DIV
    #[test]
    fn route_8_rv64im() {
        routes::route_8_rv64im();
    }

    // keep: (a) a registered two-cycle M proof closes the exempt pointer through WHIR.
    #[test]
    fn exempt_m_round_trip() {
        routes::exempt_m_round_trip();
    }

    // keep: (d) the registered chunk pair pins the wire and grind schedule of a First straddle and its Last successor
    #[test]
    fn route_9_continuation() {
        routes::route_9_continuation();
    }

    // keep: (d) one registered proof pins the mixed-family wire and rejects either tampered writer
    #[test]
    fn route_10_multi_family() {
        routes::route_10_multi_family();
    }

    // keep: (c) the ordered BASE replay also covers a chunk with two snapshot endpoints
    #[test]
    fn continuation_middle_replay() {
        routes::continuation_middle_replay();
    }

    // keep: (c) the public Zbc fixture checks the retained-binary segment without other families
    #[test]
    fn public_zbc_replay() {
        routes::public_zbc_replay();
    }
}
