#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests index a bounded P1 fixture"
)]

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::with_modulus;

use super::{coefficient_at, eq_at_index, multilinear_at, Draws, Q};
use crate::bitz::piop::layout::tests::{last_live_fixture, last_live_reference};
use crate::bitz::piop::{block_weights, rectangle_coefficients};

// keep: (c) Full-height field weights agree with Boolean injection
#[test]
fn fq_weight_matches_boolean_injection_and_off_cube_extension() {
    let (_, layout) = last_live_fixture();
    with_modulus(Q, |fq| {
        let mut draws = Draws(29);
        let lambdas = draws.residues(&fq, 3 * layout.equation_slots());
        let rho = draws.residues(&fq, layout.log_slots());
        let r = draws.residues(&fq, layout.log_bits());
        let mut dense = vec![fq.zero(); 1 << layout.log_bits()];
        let mut last_address = None;
        for (rectangle, reference) in layout.rectangles().iter().zip(last_live_reference()) {
            let block = &layout.blocks()[rectangle.block];
            let columns = rectangle_coefficients(&fq, &layout, rectangle, &lambdas);
            if block.opcode() == Some(MOpcode::MULHU) {
                let last = block.records - 1;
                last_address = Some((
                    reference.offset + (last << reference.width),
                    block.offset + last,
                ));
            }
            for i in 0..1 << reference.height {
                let weight = eq_at_index(&fq, &rho, block.offset + i);
                for (bit, &column) in columns.iter().enumerate() {
                    let address = reference.offset + bit as u64 + (i << reference.width);
                    dense[address as usize] = fq.mul(weight, column);
                }
            }
        }
        let weights = block_weights(&fq, &layout, &rho);
        assert_eq!(
            coefficient_at(&fq, &layout, &weights, &rho, &lambdas, &r),
            multilinear_at(&fq, dense, &r),
        );

        let (address, slot) = last_address.unwrap();
        let boolean = |index, len| {
            (0..len)
                .map(|bit| fq.from_u64((index >> bit) & 1))
                .collect::<Vec<_>>()
        };
        let r = boolean(address, layout.log_bits());
        let weight = |rho| {
            coefficient_at(
                &fq,
                &layout,
                &block_weights(&fq, &layout, rho),
                rho,
                &lambdas,
                &r,
            )
        };
        let source_point = boolean(slot, layout.log_slots());
        let wrong_source = boolean(slot - 1, layout.log_slots());
        assert_ne!(weight(&source_point), fq.zero());
        assert_eq!(weight(&wrong_source), fq.zero());
    })
    .unwrap();
}
