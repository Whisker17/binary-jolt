use crate::support::allocator::{self, AllocationMeasurement};
use binary_jolt_kernels::product_tree::{BitLeaves, ProductForest, ProductTreeError};
use jolt_field::F128;

// keep: (e) weights of the wrong length are refused before the forest allocates
#[test]
fn malformed_root_weights_are_rejected_without_allocating() {
    allocator::with_allocation_pool(1, |_| {
        let words = vec![0; 1 << 18];
        let bases = vec![F128::from_raw(1); 1 << 10];
        let leaves = BitLeaves::new(&words, &bases, 10, 14).unwrap();
        let measurement = AllocationMeasurement::begin();
        let result = ProductForest::with_root(leaves, &[2; 5], &[]);
        let stats = measurement.finish();

        assert!(matches!(
            result,
            Err(ProductTreeError::TableShape { vars: 14 })
        ));
        assert_eq!(stats.allocs, 0);
        assert_eq!(stats.peak_bytes, 0);
        assert_eq!(stats.final_bytes, 0);
    });
}
