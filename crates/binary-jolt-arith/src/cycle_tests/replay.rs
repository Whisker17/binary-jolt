use super::*;

// keep: (d) native trace sheets preserve high RAM indicators
#[test]
fn six_bit_ram_digits_are_streamed_into_each_native_sheet() {
    use crate::decode::SourceParts;
    let layout = Layout::new(8, 29, 0)
        .unwrap()
        .with_read_address_counts(2, 5)
        .unwrap();
    let bytecode = program(&layout);
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    for ram in [0, 63, (1 << 12) + 1, (1 << 24) + 37, (1 << 29) - 1] {
        let mut input = facts(7, ram * 8, 0x913, 0);
        input.ram_word_index = ram;
        input.ram_pre_value = 0x115;
        input.ram_post_value = 0x913;
        let sheets = [
            builder.bits_row_with_parts(&input, 0).unwrap().0,
            builder.bits_row_with_parts(&input, 1).unwrap().0,
        ];
        let (index, sources) =
            SourceParts::from_checked_bits(&layout, |sheet| &sheets[sheet]).unwrap();
        assert_eq!(index, 7);
        assert_eq!(sources.ram_index, ram);
        assert_eq!(sources.inc, 0x913 ^ 0x115);
    }
}
