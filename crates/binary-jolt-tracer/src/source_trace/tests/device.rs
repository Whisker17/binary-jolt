use super::*;

#[test]
fn halts_and_capacity_at_chunk_boundaries() {
    for rows in [0, 1, 2, 3, 5, 6, 7] {
        for capacity in [0, 1, TEST_CHUNK, rows] {
            let mut f = Fixture::new();
            f.inputs.advice_tape = Some(vec![11, 13, 17]);
            for _ in 0..rows {
                f.addi(0, 0, 0, 0, 0, 0);
            }
            f.halt();
            let output = f.complete_with_capacity(capacity);
            assert_eq!(output.dimensions.trace_length, rows);
        }
    }
}

#[test]
fn late_output_and_io_gap_stores() {
    let mut f = Fixture::new();
    let layout = f.layout();
    f.address(5, layout.output_start);
    f.address(6, layout.io_end);
    f.addi(7, 0, 0, 0, 1, 1);
    for _ in 0..6 {
        f.addi(0, 0, 0, 0, 0, 0);
    }
    f.emit(
        s(3, 5, 7, 0),
        registers(Some((5, layout.output_start)), Some((7, 1)), None),
        write(layout.output_start, 0, 1),
    );
    f.emit(
        s(0, 6, 7, 0),
        registers(Some((6, layout.io_end)), Some((7, 1)), None),
        write(layout.io_end, 0, 1),
    );
    for _ in 0..6 {
        f.addi(0, 0, 0, 0, 0, 0);
    }
    f.halt();
    let output = f.complete_with_capacity(10);
    assert_eq!(output.device.outputs, 1u64.to_le_bytes());
    assert!(!output.device.panic);
}

/// Every doubleword of the I/O gap `[io_end, RAM_START_ADDRESS)` is
/// zero-initialized read/write memory: a load reads the last store, stores may
/// repeat, and a byte store at the gap's first byte leaves the panic bit clear.
#[test]
fn io_gap_is_read_write() {
    let layout = Fixture::new().layout();
    for address in [layout.io_end, layout.io_end + 8, ENTRY - 8] {
        let mut f = Fixture::new();
        f.address(5, address);
        f.emit(
            i(0x03, 3, 6, 5, 0),
            registers(Some((5, address)), None, Some((6, 0, 0))),
            read(address, 0),
        );
        f.addi(6, 0, 0, 0, 0x5a, 0x5a);
        f.emit(
            s(0, 5, 6, 0),
            registers(Some((5, address)), Some((6, 0x5a)), None),
            write(address, 0, 0x5a),
        );
        f.emit(
            s(0, 5, 6, 1),
            registers(Some((5, address)), Some((6, 0x5a)), None),
            write(address, 0x5a, 0x5a5a),
        );
        f.emit(
            i(0x03, 3, 7, 5, 0),
            registers(Some((5, address)), None, Some((7, 0, 0x5a5a))),
            read(address, 0x5a5a),
        );
        f.halt();
        assert!(!f.complete().device.panic);
    }
}

#[test]
fn termination() {
    for (word, panic) in [(HALT, false), (EBREAK, true)] {
        let mut f = Fixture::new();
        f.addi(5, 0, 0, 0, 1, 1);
        f.words.extend([word, i(0x13, 0, 6, 0, 1)]);
        let output = f.complete();
        assert_eq!(output.dimensions.trace_length, 1);
        assert_eq!(output.device.panic, panic);
    }
    for word in [b(0, 0, 0, 0), j(0, 0), j(1, 0)] {
        let mut f = Fixture::new();
        f.words.extend([word, HALT]);
        f.backend_error(SourceTraceError::EndedWithoutHalt { pc: ENTRY });
    }
    let mut f = Fixture::new();
    f.address(5, ENTRY + 16);
    f.words.extend([i(0x67, 0, 0, 5, 0), HALT]);
    f.backend_error(SourceTraceError::EndedWithoutHalt { pc: ENTRY + 16 });
    // `jalr x5, 0(x5)` lands on itself but links past itself, so it runs again
    // and leaves; `jalr x5, -4(x5)` links back to itself and is a fixed point.
    let mut f = Fixture::new();
    f.address(5, ENTRY + 16);
    f.emit_to(
        i(0x67, 0, 5, 5, 0),
        registers(
            Some((5, ENTRY + 16)),
            None,
            Some((5, ENTRY + 16, ENTRY + 20)),
        ),
        RamAccess::NoOp,
        ENTRY + 16,
    );
    f.expected.push(SourceTraceRow::new(
        4,
        ENTRY + 16,
        ENTRY + 20,
        registers(
            Some((5, ENTRY + 20)),
            None,
            Some((5, ENTRY + 20, ENTRY + 20)),
        ),
        RamAccess::NoOp,
    ));
    f.halt();
    f.complete();
    let mut f = Fixture::new();
    f.address(5, ENTRY + 20);
    f.words.extend([i(0x67, 0, 5, 5, -4), HALT]);
    f.backend_error(SourceTraceError::EndedWithoutHalt { pc: ENTRY + 16 });
}

#[test]
fn io() {
    let mut f = Fixture::new();
    f.inputs.inputs = DATA.to_le_bytes().to_vec();
    f.inputs.trusted_advice = vec![17, 19];
    f.inputs.untrusted_advice = vec![23, 29];
    let layout = f.layout();
    f.address(5, layout.input_start);
    f.address(6, layout.output_start);
    f.emit(
        i(0x03, 3, 8, 5, 0),
        registers(Some((5, layout.input_start)), None, Some((8, 0, DATA))),
        read(layout.input_start, DATA),
    );
    f.emit(
        s(3, 6, 8, 0),
        registers(Some((6, layout.output_start)), Some((8, DATA)), None),
        write(layout.output_start, 0, DATA),
    );
    f.halt();
    assert_eq!(f.complete().device.outputs, DATA.to_le_bytes());
}

#[test]
fn advice_loads() {
    for trusted in [false, true] {
        let mut f = Fixture::new();
        f.inputs.trusted_advice = vec![0x81, 0x92];
        f.inputs.untrusted_advice = vec![0xa3, 0xb4];
        let layout = f.layout();
        let (address, word, signed) = if trusted {
            (layout.trusted_advice_start, 0x9281, 0xffff_ffff_ffff_9281)
        } else {
            (layout.untrusted_advice_start, 0xb4a3, 0xffff_ffff_ffff_b4a3)
        };
        f.address(5, address);
        f.emit(
            i(0x03, 1, 6, 5, 0),
            registers(Some((5, address)), None, Some((6, 0, signed))),
            read(address, word),
        );
        f.emit(
            i(0x03, 3, 7, 5, 0),
            registers(Some((5, address)), None, Some((7, 0, word))),
            read(address, word),
        );
        f.halt();
        f.complete();
    }
}

#[test]
fn output_subword_observations() {
    let mut f = Fixture::new();
    let address = f.layout().output_start;
    f.address(5, address);
    f.addi(6, 0, 0, 0, -1, u64::MAX);
    let mut pre = 0;
    for (funct3, offset, post) in [
        (0, 7, 0xff00_0000_0000_0000),
        (1, 2, 0xff00_0000_ffff_0000),
        (2, 0, 0xff00_0000_ffff_ffff),
    ] {
        f.emit(
            s(funct3, 5, 6, offset),
            registers(Some((5, address)), Some((6, u64::MAX)), None),
            write(address, pre, post),
        );
        f.emit(
            i(0x03, 3, 7, 5, 0),
            registers(Some((5, address)), None, Some((7, pre, post))),
            read(address, post),
        );
        pre = post;
    }
    f.halt();
    assert_eq!(
        f.complete().device.outputs,
        [255, 255, 255, 255, 0, 0, 0, 255]
    );
}
