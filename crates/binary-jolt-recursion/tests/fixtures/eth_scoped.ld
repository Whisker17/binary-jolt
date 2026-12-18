ENTRY(_start)

/* I/O for 8 untrusted advice bytes, 8 output bytes and no other input. */
eth_scoped_advice = 0x7fffffe0;
eth_scoped_output = 0x7fffffe8;
eth_scoped_work = 0x80000400;

PHDRS {
    text PT_LOAD FLAGS(5);
}

SECTIONS {
    .text 0x80000000 : { *(.text) } :text
    /DISCARD/ : { *(.comment) *(.riscv.attributes) }
}

/* Pair FMUL128 expands to two trace rows. */
ASSERT(eth_scoped_first_cut == _start + 63 * 4, "unexpected First length")
ASSERT(eth_scoped_second_cut == _start + 127 * 4, "unexpected Middle length")
ASSERT(ADDR(.text) + SIZEOF(.text) <= eth_scoped_work, "work buffers overlap code")
