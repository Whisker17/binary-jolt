// Assemble for RV64IM and extract .text as eth_scoped_xbigint.bin.
.option norvc
.option norelax
.text
.globl _start
_start:
    auipc t0, 0
    ld t1, -32(t0)
    li t2, 7
    mul t3, t1, t2
    addi a0, t0, 0x400
    addi a1, a0, 0x100
    addi a2, a0, 0x200
    addi s3, a0, 0x300
    sd t1, 0(a0)
    sd t2, 0(a1)
    .insn r 0x0b, 0, 0x62, zero, zero, zero // Narrow MULMOD, slot zero
    ld t2, 0(a2)

    .rept 63 - (. - _start) / 4
    nop
    .endr
    sd t2, 7(s3)
    ld t2, 7(s3)
    sd t2, -24(t0)
    .insn i 0x5b, 3, zero, zero, 0
