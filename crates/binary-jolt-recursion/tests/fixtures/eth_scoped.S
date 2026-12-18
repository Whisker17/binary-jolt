.option norvc
.option norelax
.text
.globl _start
.type _start, @function
_start:
    lla t0, eth_scoped_advice
    ld t0, 0(t0)
    addi t1, zero, 2
    addi t2, zero, 7
    mul t2, t1, t2
    beq t0, zero, .Loutput

    addi a4, zero, 5
    clmul a5, t1, t2
    .insn r 0x0b, 0, 0x60, a6, t1, a4 // Pair FMUL128

    lla a0, eth_scoped_work
    addi a1, a0, 0x100
    addi a2, a0, 0x200
    addi s3, a0, 0x300
    sd t1, 0(a0)
    sd t2, 0(a1)
    .insn r 0x0b, 0, 0x62, zero, zero, zero // Slot-zero MULMOD
    .insn r 0x0b, 2, 0x61, zero, zero, zero // SHA3-256 over 64 bytes

    .rept 43
    nop
    .endr
    sd t2, 7(s3)
.globl eth_scoped_first_cut
eth_scoped_first_cut:
    ld t2, 7(s3)
    .rept 64
    nop
    .endr
.globl eth_scoped_second_cut
eth_scoped_second_cut:
    .insn r 0x0b, 3, 0x61, zero, zero, zero // Keccak-256 over 64 bytes
.Loutput:
    lla t0, eth_scoped_output
    sd t2, 0(t0)
.globl eth_scoped_halt
eth_scoped_halt:
    .insn i 0x5b, 3, zero, zero, 0
.size _start, . - _start
