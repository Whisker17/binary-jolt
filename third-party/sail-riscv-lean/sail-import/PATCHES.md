# Departures from upstream Sail RISC-V

The source is [`riscv/sail-riscv` at `266473f8b2872ac25f5cfaf5a4293d6421a40b5d`](https://github.com/riscv/sail-riscv/tree/266473f8b2872ac25f5cfaf5a4293d6421a40b5d).
[`PROVENANCE.toml`](PROVENANCE.toml) pins the inputs and the digest of the generated Lean files.
The table compares [the configuration used for extraction](rv64d_jolt.json) with
[the upstream default](rv64d_v256_e64.json), which instantiates
[`config/config.json.in`](https://github.com/riscv/sail-riscv/blob/266473f8b2872ac25f5cfaf5a4293d6421a40b5d/config/config.json.in)
for 64-bit registers, 256-bit vectors and 64-bit vector elements. Region numbers start at zero.
The comparison matches regions by purpose, so upstream regions 1 and 2 become regions 0 and 1
after removal of the read-only region.

Each model patch row identifies a hunk by file and subject. The proof column names uses in
[`Hart`](../../../BinaryJoltQed/BinaryJoltQed/Hart/), [`Refinement`](../../../BinaryJoltQed/BinaryJoltQed/Refinement/)
and [`Run/Sail`](../../../BinaryJoltQed/BinaryJoltQed/Run/Sail/). “None” means no theorem relies on
the changed behavior. All the proofs require the generated code to elaborate. The memory proofs
use `WholeRun.platformPma` in [`Hart/Platform.lean`](../../../BinaryJoltQed/BinaryJoltQed/Hart/Platform.lean).
[The input check](../scripts/check-sail-model.sh) compares its fields with the JSON. Lean does
not derive this list from the JSON.

The patches apply in order to [handwritten support](patches/sail-riscv-lean-handwritten.patch),
[the processor and platform](patches/sail-riscv-jolt-hart.patch) and
[unused declarations](patches/sail-riscv-no-unused-axioms.patch). LR means load-reserved and
SC means store-conditional. An upstream pull request in the status column identifies the
corresponding change. The configuration values are Jolt's choices even when upstream supports
the same option.

The Rust ISA crate implements carry-less multiplication in
[`carryless_product`](../../../crates/binary-jolt-isa/src/binary_multiply.rs).
We select Sail's Zbc module and keep the upstream default `extensions.Zbc.supported = true`.
This adds `CLMUL`, `CLMULR` and `CLMULH` to [the instruction type](../LeanRV64D/Defs.lean)
and [the decoder and execution functions](../LeanRV64D/InstsEnd.lean).
[`currentlyEnabled Ext_Zbc`](../LeanRV64D/Types.lean) returns `pure (hartSupports Ext_Zbc)`,
which is `pure true` independently of `misa`. The decoder also accepts Zbkc for `CLMUL`
and `CLMULH`, but the Zbc check succeeds first. [The generated diff](patches/lean-rv64d-zbc.patch)
lets the digest check undo both the module and configuration changes relative to jolt-qed.

For Zicclsm, [the Jolt configuration](rv64d_jolt.json) changes both
`memory.misaligned.supported` and `memory.misaligned.byte_by_byte` from false to true
relative to jolt-qed. Enabling support restores the upstream default. With
`allowed_within_exp = 0` and `order_decreasing = false`, Sail handles a misaligned
scalar load or store one byte at a time in increasing address order. LR, SC and AMOs
still require alignment. [The generated diff](patches/lean-rv64d-zicclsm.patch)
lets the digest check undo the two configuration changes on a copy of the tree.

All masks use this model. On aligned accesses, `access_causes_misaligned_exception`
returns false and `split_misaligned` returns one full-width piece with either setting.
For masks without Zicclsm, [`Window.locate`](../../../BinaryJoltQed/BinaryJoltQed/Machine.lean)
requires alignment. With Zicclsm the machine also permits misaligned accesses
inside the window. [`step_refines_load` and `step_of_sail_load`](../../../BinaryJoltQed/BinaryJoltQed/Refinement/Load.lean)
use the load proof in both cases. The reverse direction assumes
[`StaysInside`](../../../BinaryJoltQed/BinaryJoltQed/Refinement/Relation.lean),
which requires `exec` to succeed with a listed successor PC.
The byte splitting setting affects execution. The two generated diffs above
serve only to compare trees.

The extension settings determine what [`hartSupports`](../LeanRV64D/Extensions.lean) reports.
Module selection separately determines which instructions and checks Sail translates.
For example, the selection retains Zbb for the `ANDN` instruction in
[`RiscvInstruction.Matches`](../../../BinaryJoltQed/BinaryJoltQed/Hart/Instruction.lean).
A Zbb decoder pattern can therefore query B even though the configuration disables B and Zbb.

For a control and status register (CSR) instruction, [`doCSR`](../LeanRV64D/ZicsrInsts.lean)
calls [`check_CSR`](../LeanRV64D/SysControl.lean) before reading or writing the register.
If `is_CSR_accessible` returns false, the instruction returns `Illegal_Instruction`.
A legalization function describes how a proposed value is adjusted if the write reaches it.

| Departure | Effect on the extracted model | Theorems that rely on it | Upstream status |
|---|---|---|---|
| Handwritten support, `RiscvExtras.lean` opens `THE_MODULE_NAME` | Lean resolves names in the generated namespace. Execution is unchanged. | None. | Merged upstream as [#1776](https://github.com/riscv/sail-riscv/pull/1776) and [#1876](https://github.com/riscv/sail-riscv/pull/1876). |
| Handwritten support, `RiscvExtras.lean` uses `extension.ctorIdx` | The `SizeOf extension` instance uses Lean’s renamed `ctorIdx` API. Its value is unchanged. | None. | Merged upstream as [#1667](https://github.com/riscv/sail-riscv/pull/1667). |
| Platform, `RiscvExtras.lean` replaces platform axioms | Console writes do nothing and reads return the empty string. Experimental extensions are off. Reservation operations move into Sail. The entropy source becomes opaque and the final patch removes it. | None for the console, experimental extensions or entropy. The reservation registers are covered below. | Jolt-specific. |
| Platform, `platform_config.sail` adds reservation options | The platform chooses how SC checks addresses and widths and whether returning from a trap clears a reservation. | None. | Exact addresses and trap returns merged upstream as [#1675](https://github.com/riscv/sail-riscv/pull/1675) and [#2048](https://github.com/riscv/sail-riscv/pull/2048). The width check is Jolt-specific. |
| Platform, `platform_config.sail` adds `ExtContextPolicy` | The platform chooses which values the floating-point status field `mstatus.FS` can hold. | None. | Merged upstream as [#1743](https://github.com/riscv/sail-riscv/pull/1743). |
| Platform, `sys_regs.sail` defines `legalize_extStatus` | The three policies force Off, map every non-Off value to Dirty, or preserve all four values. | None. | Merged upstream as [#1743](https://github.com/riscv/sail-riscv/pull/1743). |
| Platform, `sys_regs.sail` changes `legalize_mstatus` | Writes to FS follow the configured policy. Zfinx still forces Off. | None. The decoder proofs cover the instruction encodings only. | The policy merged upstream as [#1743](https://github.com/riscv/sail-riscv/pull/1743). This patch retains the pinned Zfinx guard. |
| Platform, `sys_regs.sail` changes the `mstatus` register initializer | [`sail_model_init`](../LeanRV64D.lean) initializes `mstatus.MPP` to Machine when user mode is absent. [`reset_sys`](../LeanRV64D/SysControl.lean) preserves MPP. If MPP is `00` at reset, a subsequent MRET with that value returns to User. | None. The witness in `Rv64i.represents_satisfiable` gets its MPP bits from `System.systemProject`. | Jolt-specific. |
| Platform, `base_insts.sail` changes `MRET` | A successful machine trap return clears the reservation if configured. This option is off here. | None. `Decode.joltDecode_agrees` covers decoding MRET only. | Merged upstream as [#2048](https://github.com/riscv/sail-riscv/pull/2048). |
| Platform, `base_insts.sail` changes `SRET` | A successful supervisor trap return clears the reservation if configured. Supervisor mode is absent here. | None. | Merged upstream as [#2048](https://github.com/riscv/sail-riscv/pull/2048). |
| Platform, `validate_config.sail` corrects `check_pma_regions` | Recursive checks keep the arithmetic atomic requirement (Ziccamoa) and compare-and-swap requirement (Ziccamoc) in order for every region. | None. The proofs supply the region list directly. | Jolt-specific argument swap. Upstream [#1634](https://github.com/riscv/sail-riscv/pull/1634) merged a record that also prevents the swap. |
| Platform, `sys_reservation.sail` replaces external functions with registers | LR records validity, physical address and width. SC tests the configured match. Cancellation clears all three fields. | `Step.systemProject_get?_of_not_overlaid`, `Step.systemProject_overlaid_present`, `WholeRun.stepInvariant_systemProject` and `Rv64i.represents_satisfiable` use the registers. None proves LR or SC execution. | Jolt-specific. |
| Platform, `vmem_utils.sail` passes the SC width to `match_reservation` | A wider SC can fail the reservation test even at the same address. | None. | Jolt-specific. |
| Unused declarations, `RiscvExtras.lean` removes 67 floating-point axioms and `get_16_random_bits` | The selected modules call none of them. The generated model declares no axioms or opaque constants. | None. | Jolt-specific. |
| [Module selection](PROVENANCE.toml) in place of all modules | The 30 selected modules restrict the 16-bit and 32-bit decoders to their instructions. For B, H, Sscofpmf, Ssqosid, Zfhmin, Zicbom, Zicboz, Zicntr and Zkr, [`currentlyEnabled`](../LeanRV64D/Types.lean) hits an assertion where the full model returns false. [`sail_model_init`](../LeanRV64D.lean) calls `legalize_senvcfg`, which queries Zicboz and Zicbom, so initialization fails. | `Decode.joltDecode_agrees` covers words accepted by `joltDecode` under `Step.StepInvariant` with `misa = Decode.resetMisa`. `Rv64i.try_step_simulates_of` and `Run.Sail.sailExtractSound` use `try_step` from a supplied state satisfying `Represents`. None uses the assertion or runs `sail_model_init`. | Jolt-specific. |
| `base.writable_misa` changes from true to false | For CSR writes, `legalize_misa` keeps the old value. Reset sets the extension bits separately through `reset_misa`. | None. `Decode.joltDecode_agrees` assumes `Decode.resetMisa` is present. | Jolt-specific. |
| `base.writable_fiom` changes from true to false | The FIOM expressions in [`legalize_menvcfg` and `legalize_senvcfg`](../LeanRV64D/Types.lean) select zero. This machine-only configuration rejects accesses to `menvcfg` (0x30A, requires U) and `senvcfg` (0x10A, requires S). Both functions query Zicboz and Zicbom, triggering the `currentlyEnabled` assertion described in the module selection row. | None. Machine-mode fences ignore these bits. | Jolt-specific. |
| `base.writable_hpm_counters.value` changes from `0xFFFF_FFFF` to `0x0` | The mask forces bits 3 through 31 of the [`legalize_mcounteren` and `legalize_mcountinhibit`](../LeanRV64D/SysRegs.lean) results to zero. Machine mode can access `mcountinhibit` (0x320). Without user mode, `mcounteren` (0x306) is inaccessible. Omitting Zihpm makes accesses to counters 3 through 31 illegal, including `CSRRS x1, mhpmcounter3, x0` (CSR 0xB03). | None. | Jolt-specific. |
| `base.scounteren_writable_bits.value` changes from `0xFFFF_FFFF` to `0x0` | The mask forces bits 3 through 31 of the `legalize_scounteren` result to zero. Access to `scounteren` (0x106) is illegal because supervisor mode is absent. | None. | Jolt-specific. |
| `base.mstatus.fs_legal_states` is added with value `ExtContext_Off` | CSR writes to `mstatus` force its FS field to Off. | None. | Jolt-specific. |
| `memory.pmp.count` changes from 16 to 0 | Physical memory protection checks return no fault. Region permissions still apply. The zero entry count makes all `pmpcfg` and `pmpaddr` CSRs inaccessible. | `HartConfig.pmpCheck_run`, `io_checks`, `ram_checks` and `fetch_regions`. | Jolt-specific. |
| `memory.pmp.usable_count` changes from 16 to 0 | The [configuration and address write functions](../LeanRV64D/PmpRegs.lean) update no entries. The total count already prevents CSR access. | None. `HartConfig.pmpCheck_run` uses the total count. | Jolt-specific. |
| `memory.misaligned.byte_by_byte` changes from false to true | Sail splits misaligned scalar loads and stores into bytes even when larger aligned pieces would fit. | [`vmem_read_of_bytes`](../../../BinaryJoltQed/BinaryJoltQed/Hart/Misaligned.lean) and [`vmem_write_of_bytes`](../../../BinaryJoltQed/BinaryJoltQed/Hart/MisalignedStore.lean) rely on byte splitting for widths 2, 4 and 8. See [`misaligned_load`](../../../BinaryJoltQed/BinaryJoltQed/Refinement/Load/Execute.lean) and [`execute_store_run`](../../../BinaryJoltQed/BinaryJoltQed/Refinement/Store/Execute.lean). | Jolt-specific. |
| `memory.dtb_address.value` changes from `0x1000` to `0x0` | The configured address for an optional device tree is zero. | None. The proofs supply memory directly. | Jolt-specific. |
| Upstream `memory.regions[0]` is removed | The read-only region from `0x1000` to `0x1fff` disappears. No region covers addresses below `0x40000000`. | `io_matching` and `matching_platform_ram` unfold the two-region list. Neither uses a fault below it. | Jolt-specific. |
| `memory.regions[0].base.value` changes from `0x2000000` to `0x40000000` | The I/O region starts above the core-local interrupt controller. Access to the controller fails the region check. | `io_matching`, `matching_platform_ram` and `not_mmio_io` use the lower bound. | Jolt-specific. |
| `memory.regions[0].size.value` changes from `0x2000000` to `0x40000000` | The readable, writable, non-executable I/O region ends just below `0x80000000`. | `io_matching`, `io_checks` and `matching_platform_ram`. | Jolt-specific. |
| `memory.regions[0].attributes.read_idempotent` changes from false to true | The I/O region permits repeated reads without additional effects. | None. `io_checks` uses ordinary data reads. | Jolt-specific. |
| `memory.regions[0].attributes.write_idempotent` changes from false to true | The I/O region permits repeated writes of the same value without additional effects. | None. `io_checks` uses ordinary data writes. | Jolt-specific. |
| `memory.regions[0].attributes.atomic_support` changes from `AMONone` to `AMOArithmetic` | I/O permits atomic operations except compare-and-swap. It still disallows reservations. | None. `io_checks` covers plain loads and stores. | Jolt-specific. |
| `memory.regions[1].size.value` changes from `0x80000000` to `0xFFFFFFFF80000000` | RAM starts at `0x80000000` and extends through the last 64-bit address. | `matching_platform_ram`, `ram_checks` and `Rv64i.fetch_decode`. | Jolt-specific. |
| `memory.regions[1].attributes.atomic_support` changes from `AMOCASQ` to `AMOArithmetic` | RAM permits atomic operations except compare-and-swap. | `ram_checks` proves permission for operations other than `AMOCAS`. | Jolt-specific. |
| `memory.regions[1].attributes.supports_cbo_zero` changes from true to false | RAM rejects cache-block zero operations. | None. | Jolt-specific. |
| `memory.regions[1].attributes.supports_pte_read` changes from true to false | Hardware page-table walks cannot read entries in RAM. | None. | Jolt-specific. |
| `memory.regions[1].attributes.supports_pte_write` changes from true to false | Hardware page-table walks cannot update entries in RAM. | None. | Jolt-specific. |
| `platform.reservation.require_exact_reservation_addr` is added with value true | SC must use the exact physical address recorded by LR. | None. | Jolt-specific. |
| `platform.reservation.require_width_within` is added with value true | SC cannot write more bytes than LR read. | None. | Jolt-specific. |
| `platform.reservation.invalidate_on_xret` is added with value false | Returning from a trap preserves the reservation. | None. | Jolt-specific. |
| `extensions.F.supported` changes from true to false | The processor does not advertise single-precision floating-point instructions. | `Step.hartSupports_C` evaluates F and D support. RV64 needs no compressed single-precision instructions. | Jolt-specific. |
| `extensions.D.supported` changes from true to false | The processor does not advertise double-precision floating-point instructions. The floating-point register width is 32 bits. | `Step.hartSupports_C` and `Step.currentlyEnabled_Zca_run` use the fact that C needs no Zcd when D is absent. | Jolt-specific. |
| `extensions.V.support_level` changes from `Full` to `Disabled` | The processor does not advertise vector instructions. | None. | Jolt-specific. |
| `extensions.B.supported` changes from true to false | The processor does not advertise the combined bit-manipulation extension. A query about B reaches the assertion above. | None. | Jolt-specific. |
| `extensions.S.supported` changes from true to false | The processor does not advertise supervisor mode. Address translation stays bare in machine mode with MPRV clear. | `HartConfig.hartSupports_S`, `HartConfig.currentlyEnabled_S_run` and `Step.dispatchInterrupt_run`. | Jolt-specific. |
| `extensions.U.supported` changes from true to false | The processor does not advertise user mode. | None. The step invariant requires machine mode directly. | Jolt-specific. |
| `extensions.Zibi.supported` changes from true to false | The processor does not advertise the experimental immediate branches BEQI and BNEI. | None. | Jolt-specific. |
| `extensions.Zic64b.supported` changes from true to false | The processor does not advertise the architectural guarantee of 64-byte cache blocks. The configured size remains 64 bytes. | None. | Jolt-specific. |
| `extensions.Zicbom.supported` changes from true to false | The processor does not advertise cache-block clean, flush and invalidate operations. | None. | Jolt-specific. |
| `extensions.Zicbop.supported` changes from true to false | The processor does not advertise cache-block prefetch hints. | None. | Jolt-specific. |
| `extensions.Zicboz.supported` changes from true to false | The processor does not advertise the cache-block zero instruction. | None. | Jolt-specific. |
| `extensions.Ziccamoc.supported` changes from true to false | The processor does not advertise the requirement that all coherent, cacheable regions support quadword compare-and-swap. | None. | Jolt-specific. |
| `extensions.Zicfilp.supported` changes from true to false | The processor does not advertise landing-pad checks on indirect control transfers. | `HartConfig.hartSupports_Zicfilp`, `HartConfig.currentlyEnabled_Zicfilp_run`, `Decode.landingPad_disabled` and `Decode.joltDecode_agrees`. | Jolt-specific. |
| `extensions.Zicfiss.supported` changes from true to false | The processor does not advertise hardware shadow stacks. | None. | Jolt-specific. |
| `extensions.Zicond.supported` changes from true to false | The processor does not advertise conditional zero instructions. | None. | Jolt-specific. |
| `extensions.Zicntr.supported` changes from true to false | The processor does not advertise the cycle, time and instructions-retired counter extension. | None. | Jolt-specific. |
| `extensions.Zifencei.supported` changes from true to false | The processor does not advertise the instruction-fetch fence FENCE.I. | None. The proved fence instruction is FENCE. | Jolt-specific. |
| `extensions.Zihintntl.supported` changes from true to false | The processor does not advertise non-temporal locality hints. | None. | Jolt-specific. |
| `extensions.Zihintpause.supported` changes from true to false | The processor does not advertise the PAUSE hint. | None. | Jolt-specific. |
| `extensions.Zihpm.supported` changes from true to false | The processor does not advertise the hardware performance-monitoring counter extension. | None. | Jolt-specific. |
| `extensions.Zimop.supported` changes from true to false | The processor does not advertise instructions reserved for future operations that currently write zero. | None. | Jolt-specific. |
| `extensions.Zabha.supported` changes from true to false | The processor does not advertise byte and halfword atomic memory operations. | None. | Jolt-specific. |
| `extensions.Zacas.supported` changes from true to false | The processor does not advertise atomic compare-and-swap instructions. | None. | Jolt-specific. |
| `extensions.Zawrs.supported` changes from true to false | The processor does not advertise waiting on a reservation set. | None. | Jolt-specific. |
| `extensions.Zfa.supported` changes from true to false | The processor does not advertise additional floating-point instructions. | None. | Jolt-specific. |
| `extensions.Zfbfmin.supported` changes from true to false | The processor does not advertise scalar conversions between single precision and bfloat16. | None. | Jolt-specific. |
| `extensions.Zfh.supported` changes from true to false | The processor does not advertise full half-precision floating-point arithmetic. | None. | Jolt-specific. |
| `extensions.Zfhmin.supported` changes from true to false | The processor does not advertise the minimal half-precision transfer and conversion instructions. | None. | Jolt-specific. |
| `extensions.Zcd.supported` changes from true to false | The processor does not advertise compressed double-precision loads and stores. | `Step.hartSupports_C` holds with Zcd off because D is off. | Jolt-specific. |
| `extensions.Zcb.supported` changes from true to false | The processor does not advertise additional compressed integer instructions. | None. | Jolt-specific. |
| `extensions.Zcmop.supported` changes from true to false | The processor does not advertise compressed instructions reserved for future operations. | None. | Jolt-specific. |
| `extensions.Zbkb.supported` changes from true to false | The processor does not advertise bit manipulation for scalar cryptography. | None. | Jolt-specific. |
| `extensions.Zbkc.supported` changes from true to false | The processor does not advertise carry-less multiplication for scalar cryptography. | None. | Jolt-specific. |
| `extensions.Zbkx.supported` changes from true to false | The processor does not advertise crossbar permutations. | None. | Jolt-specific. |
| `extensions.Zknd.supported` changes from true to false | The processor does not advertise scalar AES decryption. | None. | Jolt-specific. |
| `extensions.Zkne.supported` changes from true to false | The processor does not advertise scalar AES encryption. | None. | Jolt-specific. |
| `extensions.Zknh.supported` changes from true to false | The processor does not advertise scalar SHA-2 operations. | None. | Jolt-specific. |
| `extensions.Zkr.supported` changes from true to false | The processor does not advertise the entropy source accessed through the seed register. | None. | Jolt-specific. |
| `extensions.Zksed.supported` changes from true to false | The processor does not advertise scalar SM4 operations. | None. | Jolt-specific. |
| `extensions.Zksh.supported` changes from true to false | The processor does not advertise scalar SM3 operations. | None. | Jolt-specific. |
| `extensions.Zkt.supported` changes from true to false | The processor does not advertise the scalar data-independent execution latency guarantee. | None. | Jolt-specific. |
| `extensions.Zvabd.supported` changes from true to false | The processor does not advertise experimental vector absolute values and absolute differences. | None. | Jolt-specific. |
| `extensions.Zvfbfmin.supported` changes from true to false | The processor does not advertise vector conversions between single precision and bfloat16. | None. | Jolt-specific. |
| `extensions.Zvfbfwma.supported` changes from true to false | The processor does not advertise widening vector bfloat16 multiply-accumulate operations. | None. | Jolt-specific. |
| `extensions.Zvfh.supported` changes from true to false | The processor does not advertise full vector half-precision arithmetic. | None. | Jolt-specific. |
| `extensions.Zvfhmin.supported` changes from true to false | The processor does not advertise minimal vector half-precision conversions. | None. | Jolt-specific. |
| `extensions.Zvbb.supported` changes from true to false | The processor does not advertise vector bit manipulation. | None. | Jolt-specific. |
| `extensions.Zvbc.supported` changes from true to false | The processor does not advertise vector carry-less multiplication. | None. | Jolt-specific. |
| `extensions.Zvkg.supported` changes from true to false | The processor does not advertise vector Galois-field operations for GHASH. | None. | Jolt-specific. |
| `extensions.Zvkned.supported` changes from true to false | The processor does not advertise vector AES encryption and decryption. | None. | Jolt-specific. |
| `extensions.Zvknha.supported` changes from true to false | The processor does not advertise vector SHA-256 operations. | None. | Jolt-specific. |
| `extensions.Zvknhb.supported` changes from true to false | The processor does not advertise vector SHA-256 and SHA-512 operations. | None. | Jolt-specific. |
| `extensions.Zvksed.supported` changes from true to false | The processor does not advertise vector SM4 operations. | None. | Jolt-specific. |
| `extensions.Zvksh.supported` changes from true to false | The processor does not advertise vector SM3 operations. | None. | Jolt-specific. |
| `extensions.Zvkt.supported` changes from true to false | The processor does not advertise the vector data-independent execution latency guarantee. | None. | Jolt-specific. |
| `extensions.Ssccptr.supported` changes from true to false | The processor does not advertise the requirement that coherent, cacheable regions permit hardware page-table reads. | None. | Jolt-specific. |
| `extensions.Sscofpmf.supported` changes from true to false | The processor does not advertise supervisor counter overflow interrupts and privilege-mode filtering. | None. | Jolt-specific. |
| `extensions.Sscounterenw.supported` changes from true to false | The processor does not advertise the guarantee that supervisor counter-enable bits are writable for implemented counters. | None. | Jolt-specific. |
| `extensions.Sstc.supported` changes from true to false | The processor does not advertise supervisor timer compare registers. | None. | Jolt-specific. |
| `extensions.Sstvala.supported` changes from true to false | The processor does not advertise the guarantee that specified supervisor traps report a faulting address. | None. | Jolt-specific. |
| `extensions.Svinval.supported` changes from true to false | The processor does not advertise fine-grained address-translation invalidation instructions. | None. | Jolt-specific. |
| `extensions.Svrsw60t59b.supported` changes from true to false | The processor does not advertise the reservation of page-table entry bits 60 and 59 for software. | None. | Jolt-specific. |
| `extensions.Svnapot.supported` changes from true to false | The processor does not advertise naturally aligned power-of-two contiguous page mappings. | None. | Jolt-specific. |
| `extensions.Smcntrpmf.supported` changes from true to false | The processor does not advertise privilege-mode filtering of machine cycle and instruction-retirement counters. | None. | Jolt-specific. |
| `extensions.Sv39.supported` changes from true to false | The processor does not advertise 39-bit virtual addressing. | None. | Jolt-specific. |
| `extensions.Sv48.supported` changes from true to false | The processor does not advertise 48-bit virtual addressing. | None. | Jolt-specific. |
| `extensions.Sv57.supported` changes from true to false | The processor does not advertise 57-bit virtual addressing. | None. | Jolt-specific. |
| `extensions.Stateen.Smstateen.supported` changes from true to false | The processor does not advertise machine-mode controls for access to extension state. | None. | Jolt-specific. |
| `extensions.Stateen.Ssstateen.supported` changes from true to false | The processor does not advertise supervisor-mode controls for access to extension state. | None. | Jolt-specific. |
| `extensions.Ssqosid.supported` changes from true to false | The processor does not advertise supervisor quality-of-service identifiers. | None. | Jolt-specific. |
| `extensions.Svvptc.supported` changes from true to false | The processor does not advertise the guarantee that newly valid page-table entries become visible without a translation fence. | None. | Jolt-specific. |
| [Sail compiler patch](patches/1774-type-arithmetic.patch) for type-level arithmetic | The Lean backend preserves grouping around conditionals, division and remainder. In [`Defs.lean`](../LeanRV64D/Defs.lean), `flen` multiplies the entire conditional by eight. It is 32 bits with D off. With D on the patch gives 64 bits where the unpatched expression gives 8. | None uses floating-point arithmetic. The patch preserves the types emitted by the backend. | Open as [rems-project/sail#1774](https://github.com/rems-project/sail/pull/1774). |
| [`RvfiDii.lean`](../LeanRV64D/RvfiDii.lean) uses `discard` on 18 pure print results in `print_rvfi_exec` | Lean elaborates the sequence faster. Discarding these unit values leaves the state and result unchanged. | None calls the printer. | Jolt-specific rewrite. The elaborator fix merged as [leanprover/lean4#15682](https://github.com/leanprover/lean4/pull/15682). |
| [The generation script](../scripts/regen-sail-model.sh) removes file-wide heartbeat and recursion limits set by Sail | Lean applies its default elaboration limits. The model definitions are unchanged. | None. | Jolt-specific. |
| [The generation script](../scripts/regen-sail-model.sh) raises `maxRecDepth` locally | Lean allows depth 750 for `is_CSR_accessible`, 700 for `read_CSR` and 800 for `write_CSR` and the two decoders `encdec_backwards` and `encdec_backwards_matches`. The additional Zbc clauses take both decoders past depth 750. Execution is unchanged. | None. | Jolt-specific. |
