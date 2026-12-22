"""Frozen wire vectors and hostile inputs for the registration descriptor codec."""

from dataclasses import replace
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from scripts import binary_jolt_descriptor_limits as descriptor_limits
from scripts import binary_jolt_registration_descriptor as descriptor_codec
from scripts.binary_jolt_format import EPOCH_OWNER, format_epoch
from scripts.binary_jolt_registration_descriptor import DescriptorError, RegistrationDescriptor


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "registration_descriptor.json"


class RegistrationDescriptorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectors = json.loads(FIXTURE.read_text())["vectors"]
        cls.rows = {
            vector["name"]: RegistrationDescriptor.decode(bytes.fromhex(vector["canonical_hex"]))
            for vector in cls.vectors
        }

    def assert_rejected(self, action, code=None):
        with self.assertRaises(DescriptorError) as caught:
            action()
        if code is not None:
            self.assertEqual(caught.exception.code, code)

    def copy_limit_sources(self, root):
        for relative in (*descriptor_limits.OWNER_CONSTANTS, descriptor_limits.EXPORT_PATH):
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((descriptor_limits.ROOT / relative).read_bytes())

    def records_offset(self, row):
        return 21 + 48 + 2

    # keep: (d) every frozen vector round-trips byte-identically and keeps its digest
    def test_frozen_vectors_round_trip(self):
        for vector in self.vectors:
            with self.subTest(vector=vector["name"]):
                canonical = bytes.fromhex(vector["canonical_hex"])
                row = self.rows[vector["name"]]
                self.assertEqual(row.encode(), canonical)
                self.assertEqual(row.digest().hex(), vector["digest_hex"])
                self.assertEqual(row.to_dict(), vector["descriptor"])
                self.assertEqual(RegistrationDescriptor.from_dict(vector["descriptor"]), row)
                self.assertEqual(RegistrationDescriptor.decode_for_suite(
                    canonical, expected_suite=row.hash_suite), row)

    # keep: (e) an offline import rejects a descriptor from the other digest suite
    def test_offline_import_rejects_foreign_digest_suite(self):
        for vector in self.vectors:
            canonical = bytes.fromhex(vector["canonical_hex"])
            foreign = descriptor_codec.KECCAK_HASH_SUITE + descriptor_codec.SHA3_HASH_SUITE - self.rows[
                vector["name"]].hash_suite
            with self.subTest(vector=vector["name"]):
                self.assert_rejected(lambda: RegistrationDescriptor.decode_for_suite(
                    canonical, expected_suite=foreign), "suite-mismatch")

    # keep: (e) block and fixture domains remain distinct after retiring the row tag
    def test_block_and_fixture_identity(self):
        block = self.rows["scoped-eth-block_64_committed"]
        fixture = next(row for name, row in self.rows.items() if "fixture" in name
                       and row.configuration == block.configuration and row.program_modes == block.program_modes)
        self.assertNotEqual(fixture.digest(), block.digest())
        for row in (fixture, block):
            wire = row.encode()
            for tag in (0, 1, 12, 14):
                self.assert_rejected(lambda: RegistrationDescriptor.decode(wire[:2] + bytes([tag]) + wire[2:]))

    # keep: (e) advised scope requires committed mode
    def test_advised_scope_rejects_public_mode(self):
        for name in ("scoped-eth-block_64_committed", "continuation-advice-benchmark_52_committed"):
            row = self.rows[name]
            self.assert_rejected(lambda: replace(row, program_modes=1).encode(), "range")
            self.assertNotEqual(replace(row, continuation_scope=0).digest(), row.digest())

    # keep: (e) the removed scope-1 continuation byte is refused
    def test_continuation_scope_one_is_refused(self):
        for name in ("fixture_2_committed", "scoped-eth-block_64_committed"):
            canonical = bytearray(self.rows[name].encode())
            canonical[-1] = 1
            with self.subTest(vector=name):
                self.assert_rejected(lambda: RegistrationDescriptor.decode(bytes(canonical)), "range")

    # keep: (e) each production size mask rejects a bit above its implementation bound
    def test_production_size_masks_reject_each_upper_edge(self):
        row = self.rows["scoped-eth-block_64_committed"]
        for field, maximum in (
            ("trace_bits", 31), ("ram_bits", 32), ("bytecode_bits", 28), ("image_bits", 26),
            ("static_row_bits", 29), ("committed_row_bits", 32),
        ):
            with self.subTest(field=field):
                over = replace(row, sizes=replace(row.sizes, **{field: 1 << (maximum + 1)}))
                self.assert_rejected(over.encode)

    # keep: (e) the production block binds its digest suite, so neither suite's block stands in for the other
    def test_production_block_binds_its_hash_suite(self):
        sha3 = self.rows["scoped-eth-block_64_committed"]
        keccak = self.rows["scoped-eth-block_64_committed_keccak"]
        self.assertEqual(replace(sha3, hash_suite=descriptor_codec.KECCAK_HASH_SUITE), keccak)
        self.assertNotEqual(sha3.digest(), keccak.digest())
        self.assert_rejected(lambda: replace(sha3, hash_suite=3).encode(), "range")

    # keep: (e) truncated and over-long encodings are rejected
    def test_every_truncated_prefix_and_trailing_byte_is_rejected(self):
        for vector in self.vectors:
            canonical = bytes.fromhex(vector["canonical_hex"])
            for end in range(len(canonical)):
                with self.subTest(vector=vector["name"], end=end):
                    self.assert_rejected(lambda: RegistrationDescriptor.decode(canonical[:end]))
            self.assert_rejected(lambda: RegistrationDescriptor.decode(canonical + b"\0"), "trailing")

    # keep: (e) unknown tags, versions, presence bits and identifiers are rejected
    def test_unknown_tags_versions_bits_and_ids_are_rejected(self):
        canonical = self.rows["fixture_1_committed"].encode()
        for offset, value in ((0, 2), (2, 2), (2, 8), (2, 9), (6, 3), (8, 2), (10, 2),
                              (12, 0), (12, 33), (20, 0), (20, 4), (len(canonical) - 1, 1)):
            damaged = bytearray(canonical)
            damaged[offset] = value
            with self.subTest(offset=offset, value=value):
                self.assert_rejected(lambda: RegistrationDescriptor.decode(bytes(damaged)))

    # keep: (d) the old Xbigint encoding carries a foreign epoch in the v1 header
    def test_retired_xbigint_identity_rejects_its_old_encoding(self):
        retired = (descriptor_codec.ROOT
                   / "crates/binary-jolt-verifier/tests/fixtures/superseded-xbigint-t25.bin").read_bytes()
        self.assert_rejected(lambda: RegistrationDescriptor.decode(retired), "wrong-epoch")

    # keep: (e) wrong epochs take precedence over malformed or oversized descriptor bodies
    def test_foreign_epoch_is_rejected_before_descriptor_body(self):
        row = self.rows["fixture_1_committed"]
        header = row.encode()[:2]
        wrong_epoch = (row.format_epoch ^ (1 << 24)).to_bytes(4, "little")
        max_payload = descriptor_codec.MAX_DESCRIPTOR_BYTES - len(header) - len(wrong_epoch)
        oversized = b"\xff" * (max_payload + 1)
        for prefix in (header + wrong_epoch, header + wrong_epoch + b"\xff"):
            for payload in (b"", b"\xff" * 128, b"\xff" * max_payload, oversized):
                self.assert_rejected(lambda: RegistrationDescriptor.decode(prefix + payload), "wrong-epoch")
                self.assert_rejected(lambda: RegistrationDescriptor.decode_for_suite(
                    prefix + payload, expected_suite=row.hash_suite), "wrong-epoch")
        wire = row.encode()[:6] + oversized
        self.assert_rejected(lambda: RegistrationDescriptor.decode(wire), "length")
        self.assert_rejected(lambda: RegistrationDescriptor.decode_for_suite(
            wire, expected_suite=row.hash_suite), "length")

    # keep: (d) use the exported Rust epoch as a little-endian word
    def test_epoch_export_drives_little_endian_codec(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            owner = root / EPOCH_OWNER
            owner.parent.mkdir(parents=True)
            declaration = "pub const FORMAT_EPOCH: u32 = 16909060;"
            owner.write_text(f"// {declaration}\n{declaration}\n")
            epoch = format_epoch(root)
            self.assertEqual(epoch, 0x01020304)
            with patch.object(descriptor_codec, "format_epoch", return_value=epoch):
                row = replace(self.rows["fixture_1_committed"], format_epoch=epoch)
                canonical = row.encode()
                self.assertEqual(canonical[2:6], b"\x04\x03\x02\x01")
                self.assertEqual(RegistrationDescriptor.decode(canonical), row)
            for invalid in (f"/*\n{declaration}\n*/", f'const UNRELATED: &str = "{declaration}";',
                            f"{declaration}\n{declaration}",
                            declaration.replace("16909060", "4294967296")):
                owner.write_text(invalid)
                with self.assertRaises(ValueError):
                    format_epoch(root)

    # keep: (e) record domains out of key order, duplicated, or with a non-boolean flag are rejected
    def test_record_catalogue_order_duplicates_and_booleans_are_rejected(self):
        row = self.rows["fixture_2_committed"]
        records = row.record_domains
        for changed in (records[1:], records[:-1] + (replace(records[-1], class_id=13),),
                        (records[0], records[0]) + records[2:], tuple(reversed(records))):
            self.assert_rejected(lambda: replace(row, record_domains=changed).encode())
        canonical = bytearray(row.encode())
        offset = self.records_offset(row)
        canonical[offset + 20] = 2
        self.assert_rejected(lambda: RegistrationDescriptor.decode(bytes(canonical)), "boolean")
        canonical = bytearray(row.encode())
        canonical[offset + 21:offset + 42] = canonical[offset:offset + 21]
        self.assert_rejected(lambda: RegistrationDescriptor.decode(bytes(canonical)), "order")

    # keep: (c) comment-only edits to the Rust limit owners leave the export unchanged
    def test_rust_comment_edits_preserve_the_limits_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.copy_limit_sources(root)
            for relative in descriptor_limits.OWNER_CONSTANTS:
                owner = root / relative
                owner.write_text(owner.read_text() + "\n// Limits stay the same.\n")
            self.assertEqual(descriptor_limits.load_limits(root), descriptor_limits.load_limits())

    # keep: (e) a tightened Rust limit needs a fresh export and then rejects descriptors above it
    def test_rust_limit_changes_require_a_fresh_export_and_change_validation(self):
        limits = descriptor_limits.load_limits()
        row = self.rows["continuation-advice-benchmark_20_committed"]
        canonical = row.encode()
        cases = (
            ("MAX_POINTER_READ_ENTRIES", row.caps.pointer_read_entries - 1),
            ("MAX_COMPILATION_TILES", row.caps.tiles - 1),
            ("MAX_COMPILATION_COEFFICIENT_ENTRIES", row.caps.expanded_coefficients - 1),
            ("MAX_LOG_IMAGE_WORDS", limits.max_log_image_words - 1),
            ("MAX_SCHEDULED_LOG_ROWS", limits.max_scheduled_log_rows - 1),
            ("MAX_EXECUTION_CHUNKS", 1),
            ("MAX_LOG_WORDS", limits.max_log_advice_words - 1),
            ("MAX_PUBLIC_IO_WORDS", limits.public_io_words_max - 1),
            ("SNAPSHOT_BITS_MAX", limits.snapshot_bits_max - 1),
        )
        for constant, tightened in cases:
            with self.subTest(constant=constant), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.copy_limit_sources(root)
                with patch.object(descriptor_limits, "ROOT", root):
                    relative = next(path for path, entries in descriptor_limits.OWNER_CONSTANTS.items()
                                    if any(name == constant for _, name, _ in entries))
                    owner = root / relative
                    source, changed = re.subn(rf"(\bconst\s+{constant}\s*:\s*\w+\s*=\s*)[^;]+;",
                                              rf"\g<1>{tightened};", owner.read_text())
                    self.assertEqual(changed, 1)
                    owner.write_text(source)
                    with self.assertRaises(descriptor_limits.LimitsExportError):
                        RegistrationDescriptor.decode(canonical)
                    (root / descriptor_limits.EXPORT_PATH).write_text(
                        json.dumps(descriptor_limits.build_export(root)))
                    self.assert_rejected(row.encode)

    # keep: (e) the codec follows the static limit up to the protocol ceiling
    def test_static_limit_respects_protocol_ceiling(self):
        row = self.rows["fixture_2_committed"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.copy_limit_sources(root)
            owner = root / "crates/binary-jolt-verifier/src/commitment.rs"
            original = owner.read_text()
            for maximum in (30, 33):
                with self.subTest(maximum=maximum), patch.object(descriptor_limits, "ROOT", root):
                    owner.write_text(re.sub(r"(const MAX_SCHEDULED_LOG_ROWS: usize = )\d+;",
                                           rf"\g<1>{maximum};", original))
                    (root / descriptor_limits.EXPORT_PATH).write_text(
                        json.dumps(descriptor_limits.build_export(root)))
                    self.assertEqual(RegistrationDescriptor.decode(row.encode()), row)
                    last = min(maximum, 32)
                    permitted = replace(row, sizes=replace(row.sizes, static_row_bits=1 << last))
                    self.assertEqual(RegistrationDescriptor.decode(permitted.encode()), permitted)
                    sizes = replace(row.sizes, static_row_bits=1 << (last + 1))
                    self.assert_rejected(lambda: replace(row, sizes=sizes).encode())

    # keep: (c) commented or string-literal decoys cannot replace a Rust limit owner
    def test_commented_or_string_constants_cannot_replace_the_rust_owner(self):
        decoy = "const MAX_LOG_IMAGE_WORDS: usize = 26;"
        comments = (f"// {decoy}\n", f"/* outer /* nested */ {decoy} */\n",
                    f'const DECOY: &str = "{decoy} // /*";\n',
                    f'const DECOY: &str = r###"{decoy} // /*"###;\n')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.copy_limit_sources(root)
            owner = root / "crates/binary-jolt-verifier/src/commitment.rs"
            original = owner.read_text()
            for comment in comments:
                with self.subTest(comment=comment):
                    owner.write_text(comment + original)
                    self.assertEqual(descriptor_limits.build_export(root)["limits"]["max_log_image_words"], 26)
                    unsupported = original.replace("MAX_LOG_IMAGE_WORDS: usize = 26;",
                                                   "MAX_LOG_IMAGE_WORDS: std::primitive::usize = 27;")
                    self.assertNotEqual(unsupported, original)
                    owner.write_text(comment + unsupported)
                    with self.assertRaises(descriptor_limits.LimitsExportError):
                        descriptor_limits.build_export(root)

    # keep: (c) the native Keccak batch floor does not restrict either partition
    def test_keccak_local_logs_include_singletons_and_ignore_native_floor(self):
        row = self.rows["fixture_32_committed"]
        records = row.record_domains
        index = next(i for i, record in enumerate(records) if record.component_slot == 4)
        self.assertEqual(records[index].present_log_rows, row.sizes.trace_bits | 1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.copy_limit_sources(root)
            for owner, constant in (
                ("crates/binary-jolt-arith/src/family/catalogue.rs", "KECCAK_MIN_RECORDS"),
                ("crates/binary-jolt-verifier/src/stages/link/binary/descriptor/keccak.rs", "MIN_RECORDS"),
            ):
                path = root / owner
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"const {constant}: usize = 10;")
            with patch.object(descriptor_limits, "ROOT", root):
                self.assertNotIn("min_keccak_records", descriptor_limits.build_export(root)["limits"])
                singleton = replace(records[index], present_log_rows=1,
                                    key_log_rows_max=0, max_real_records=1)
                changed = records[:index] + (singleton,) + records[index + 1:]
                row = replace(row, record_domains=changed)
                self.assertEqual(RegistrationDescriptor.decode(row.encode()), row)

    # keep: (e) every positive capacity up to the cap is legal and chunk roles require absence
    def test_interval_and_absence_are_independent(self):
        for name in ("fixture_2_committed", "scoped-eth-block_64_committed", "node_64_committed"):
            row = self.rows[name]
            record = replace(row.record_domains[0], present_log_rows=31, key_log_rows_max=4,
                             max_real_records=13)
            def with_record(**changes):
                return replace(row, record_domains=(replace(record, **changes),) + row.record_domains[1:])
            candidate = with_record()
            self.assertEqual(RegistrationDescriptor.decode(candidate.encode()), candidate)
            for bit in range(5):
                self.assert_rejected(lambda: with_record(present_log_rows=31 ^ (1 << bit)).encode(), "mask")
            mandatory = with_record(allow_absent=False)
            if name == "node_64_committed":
                self.assertEqual(RegistrationDescriptor.decode(mandatory.encode()), mandatory)
            else:
                self.assert_rejected(mandatory.encode, "range")

    # keep: (e) a zero resource owner admits only a zero cap
    def test_zero_resource_owner_allows_only_a_zero_cap(self):
        row = self.rows["scoped-eth-block_64_committed"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.copy_limit_sources(root)
            owner = root / "crates/binary-jolt-verifier/src/admission/bounds.rs"
            owner.write_text(re.sub(r"(const MAX_POINTER_READ_ENTRIES: u128 = )[^;]+;",
                                    r"\g<1>0;", owner.read_text()))
            (root / descriptor_limits.EXPORT_PATH).write_text(
                json.dumps(descriptor_limits.build_export(root)))
            with patch.object(descriptor_limits, "ROOT", root):
                self.assert_rejected(row.encode, "range")
                replace(row, caps=replace(row.caps, pointer_read_entries=0)).encode()

    # keep: (e) length and record count are bounded before records are decoded
    def test_length_and_record_count_are_bounded_before_decoding_records(self):
        self.assert_rejected(
            lambda: RegistrationDescriptor.decode(bytes(descriptor_codec.MAX_DESCRIPTOR_BYTES + 1)), "length")
        canonical = self.rows["fixture_1_committed"].encode()
        count_offset = self.records_offset(self.rows["fixture_1_committed"]) - 2
        over = (descriptor_codec.MAX_RECORD_DOMAINS + 1).to_bytes(2, "little")
        self.assert_rejected(lambda: RegistrationDescriptor.decode(canonical[:count_offset] + over), "count")

    # keep: (e) size masks and record domains outside their implementation bounds are rejected
    def test_backend_fixture_and_record_size_limits(self):
        row = self.rows["fixture_2_committed"]
        for field, value in (("ram_bits", 1 << 33), ("bytecode_bits", 1 << 29), ("image_bits", 1 << 27),
                             ("static_row_bits", 1 << 30), ("committed_row_bits", 1 << 33),
                             ("ram_bits", 1 << 4), ("trace_bits", 0)):
            self.assert_rejected(lambda: replace(row, sizes=replace(row.sizes, **{field: value})).encode())
        production = self.rows["scoped-eth-block_64_committed"]
        self.assert_rejected(lambda: replace(production, sizes=replace(production.sizes, bytecode_bits=1 << 29)).encode())
        record = row.record_domains[0]
        for field, value in (("present_log_rows", 0), ("max_real_records", 0), ("allow_absent", 1)):
            changed = (replace(record, **{field: value}),) + row.record_domains[1:]
            self.assert_rejected(lambda: replace(row, record_domains=changed).encode())
        keccak = self.rows["fixture_32_committed"]
        for present, key in ((1 << 8, 9), (1, 0)):
            changed = tuple(replace(record, present_log_rows=present, key_log_rows_max=key)
                            if record.component_slot == 4 else record for record in keccak.record_domains)
            self.assert_rejected(lambda: replace(keccak, record_domains=changed).encode())

    # keep: (e) the native policy admits six-bit multi-sheet rows and rejects values above its bounds
    def test_native_policy_preserves_six_bit_and_multi_sheet_native_rows(self):
        row = self.rows["fixture_1_committed"]
        self.assertEqual(row.native_policy.digit_width_max, 6)
        self.assertGreaterEqual(row.native_policy.native_sheets_max, 2)
        for field, value in (("digit_width_max", 7), ("digit_count_max", 13),
                             ("native_sheets_max", 3)):
            with self.subTest(field=field, value=value):
                self.assert_rejected(lambda: replace(
                    row, native_policy=replace(row.native_policy, **{field: value})).encode(), "range")

    # keep: (e) the native digit width bound follows the Rust feature limit
    def test_native_width_follows_the_existing_rust_feature_limit(self):
        relative, name = descriptor_codec.NATIVE_WIDTH_OWNER
        source = (descriptor_codec.ROOT / relative).read_text()
        self.assertEqual(descriptor_codec._rust_constant(name, source), 6)
        row = self.rows["fixture_1_committed"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for path in (EPOCH_OWNER, relative):
                destination = root / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((descriptor_codec.ROOT / path).read_bytes())
            tightened, count = re.subn(rf"(const {name}: usize = )6;", r"\g<1>5;", source)
            self.assertEqual(count, 1)
            (root / relative).write_text(tightened)
            with patch.object(descriptor_codec, "ROOT", root):
                self.assert_rejected(row.encode, "range")

    # keep: (e) native policy and resource caps reject values outside their bounds
    def test_native_policy_and_resource_caps_are_bounded(self):
        row = self.rows["fixture_2_committed"]
        for field, value in (("digit_width_max", 0), ("digit_width_max", 6),
                             ("digit_count_max", 0), ("digit_count_max", 13),
                             ("native_sheets_max", 0), ("native_sheets_max", 2)):
            self.assert_rejected(lambda: replace(row, native_policy=replace(row.native_policy, **{field: value})).encode())
        for field in row.caps.__dataclass_fields__:
            for value in (-1, getattr(row.caps, field) + 1, 1 << 128):
                self.assert_rejected(lambda: replace(row, caps=replace(row.caps, **{field: value})).encode())


if __name__ == "__main__":
    unittest.main()
