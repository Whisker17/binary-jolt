"""Bounded offline codec for staged registration descriptors.

Parsing checks the format epoch and each field's bounds. Catalogue membership is
owned by Rust (`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs`), and
`scripts/fixtures/registration_descriptor.json` holds frozen vectors of its rows.
Rust owns production admission by exact registration identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.binary_jolt_configuration_counts import CONFIGURATIONS
from scripts.binary_jolt_descriptor_limits import DescriptorLimits, STATEMENT_CAP_FIELDS, load_limits
from scripts.binary_jolt_format import format_epoch
from scripts.rust_tokens import rust_tokens
from scripts import binary_jolt_bitz_planner


SCHEMA_VERSION = 1
REGISTERED_SET = 5
SHA3_HASH_SUITE = 1
KECCAK_HASH_SUITE = 2
MAX_DESCRIPTOR_BYTES = 8192
DIGEST_DOMAIN = b"binary-jolt/registration-descriptor/v1\0"
INTEGER_COMPONENT = 3
KECCAK_COMPONENT = 4
ZICCLSM_COMPONENT = 5
GF128_COMPONENT = 6
ZBC_COMPONENT = 7
XBIGINT_MASK = 1 << 5
ADVISED_SCOPE = 2
SINGLE_ADVISED_SCOPE = 3
CONTINUATION_SCOPES = (0, ADVISED_SCOPE, SINGLE_ADVISED_SCOPE)
# MULMOD and INVMOD for each of the five Xbigint moduli, in flavour order.
BIGINT_CLASS_COUNT = 10
ROOT = Path(__file__).resolve().parents[1]
VECTOR_FIXTURE = ROOT / "scripts/fixtures/registration_descriptor.json"
NATIVE_WIDTH_OWNER = ("crates/binary-jolt-arith/src/layout.rs", "MAX_EXECUTION_CHUNK_BITS")


class DescriptorError(ValueError):
    """A malformed or unsupported descriptor, with a machine-readable category."""

    def __init__(self, code: str, field: str):
        self.code = code
        self.field = field
        super().__init__(f"{code}: {field}")


@lru_cache(maxsize=32)
def _rust_constant(name: str, source: str) -> int:
    try:
        tokens = rust_tokens(source)
        declarations = [index for index, token in enumerate(tokens[:-1])
                        if token.value == "const" and tokens[index + 1].value == name]
        if len(declarations) != 1:
            raise ValueError("ambiguous owner")
        start = next(index for index in range(declarations[0] + 2, len(tokens))
                     if tokens[index].value == "=") + 1
        end = next(index for index in range(start, len(tokens)) if tokens[index].value == ";")
        value = ast.literal_eval(source[tokens[start].start:tokens[end].start].strip())
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError("invalid constant")
        return value
    except (OSError, ValueError, SyntaxError, StopIteration, AttributeError) as error:
        raise DescriptorError("owner", "native execution width") from error


def _native_execution_width() -> int:
    relative, name = NATIVE_WIDTH_OWNER
    try:
        return _rust_constant(name, (ROOT / relative).read_text())
    except OSError as error:
        raise DescriptorError("owner", "native execution width") from error


def _m_record_classes():
    return range(len(binary_jolt_bitz_planner.M_CATALOG))


def _xbigint_record_classes():
    start = _m_record_classes().stop
    return range(start, start + BIGINT_CLASS_COUNT)


# (configuration flag, record slot, record classes). Xbigint and M share the
# integer record-key space.
RECORD_KEY_SPACES = (
    (1, INTEGER_COMPONENT, _m_record_classes),
    (2, ZICCLSM_COMPONENT, lambda: range(26 + 11)),
    (4, ZBC_COMPONENT, lambda: range(3)),
    (8, GF128_COMPONENT, lambda: range(3)),
    (16, KECCAK_COMPONENT, lambda: range(1)),
    (XBIGINT_MASK, INTEGER_COMPONENT, _xbigint_record_classes),
)
MAX_RECORD_DOMAINS = sum(len(classes()) for _, _, classes in RECORD_KEY_SPACES)


def _integer(value: int, minimum: int, maximum: int, field: str) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise DescriptorError("range", field)


def _span(minimum: int, maximum: int) -> int:
    return ((1 << (maximum + 1)) - 1) ^ ((1 << minimum) - 1)


def _mask(value: int, minimum: int, maximum: int, field: str) -> None:
    _integer(value, 1, (1 << 64) - 1, field)
    if minimum > maximum or value & ~_span(minimum, maximum):
        raise DescriptorError("mask", field)


def _record_keys(configuration: int) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((slot, class_id) for flag, slot, classes in RECORD_KEY_SPACES
                        if (configuration - 1) & flag for class_id in classes()))


def _configuration_limits(configuration: int, limits: DescriptorLimits) -> tuple[int, int]:
    mask = configuration - 1
    owner = CONFIGURATIONS[mask & ~XBIGINT_MASK]
    # Xbigint calls are ports and add no hidden register, so the owner floor holds.
    minimum_ram = owner.a_min
    return minimum_ram, min(owner.rust_b_max, limits.max_scheduled_log_rows - owner.sheets)


@dataclass(frozen=True)
class SizeMasks:
    trace_bits: int
    ram_bits: int
    bytecode_bits: int
    image_bits: int
    static_row_bits: int
    committed_row_bits: int

    def validate(self, configuration: int, limits: DescriptorLimits) -> None:
        min_ram, max_bytecode = _configuration_limits(configuration, limits)
        static_max = min(32, limits.max_scheduled_log_rows)
        for field, minimum, maximum in (
            ("trace_bits", 1, 31),
            ("ram_bits", min_ram, 32),
            ("bytecode_bits", 1, min(static_max - 1, max_bytecode)),
            ("image_bits", 2, min(limits.max_log_image_words, 32)),
            ("static_row_bits", 2, static_max),
            ("committed_row_bits", 1, 32),
        ):
            _mask(getattr(self, field), minimum, maximum, field)


@dataclass(frozen=True)
class RecordDomain:
    component_slot: int
    class_id: int
    present_log_rows: int
    key_log_rows_max: int
    max_real_records: int
    allow_absent: bool

    def validate(self, max_log_rows: int, chunk_roles: bool) -> None:
        _integer(self.component_slot, 0, 7, "component_slot")
        _integer(self.class_id, 0, (1 << 16) - 1, "class_id")
        _integer(self.key_log_rows_max, 0, max_log_rows, "key_log_rows_max")
        _integer(self.present_log_rows, 1, (1 << 64) - 1, "present_log_rows")
        if self.present_log_rows != _span(0, self.key_log_rows_max):
            raise DescriptorError("mask", "present_log_rows")
        _integer(self.max_real_records, 1, 1 << self.key_log_rows_max, "max_real_records")
        if type(self.allow_absent) is not bool:
            raise DescriptorError("boolean", "allow_absent")
        if chunk_roles and not self.allow_absent:
            raise DescriptorError("range", "allow_absent")


@dataclass(frozen=True)
class NativePolicy:
    digit_width_max: int
    digit_count_max: int
    native_sheets_max: int

    def validate(self, configuration: int, sizes: SizeMasks) -> None:
        integer = bool((configuration - 1) & 1)
        _integer(self.digit_width_max, 1, 5 if integer else _native_execution_width(), "digit_width_max")
        _integer(self.digit_count_max, 1, 12, "digit_count_max")
        if integer:
            sheets_max = 1
        else:
            committed_max = sizes.committed_row_bits.bit_length() - 1
            trace_min = (sizes.trace_bits & -sizes.trace_bits).bit_length() - 1
            if committed_max < trace_min:
                raise DescriptorError("range", "native_sheets_max")
            sheets_max = 1 << (committed_max - trace_min)
        _integer(self.native_sheets_max, 1, sheets_max, "native_sheets_max")
        if self.native_sheets_max & (self.native_sheets_max - 1):
            raise DescriptorError("range", "native_sheets_max")


@dataclass(frozen=True)
class ResourceCaps:
    tiles: int
    expanded_coefficients: int
    pointer_read_entries: int

    def validate(self, limits: DescriptorLimits) -> None:
        for field, maximum in (("tiles", limits.max_compilation_tiles),
                               ("expanded_coefficients", limits.max_compilation_coefficient_entries),
                               ("pointer_read_entries", limits.max_pointer_read_entries)):
            _integer(getattr(self, field), 0, maximum, field)


@dataclass(frozen=True)
class StatementCaps:
    chunk_count_max: int
    advice_bytes_max: int
    public_io_words_max: int
    snapshot_bits_max: int

    @classmethod
    def maximum(cls, limits: DescriptorLimits) -> StatementCaps:
        return cls(**{field: getattr(limits, field) for field in STATEMENT_CAP_FIELDS})

    def validate(self, limits: DescriptorLimits) -> None:
        for field in STATEMENT_CAP_FIELDS:
            _integer(getattr(self, field), int(field == "chunk_count_max"), getattr(limits, field), field)


@dataclass(frozen=True)
class RegistrationDescriptor:
    schema_version: int
    format_epoch: int
    hash_suite: int
    commitment_backend: int
    parameter_set: int
    configuration: int
    program_modes: int
    sizes: SizeMasks
    record_domains: tuple[RecordDomain, ...]
    native_policy: NativePolicy
    caps: ResourceCaps
    statement_caps: StatementCaps
    continuation_scope: int

    def validate(self) -> None:
        _integer(self.schema_version, SCHEMA_VERSION, SCHEMA_VERSION, "schema_version")
        self._check_epoch(self.format_epoch)
        _integer(self.configuration, 1, len(CONFIGURATIONS) + XBIGINT_MASK, "configuration")
        _integer(self.program_modes, 1, 2, "program_modes")
        _integer(self.hash_suite, SHA3_HASH_SUITE, KECCAK_HASH_SUITE, "hash_suite")
        _integer(self.commitment_backend, 1, 1, "commitment_backend")
        _integer(self.parameter_set, 1, REGISTERED_SET, "parameter_set")
        if self.parameter_set not in (1, REGISTERED_SET):
            raise DescriptorError("range", "parameter_set")
        if len(self.record_domains) > MAX_RECORD_DOMAINS:
            raise DescriptorError("count", "record_domains")
        limits = load_limits()
        self.sizes.validate(self.configuration, limits)
        keys = tuple((record.component_slot, record.class_id) for record in self.record_domains)
        if any(left >= right for left, right in zip(keys, keys[1:])):
            raise DescriptorError("order", "record_domains")
        if keys != _record_keys(self.configuration):
            raise DescriptorError("catalogue", "record_domains")
        chunk_roles = self.continuation_scope == ADVISED_SCOPE or (
            self.continuation_scope == 0 and bool((self.configuration - 1) & (1 | XBIGINT_MASK))
        )
        for record in self.record_domains:
            record.validate(31 if record.component_slot == ZICCLSM_COMPONENT else 32, chunk_roles)
        self.native_policy.validate(self.configuration, self.sizes)
        self.caps.validate(limits)
        self.statement_caps.validate(limits)
        if type(self.continuation_scope) is not int or self.continuation_scope not in CONTINUATION_SCOPES:
            raise DescriptorError("range", "continuation_scope")
        if self.continuation_scope != 0:
            _integer(self.program_modes, 2, 2, "program_modes")

    def encode(self) -> bytes:
        self.validate()
        return self._encode_payload()

    def _encode_payload(self) -> bytes:
        output = bytearray()

        def put(value: int, width: int) -> None:
            if type(value) is not int:
                raise DescriptorError("type", "descriptor integer")
            output.extend(value.to_bytes(width, "little"))

        put(self.schema_version, 2)
        put(self.format_epoch, 4)
        for value in (self.hash_suite, self.commitment_backend, self.parameter_set):
            put(value, 2)
        put(self.configuration, 8)
        put(self.program_modes, 1)
        for value in asdict(self.sizes).values():
            put(value, 8)
        put(len(self.record_domains), 2)
        for record in self.record_domains:
            for value, width in zip(asdict(record).values(), (1, 2, 8, 1, 8)):
                put(value, width)
            if type(record.allow_absent) is not bool:
                raise DescriptorError("boolean", "allow_absent")
            put(int(record.allow_absent), 1)
        put(self.native_policy.digit_width_max, 1)
        put(self.native_policy.digit_count_max, 1)
        put(self.native_policy.native_sheets_max, 8)
        for value in asdict(self.caps).values():
            put(value, 16)
        for value, width in zip(asdict(self.statement_caps).values(), (4, 8, 4, 1)):
            put(value, width)
        put(self.continuation_scope, 1)
        if len(output) > MAX_DESCRIPTOR_BYTES:
            raise DescriptorError("length", "descriptor")
        return bytes(output)

    def digest(self) -> bytes:
        return _digest(self.encode())

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["record_domains"] = list(result["record_domains"])
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RegistrationDescriptor:
        if not isinstance(value, dict):
            raise DescriptorError("json", "descriptor")
        cls._check_epoch(value.get("format_epoch"))
        row = cls._from_fields(value)
        row.validate()
        return row

    @classmethod
    def _from_fields(cls, value: dict[str, Any]) -> RegistrationDescriptor:
        fields = dict(value)
        try:
            fields["sizes"] = SizeMasks(**fields["sizes"])
            fields["record_domains"] = tuple(RecordDomain(**record) for record in fields["record_domains"])
            fields["native_policy"] = NativePolicy(**fields["native_policy"])
            fields["caps"] = ResourceCaps(**fields["caps"])
            fields["statement_caps"] = StatementCaps(**fields["statement_caps"])
            return cls(**fields)
        except (KeyError, TypeError) as error:
            raise DescriptorError("json", "descriptor") from error

    @classmethod
    def decode(cls, data: bytes) -> RegistrationDescriptor:
        """Parse a canonical descriptor for inventory inspection."""
        return cls._decode(data, None)

    @classmethod
    def decode_for_suite(cls, data: bytes, *, expected_suite: int) -> RegistrationDescriptor:
        """Import a canonical descriptor for the caller's digest suite."""
        _integer(expected_suite, SHA3_HASH_SUITE, KECCAK_HASH_SUITE, "expected_suite")
        return cls._decode(data, expected_suite)

    @staticmethod
    def _check_epoch(epoch):
        if type(epoch) is not int or epoch != format_epoch(ROOT):
            raise DescriptorError("wrong-epoch", "format_epoch")

    @classmethod
    def _decode(cls, data, expected_suite):
        reader = _Reader(data)
        schema_version = reader.read(2)
        oversized = len(data) > MAX_DESCRIPTOR_BYTES
        if oversized and schema_version != SCHEMA_VERSION:
            raise DescriptorError("length", "descriptor")
        _integer(schema_version, SCHEMA_VERSION, SCHEMA_VERSION, "schema_version")
        epoch = reader.read(4)
        cls._check_epoch(epoch)
        if oversized:
            raise DescriptorError("length", "descriptor")
        hash_suite = reader.read(2)
        if expected_suite is not None and hash_suite != expected_suite:
            raise DescriptorError("suite-mismatch", "hash_suite")
        backend = reader.read(2)
        parameter_set = reader.read(2)
        configuration = reader.read(8)
        modes = reader.read(1)
        sizes = SizeMasks(*(reader.read(8) for _ in range(6)))
        count = reader.read(2)
        if count > MAX_RECORD_DOMAINS:
            raise DescriptorError("count", "record_domains")
        records = tuple(RecordDomain(reader.read(1), reader.read(2), reader.read(8),
                                     reader.read(1), reader.read(8), reader.boolean())
                        for _ in range(count))
        policy = NativePolicy(reader.read(1), reader.read(1), reader.read(8))
        caps = ResourceCaps(*(reader.read(16) for _ in range(3)))
        statement_caps = StatementCaps(*(reader.read(width) for width in (4, 8, 4, 1)))
        scope = reader.read(1)
        if scope not in CONTINUATION_SCOPES:
            raise DescriptorError("range", "continuation_scope")
        if reader.position != len(data):
            raise DescriptorError("trailing", "descriptor")
        result = cls(schema_version, epoch, hash_suite, backend, parameter_set,
                     configuration, modes, sizes, records, policy, caps, statement_caps, scope)
        result.validate()
        return result


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def read_bytes(self, width: int) -> bytes:
        end = self.position + width
        if end > len(self.data):
            raise DescriptorError("truncated", "descriptor")
        value = self.data[self.position:end]
        self.position = end
        return value

    def read(self, width: int) -> int:
        return int.from_bytes(self.read_bytes(width), "little")

    def boolean(self) -> bool:
        value = self.read(1)
        if value not in (0, 1):
            raise DescriptorError("boolean", "descriptor")
        return bool(value)


def _digest(canonical: bytes) -> bytes:
    return hashlib.sha3_256(DIGEST_DOMAIN + len(canonical).to_bytes(4, "little") + canonical).digest()


def write_scoped_eth_vectors(output: Path) -> None:
    inventory = json.loads(VECTOR_FIXTURE.read_text())
    vectors = {
        vector["name"]: vector
        for vector in inventory["vectors"]
        if vector["descriptor"].get("continuation_scope") != 1
    }
    epoch = format_epoch(ROOT)
    limits = load_limits()

    def resize(record: RecordDomain, cap: int) -> RecordDomain:
        maximum = (cap - 1).bit_length()
        return replace(record, present_log_rows=_span(0, maximum),
                       key_log_rows_max=maximum, max_real_records=cap)

    for vector in vectors.values():
        descriptor = vector["descriptor"]
        descriptor["schema_version"] = SCHEMA_VERSION
        descriptor["format_epoch"] = epoch
        descriptor["parameter_set"] = REGISTERED_SET
        row = RegistrationDescriptor._from_fields(descriptor)
        advised = vector["name"].startswith("continuation-advice-benchmark_")
        trace_max = row.sizes.trace_bits.bit_length() - 1
        domains = {(r.component_slot, r.class_id): r for r in row.record_domains}
        records = []
        for slot, class_id in _record_keys(row.configuration):
            # Instruction classes within a public-tile family share the same capacity policy.
            key = (slot, 0 if slot in (ZICCLSM_COMPONENT, GF128_COMPONENT, ZBC_COMPONENT) else class_id)
            record = replace(domains[key], class_id=class_id)
            records.append(resize(record, 1 << trace_max if advised else record.max_real_records))
        vector["descriptor"] = replace(row, record_domains=tuple(records)).to_dict()

    profile = RegistrationDescriptor.from_dict(vectors["scoped-eth-block_64_committed"]["descriptor"])
    trace_max = 26
    records = tuple(resize(record, 1 << trace_max) for record in profile.record_domains)
    caps = StatementCaps.maximum(limits)
    for role, ram_max, image_max, scope in (
        ("block", 28, 26, ADVISED_SCOPE),
        ("node", 24, 22, SINGLE_ADVISED_SCOPE),
    ):
        sizes = replace(
            profile.sizes,
            trace_bits=_span(1, trace_max),
            ram_bits=_span(5, ram_max),
            image_bits=_span(2, image_max),
            committed_row_bits=_span(1, trace_max + 1),
        )
        row = replace(
            profile, sizes=sizes, record_domains=records,
            continuation_scope=scope,
            statement_caps=caps if role == "block" else replace(caps, chunk_count_max=1, advice_bytes_max=8 << 20),
        )
        name = "scoped-eth-block_64_committed" if role == "block" else "node_64_committed"
        vectors.setdefault(name, {"name": name})["descriptor"] = row.to_dict()
        if role == "block":
            name += "_keccak"
            keccak_row = replace(row, hash_suite=KECCAK_HASH_SUITE)
            vectors.setdefault(name, {"name": name})["descriptor"] = keccak_row.to_dict()
    for vector in vectors.values():
        canonical = RegistrationDescriptor.from_dict(vector["descriptor"]).encode()
        vector["canonical_hex"] = canonical.hex()
        vector["digest_hex"] = _digest(canonical).hex()
    inventory["vectors"] = list(vectors.values())
    lines = json.dumps(inventory, indent=2).splitlines()
    for vector in inventory["vectors"]:
        expanded = json.dumps(vector["descriptor"], indent=2).splitlines()
        start = lines.index('      "descriptor": ' + expanded[0])
        compact = json.dumps(vector["descriptor"], separators=(",", ":"))
        lines[start:start + len(expanded)] = ['      "descriptor": ' + compact + ","]
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-scoped-eth-vectors", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=VECTOR_FIXTURE)
    args = parser.parse_args()
    write_scoped_eth_vectors(args.output)
