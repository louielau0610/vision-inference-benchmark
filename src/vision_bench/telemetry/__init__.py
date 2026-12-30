"""Optional low-overhead read-only GPU and host telemetry infrastructure."""

from vision_bench.telemetry.backends import (
    MockTelemetryBackend,
    NvidiaSmiTelemetryBackend,
    NVMLTelemetryBackend,
    TelemetryBackend,
    create_telemetry_backend,
    decode_clock_event_reasons,
)
from vision_bench.telemetry.collector import TelemetryCollector
from vision_bench.telemetry.overhead import measure_telemetry_overhead
from vision_bench.telemetry.schema import (
    TELEMETRY_RESOLUTION_DISCLAIMER,
    FieldSupportStatus,
    TelemetryOverheadReport,
    TelemetrySample,
    TelemetrySessionSummary,
    TelemetryWindowSummary,
)

__all__ = [
    "TELEMETRY_RESOLUTION_DISCLAIMER",
    "FieldSupportStatus",
    "MockTelemetryBackend",
    "NVMLTelemetryBackend",
    "NvidiaSmiTelemetryBackend",
    "TelemetryBackend",
    "TelemetryCollector",
    "TelemetryOverheadReport",
    "TelemetrySample",
    "TelemetrySessionSummary",
    "TelemetryWindowSummary",
    "create_telemetry_backend",
    "decode_clock_event_reasons",
    "measure_telemetry_overhead",
]
