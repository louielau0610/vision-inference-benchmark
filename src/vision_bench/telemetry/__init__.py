"""Optional low-overhead read-only GPU and host telemetry infrastructure."""

from vision_bench.telemetry.backends import (
    MockTelemetryBackend,
    NvidiaSmiTelemetryBackend,
    NVMLTelemetryBackend,
    TelemetryBackend,
    create_telemetry_backend,
    decode_clock_event_reasons,
)
from vision_bench.telemetry.collector import (
    TelemetryCollector,
    audit_telemetry_completeness,
    audit_trial_telemetry_alignment,
    slice_telemetry_window,
)
from vision_bench.telemetry.overhead import measure_telemetry_overhead
from vision_bench.telemetry.schema import (
    TELEMETRY_RESOLUTION_DISCLAIMER,
    TELEMETRY_WINDOW_BOUNDARY,
    FieldSupportStatus,
    TelemetryCompletenessAudit,
    TelemetryOverheadReport,
    TelemetrySample,
    TelemetrySessionSummary,
    TelemetryWindowSummary,
)

__all__ = [
    "TELEMETRY_RESOLUTION_DISCLAIMER",
    "TELEMETRY_WINDOW_BOUNDARY",
    "FieldSupportStatus",
    "MockTelemetryBackend",
    "NVMLTelemetryBackend",
    "NvidiaSmiTelemetryBackend",
    "TelemetryBackend",
    "TelemetryCollector",
    "TelemetryCompletenessAudit",
    "TelemetryOverheadReport",
    "TelemetrySample",
    "TelemetrySessionSummary",
    "TelemetryWindowSummary",
    "audit_telemetry_completeness",
    "audit_trial_telemetry_alignment",
    "create_telemetry_backend",
    "decode_clock_event_reasons",
    "measure_telemetry_overhead",
    "slice_telemetry_window",
]
