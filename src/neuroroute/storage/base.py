"""Storage protocols (docs/11). The sink protocol is defined in core so Context can hold it."""

from neuroroute.core.sink import NullSink, TelemetrySink

__all__ = ["NullSink", "TelemetrySink"]
