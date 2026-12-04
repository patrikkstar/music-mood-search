"""Метрики агента в существующем OpenTelemetry без записи содержимого диалога."""

from functools import lru_cache

from music_mood_search.telemetry import configure_telemetry


@lru_cache(maxsize=1)
def agent_instruments():
    _, meter = configure_telemetry()
    return {
        "runs": meter.create_counter("agent_runs", unit="1"),
        "duration": meter.create_histogram("agent_duration_seconds", unit="s"),
        "model_requests": meter.create_counter("agent_model_requests", unit="1"),
        "input_tokens": meter.create_counter("agent_input_tokens", unit="1"),
        "output_tokens": meter.create_counter("agent_output_tokens", unit="1"),
        "tools": meter.create_counter("agent_tool_calls", unit="1"),
        "tool_duration": meter.create_histogram(
            "agent_tool_duration_seconds", unit="s"
        ),
    }
