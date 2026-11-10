"""Summarize streaming JSONL evidence without loading an encoder or model.

Only elapsed wall time since client source.start establishes whether an edit
arrived before a WAV finished. captured_s alone is never evidence of low lag.
Viewer acknowledgements establish application, not pixel/semantic correctness.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def name(row):
    return row.get("event", row.get("eventName"))


def epoch(row):
    if finite(row.get("timeMs")):
        return row["timeMs"] / 1000
    stamp = row.get("timestamp")
    if isinstance(stamp, str):
        try:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return None


def distribution(values):
    values = [float(v) for v in values if finite(v)]
    return {"count": len(values), "mean_s": round(statistics.mean(values), 6) if values else None,
            "max_s": round(max(values), 6) if values else None}


def load_jsonl(path):
    if path is None:
        return [], []
    rows, errors = [], []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                rows.append(row)
            except (ValueError, json.JSONDecodeError):
                errors.append({"path": str(path), "line": line_number, "error": "invalid JSON object"})
    return rows, errors


def summarize(client, server, audio_duration=None):
    if audio_duration is not None and (not finite(audio_duration) or audio_duration <= 0):
        raise ValueError("audio duration must be a finite positive number")
    starts = [r for r in client if name(r) == "source.start"]
    start = starts[0] if len(starts) == 1 else None
    start_epoch = epoch(start) if start else None
    missing = []
    if start is None:
        missing.append("Exactly one client source.start is required for wall-time comparison.")
    if not any(name(r) == "source.end" for r in client):
        missing.append("Client source.end is absent; completion is unconfirmed.")
    if audio_duration is None:
        missing.append("Audio duration is unknown; pre-utterance-end claims are unavailable.")

    def payload(row):
        return row.get("result", {}) if isinstance(row.get("result"), dict) else row

    client_results = [r for r in client if name(r) == "model.result"]
    matched_ids = {payload(r).get("session_id") for r in client_results if payload(r).get("session_id")}
    server_ids = {r.get("session_id") for r in server if r.get("session_id")}
    compatible = len(matched_ids) <= 1 and (not matched_ids or matched_ids <= server_ids)
    if not compatible:
        missing.append("Client/server session IDs do not identify the same single take; viewer evidence rejected.")
        server_take = []
    elif matched_ids:
        server_take = [r for r in server if r.get("session_id") in matched_ids]
    elif len(server_ids) <= 1:
        server_take = server
    else:
        server_take = []
        missing.append("Multiple server takes without a client session ID; viewer evidence is ambiguous.")

    server_results = [r for r in server_take if name(r) == "model.result"]
    results = client_results or server_results
    if not results:
        missing.append("No model.result events: no inference outcome is evidenced.")
    requests = [r for r in client if name(r) == "model.request"] or [r for r in server_take if name(r) == "model.request"]

    def relative(row):
        if start is None:
            return None
        if row in client_results and finite(row.get("elapsed_s")) and finite(start.get("elapsed_s")):
            return row["elapsed_s"] - start["elapsed_s"]
        stamp = epoch(row)
        return stamp - start_epoch if stamp is not None and start_epoch is not None else None

    edit_rows = [r for r in results if payload(r).get("edits")]
    edit_times = [relative(r) for r in edit_rows]
    if edit_rows and any(t is None or t < 0 for t in edit_times):
        missing.append("Some edit timestamps cannot be placed after client source.start.")
    known_edit_times = [t for t in edit_times if t is not None and t >= 0]
    first_edit = min(known_edit_times) if known_edit_times else None
    pre_rows = None
    pre_operations = None
    if audio_duration is not None and start is not None and all(t is not None and t >= 0 for t in edit_times) and results:
        pre_rows = sum(t < audio_duration for t in edit_times)
        pre_operations = sum(len(payload(r)["edits"]) for r, t in zip(edit_rows, edit_times) if t < audio_duration)

    acks = [r for r in server_take if name(r) == "viewer.applied"]
    edit_acks = [r for r in acks if finite(r.get("edit_count")) and r["edit_count"] > 0]
    ack_times = []
    for row in edit_acks:
        stamp = row.get("shown_at_ms")
        if finite(stamp) and start_epoch is not None and stamp / 1000 >= start_epoch:
            ack_times.append(stamp / 1000 - start_epoch)
    if not edit_acks:
        missing.append("No viewer acknowledgement of an edit; rendering/application is unknown.")
    elif not ack_times:
        missing.append("Viewer edit acknowledgement has no usable wall timestamp; timing is unknown.")
    first_ack = min(ack_times) if ack_times else None
    geometry_acks = [row for row in acks if all(finite(row.get(key)) and row[key] > 0
                                             for key in ("rendered_frame", "visible_objects", "draw_calls"))]
    geometry_times = [(row["shown_at_ms"] / 1000 - start_epoch) for row in geometry_acks
                      if finite(row.get("shown_at_ms")) and start_epoch is not None
                      and row["shown_at_ms"] / 1000 >= start_epoch]
    first_geometry = min(geometry_times) if geometry_times else None
    warnings = [w for r in acks for w in (r.get("warnings") or [])]
    errors = [r for r in client + server_take if name(r) in ("model.error", "source.error", "viewer.error")]
    durations = [payload(r).get("seconds") for r in results]
    model_names = sorted({r["model"] for r in server_take if isinstance(r.get("model"), str)})
    encoder_names = sorted({r["model"] for r in starts if isinstance(r.get("model"), str)})
    if not model_names:
        missing.append("No server model identifier is available for this take.")
    source_names = sorted({r["source"] for r in client + server_take if isinstance(r.get("source"), str)})
    return {
        "schema_version": 1,
        "sources": source_names,
        "models": model_names,
        "encoder_models": encoder_names,
        "session_ids": sorted(matched_ids or {r.get("session_id") for r in server_take if r.get("session_id")}),
        "audio_duration_s": audio_duration,
        "counts": {"model_requests": len(requests), "model_results": len(results),
                   "wait_results": sum(not payload(r).get("edits") for r in results),
                   "edit_results": len(edit_rows), "edit_operations": sum(len(payload(r)["edits"]) for r in edit_rows),
                   "encoder_chunks": sum(name(r) == "encoder.chunk" for r in client),
                   "ctc_revisions": sum(name(r) == "ctc.revised_committed" for r in client),
                   "errors": len(errors), "viewer_acknowledgements": len(acks),
                   "renderer_geometry_acknowledgements": len(geometry_acks),
                   "render_warning_occurrences": len(warnings)},
        "timing": {"first_edit_wall_elapsed_s": round(first_edit, 6) if first_edit is not None else None,
                   "first_viewer_edit_ack_wall_elapsed_s": round(first_ack, 6) if first_ack is not None else None,
                   "first_rendered_geometry_wall_elapsed_s": round(first_geometry, 6) if first_geometry is not None else None,
                   "encoder": distribution(r.get("encode_s") for r in client if name(r) == "encoder.chunk"),
                   "model": distribution(durations),
                   "client_post_roundtrip": distribution(r.get("post_s") for r in client_results)},
        "streaming_evidence": {
            "pre_audio_end_edit_results": pre_rows,
            "pre_audio_end_edit_operations": pre_operations,
            "model_edit_before_audio_end": pre_rows > 0 if pre_rows is not None else None,
            "viewer_edit_ack_before_audio_end": first_ack < audio_duration if first_ack is not None and audio_duration is not None else None,
            "renderer_geometry_before_audio_end": first_geometry < audio_duration if first_geometry is not None and audio_duration is not None else None,
            "render_status": "geometry_submitted_to_three_renderer" if geometry_acks else "edit_application_acknowledged" if edit_acks else "unknown",
            "pixel_and_semantic_correctness": "unverified",
            "method": "Wall elapsed since client source.start; captured_s never establishes pre-end timing. Viewer uses shown_at_ms on the same local clock.",
        },
        "end_reasons": [r.get("reason") for r in client if name(r) == "source.end"],
        "error_events": [{k: r[k] for k in ("event", "eventName", "error", "message") if k in r} for r in errors],
        "render_warnings": list(dict.fromkeys(str(w) for w in warnings)),
        "missing_evidence": missing,
    }


def write_wandb_offline(report, directory):
    """Optional local aggregate logging only; never syncs or sends trace text."""
    import os
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_DISABLE_CODE"] = "true"
    os.environ["WANDB_DISABLE_GIT"] = "true"
    try:
        import wandb
    except ImportError as error:
        raise RuntimeError("wandb is not installed; omit --wandb-offline (no installation attempted)") from error
    Path(directory).mkdir(parents=True, exist_ok=True)
    metrics = {f"count/{k}": v for k, v in report["counts"].items()}
    for key, value in report["timing"].items():
        if finite(value):
            metrics[f"timing/{key}"] = value
        elif isinstance(value, dict):
            metrics.update({f"timing/{key}/{k}": v for k, v in value.items() if finite(v)})
    for key, value in report["streaming_evidence"].items():
        if finite(value) or isinstance(value, bool):
            metrics[f"streaming/{key}"] = value
    with wandb.init(project="trouvadour-local-traces", name="streaming-summary", mode="offline", dir=str(directory)) as run:
        run.log(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--audio-duration", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wandb-offline", action="store_true", help="optional local aggregate logging; no sync")
    args = parser.parse_args()
    client, client_errors = load_jsonl(args.client)
    server, server_errors = load_jsonl(args.server)
    report = summarize(client, server, args.audio_duration)
    report["trace_parse_errors"] = client_errors + server_errors
    if report["trace_parse_errors"]:
        report["missing_evidence"].append("Malformed trace lines were skipped; counts may be incomplete.")
    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded)
    if args.wandb_offline:
        write_wandb_offline(report, (args.out.parent if args.out else args.client.parent) / "wandb-offline")
    print(encoded, end="")


if __name__ == "__main__":
    main()
