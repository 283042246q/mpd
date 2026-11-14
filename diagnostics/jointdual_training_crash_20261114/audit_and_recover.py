"""Read-only audit of originals; export CRC-checked TensorBoard copies."""
import json
import math
import struct
from datetime import datetime
from pathlib import Path

import torch
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c

REPOSITORY = Path(__file__).resolve().parents[2]
SOURCE = REPOSITORY / "data_trained_models/jointdual_route_b_ablations"
OUTPUT = Path(__file__).resolve().parent


def timestamp(seconds):
    return datetime.fromtimestamp(seconds).isoformat(timespec="seconds")


def event_prefix(raw):
    offset, count, first_time, last_time, max_step = 0, 0, None, None, 0
    reason = "clean EOF"
    while offset < len(raw):
        if len(raw) - offset < 12:
            reason = "truncated header"
            break
        header = raw[offset:offset + 8]
        length = struct.unpack("<Q", header)[0]
        if masked_crc32c(header) != struct.unpack("<I", raw[offset + 8:offset + 12])[0]:
            reason = "header CRC mismatch"
            break
        end = offset + 16 + length
        if end > len(raw):
            reason = "truncated record"
            break
        payload = raw[offset + 12:offset + 12 + length]
        if masked_crc32c(payload) != struct.unpack("<I", raw[offset + 12 + length:end])[0]:
            reason = "data CRC mismatch"
            break
        event = Event.FromString(payload)
        first_time = event.wall_time if first_time is None else first_time
        last_time = event.wall_time
        max_step = max(max_step, event.step)
        count += 1
        offset = end
    return offset, dict(
        records=count, valid_bytes=offset, discarded_bytes=len(raw) - offset,
        discarded_tail_all_zero=not any(raw[offset:]), status=reason,
        first_time=timestamp(first_time) if first_time else None,
        last_time=timestamp(last_time) if last_time else None, max_step=max_step,
    )


def audit_run(directory):
    config = json.loads((directory / "config.json").read_text())
    result = dict(run=str(directory.relative_to(SOURCE)), model=config["model"],
                  resume_history=config.get("resume_history", []))
    for name in ("metrics.jsonl", "train.log"):
        path = directory / name
        if not path.exists():
            continue
        raw = path.read_bytes()
        segments, bad_numbers, records, zero_lines = [], [], 0, 0
        for line in raw.splitlines():
            if b"\0" in line:
                zero_lines += 1
            # A resumed append can start immediately after an unwritten zero tail.
            line = line.strip(b"\0")
            try:
                value = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if "step" not in value:
                continue
            step = value["step"]
            if not segments or step <= segments[-1]["last_step"]:
                segments.append(dict(first_step=step, last_step=step, records=0))
            segments[-1]["last_step"] = step
            segments[-1]["records"] += 1
            records += 1
            if any(isinstance(value.get(key), float) and not math.isfinite(value[key])
                   for key in ("loss", "p", "z", "grad_norm")):
                bad_numbers.append(step)
        result[name] = dict(bytes=len(raw), zero_bytes=raw.count(b"\0"), zero_lines=zero_lines,
                            valid_records=records, segments=segments,
                            nonfinite_steps=bad_numbers, modified=timestamp(path.stat().st_mtime))
    path = directory / "last.pt"
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        result["checkpoint"] = dict(
            step=checkpoint["step"], modified=timestamp(path.stat().st_mtime), readable=True,
            model_and_ema_finite=all(torch.isfinite(tensor).all().item()
                                    for key in ("model_state_dict", "ema_model_state_dict")
                                    for tensor in checkpoint[key].values()),
            optimizer_finite=all(torch.isfinite(value).all().item()
                                 for state in checkpoint["optimizer_state_dict"]["state"].values()
                                 for value in state.values() if isinstance(value, torch.Tensor)),
        )
    except Exception as error:
        result["checkpoint"] = dict(readable=False, error=repr(error))
    return result


def main():
    audit = dict(source=str(SOURCE), runs=[], events=[])
    for directory in sorted(SOURCE.glob("terminal_*/*")):
        if (directory / "config.json").exists():
            audit["runs"].append(audit_run(directory))
    for path in sorted(SOURCE.rglob("events.out.tfevents.*")):
        raw = path.read_bytes()
        offset, metadata = event_prefix(raw)
        if not metadata["discarded_tail_all_zero"]:
            raise ValueError(f"Nonzero damaged tail needs manual review: {path}")
        target = OUTPUT / "tensorboard_clean" / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw[:offset])
        audit["events"].append(dict(source=str(path.relative_to(SOURCE)), **metadata))
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(dict(runs=len(audit["runs"]), events=len(audit["events"]),
                          damaged_events=sum(x["discarded_bytes"] > 0 for x in audit["events"]),
                          output=str(OUTPUT)), ensure_ascii=False))


if __name__ == "__main__":
    main()
