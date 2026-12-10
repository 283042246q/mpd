"""View live Warehouse event training metrics, including runs already in progress."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tensorboard.compat.proto.event_pb2 import Event, SessionLog
from torch.utils.tensorboard import SummaryWriter


class MetricTail:
    def __init__(self, output, logdir):
        self.path = output / "metrics.jsonl"
        self.logdir = logdir
        self.offset = 0
        self.file_id = None
        self.last_step = None
        self.writer = None

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def purge(self, step):
        # Keep restart markers and replacement metrics in arrival order.
        writer = self.writer.file_writer
        writer.add_event(Event(step=step, file_version="brain.Event:2"))
        writer.add_event(Event(step=step, session_log=SessionLog(status=SessionLog.START)))

    def update(self):
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return  # The other training stage may start later.
        with stream:
            stat = os.fstat(stream.fileno())
            file_id = (stat.st_dev, stat.st_ino)
            reset = self.file_id is not None and (self.file_id != file_id or stat.st_size < self.offset)
            if reset:
                if self.writer is not None:
                    self.purge(0)
                self.offset = 0
                self.last_step = None
            self.file_id = file_id
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break  # Keep the offset until the trainer finishes this record.
                record = json.loads(line)
                step = record.pop("step")
                if self.writer is None:
                    self.writer = SummaryWriter(str(self.logdir))
                elif self.last_step is not None and step <= self.last_step:
                    self.purge(step)
                for name, value in record.items():
                    tag = "validation/" + name[4:] if name.startswith("val_") else "train/" + name
                    self.writer.add_scalar(tag, value, step)
                self.last_step = step
                self.offset = stream.tell()
        if self.writer is not None:
            self.writer.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-output", type=Path, default=Path("logs/warehouse-event-static"))
    parser.add_argument("--jd-output", type=Path, default=Path("logs/warehouse-event-jd"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--logs-root", type=Path, help="discover all metrics.jsonl below this directory")
    selection.add_argument("--run", type=Path, action="append", help="select a training output directory; repeat to compare runs")
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    if args.logs_root is not None and not args.logs_root.is_dir():
        parser.error(f"logs root does not exist: {args.logs_root}")
    selected = (("static", args.static_output), ("jd", args.jd_output))
    if args.run:
        paths = list(dict.fromkeys(path.resolve() for path in args.run))
        common = Path(os.path.commonpath([path.parent for path in paths]))
        selected = [(str(path.relative_to(common)), path) for path in paths]
    with TemporaryDirectory(prefix="warehouse-event-tensorboard-") as tmp:
        runs = {} if args.logs_root is not None else {
            name: MetricTail(output, Path(tmp) / name) for name, output in selected
        }
        server = None
        try:
            server = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", tmp,
                                       "--host", "127.0.0.1", "--port", str(args.port)])
            while True:
                if args.logs_root is not None:
                    for metrics in sorted(args.logs_root.rglob("metrics.jsonl")):
                        output = metrics.parent
                        name = str(output.relative_to(args.logs_root))
                        if name not in runs:
                            runs[name] = MetricTail(output, Path(tmp) / name)
                for run in runs.values():
                    run.update()
                try:
                    return server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            return 0
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                server.wait()
            for run in runs.values():
                run.close()


if __name__ == "__main__":
    sys.exit(main())
