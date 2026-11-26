"""View live Warehouse event training metrics, including runs already in progress."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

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
                self.close()
                self.writer = SummaryWriter(str(self.logdir), purge_step=0)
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
                purge = self.last_step is not None and step <= self.last_step
                if purge or self.writer is None:
                    self.close()
                    self.writer = SummaryWriter(str(self.logdir), purge_step=step if purge else None)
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
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="warehouse-event-tensorboard-") as tmp:
        runs = [MetricTail(output, Path(tmp) / name) for name, output in
                (("static", args.static_output), ("jd", args.jd_output))]
        server = None
        try:
            for run in runs:
                run.update()
            server = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", tmp,
                                       "--host", "127.0.0.1", "--port", str(args.port)])
            while True:
                try:
                    return server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    for run in runs:
                        run.update()
        except KeyboardInterrupt:
            return 0
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                server.wait()
            for run in runs:
                run.close()


if __name__ == "__main__":
    sys.exit(main())
