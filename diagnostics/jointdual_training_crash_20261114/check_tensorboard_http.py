"""Temporary localhost server checks; always stop the server process group."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]


def check(label, logdir, fast):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    result = dict(label=label, logdir=str(logdir), load_fast=fast)
    with (HERE / (label + "_server.log")).open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "tensorboard.main", "--logdir", str(logdir),
             "--host", "127.0.0.1", "--port", str(port), "--load_fast=" + fast,
             "--reload_interval=0"], stdout=log, stderr=log, start_new_session=True,
        )
        try:
            base = "http://127.0.0.1:" + str(port)
            tags = {}
            for _ in range(40):
                if process.poll() is not None:
                    raise RuntimeError("TensorBoard exited: " + str(process.returncode))
                try:
                    with opener.open(base + "/data/plugin/scalars/tags", timeout=2) as response:
                        tags = json.load(response)
                    if len(tags) == 8:
                        break
                except OSError:
                    pass
                time.sleep(.5)
            # The run names appear before an asynchronous initial load finishes.
            for _ in range(40):
                result["runs"] = {}
                complete = True
                for run in tags:
                    query = urllib.parse.urlencode(dict(run=run, tag="train/loss"))
                    with opener.open(base + "/data/plugin/scalars/scalars?" + query, timeout=5) as response:
                        values = json.load(response)
                        step = max(v[1] for v in values)
                        result["runs"][run] = dict(status=response.status, samples=len(values), max_step=step)
                        expected = 77900 if "/t1_tau_r/" in run else 264900 if "/c_tau_r/" in run else 300000
                        complete = complete and step >= expected
                if complete:
                    break
                time.sleep(.5)
            assert len(result["runs"]) == 8, result
            assert complete, result
            result["ok"] = True
        except Exception as error:
            result.update(ok=False, error=repr(error))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    checks = [check("original_fast", REPOSITORY / "data_trained_models/jointdual_route_b_ablations", "true"),
              check("clean_python", HERE / "tensorboard_clean", "false")]
    (HERE / "http_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
