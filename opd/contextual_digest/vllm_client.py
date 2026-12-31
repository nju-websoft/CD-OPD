"""Run vLLM outside the trainer's CUDA and distributed process group."""
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time


def physical_device(index):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(index)
    devices = [part.strip() for part in visible.split(",")]
    if index >= len(devices) or not devices[index] or devices[index] == "-1":
        raise ValueError(f"CUDA device {index} is not visible")
    return devices[index]


class VLLMClient:
    def __init__(self, model, tokenizer, gpu, runtime, *, max_model_len, max_num_seqs,
                 memory_fraction, enforce_eager, seed, eos):
        runtime = Path(runtime).resolve()
        runtime.mkdir(parents=True, exist_ok=True)
        address = f"/tmp/cd-opd-{os.getpid()}-{secrets.token_hex(8)}.sock"
        authkey = secrets.token_bytes(32)
        env = {k: v for k, v in os.environ.items()
               if k not in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR",
                            "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"}
               and not k.startswith(("TORCHELASTIC_", "NCCL_"))}
        env.update(CUDA_VISIBLE_DEVICES=physical_device(gpu), CD_OPD_AUTH=authkey.hex(),
                   VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                   TOKENIZERS_PARALLELISM="false", VLLM_USE_FLASHINFER_SAMPLER="0")
        config = dict(model=str(model), tokenizer=str(tokenizer), max_model_len=max_model_len,
                      max_num_seqs=max_num_seqs, memory_fraction=memory_fraction,
                      enforce_eager=enforce_eager, seed=seed, eos=sorted(eos))
        config_path = runtime / f"engine_gpu_{gpu}.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        self.log_path = runtime / f"engine_gpu_{gpu}.log"
        self.connection = None
        self.process = None
        try:
            with Listener(address, family="AF_UNIX", authkey=authkey) as listener:
                with self.log_path.open("ab") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "opd.contextual_digest.vllm_worker",
                         "--socket", address, "--config", str(config_path)],
                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                listener._listener._socket.settimeout(1)
                deadline = time.monotonic() + 120
                while self.connection is None:
                    try:
                        self.connection = listener.accept()
                    except TimeoutError:
                        if self.process.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(f"Inference worker failed to connect. See {self.log_path}")
            self._receive(1800)
        except BaseException:
            self._shutdown()
            raise

    def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        while not self.connection.poll(1):
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Inference worker stopped or timed out. See {self.log_path}")
        try:
            response = self.connection.recv()
        except (EOFError, ConnectionResetError) as error:
            raise RuntimeError(f"Inference worker disconnected. See {self.log_path}") from error
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Inference worker failed"))
        return response.get("result")

    def call(self, command, **kwargs):
        self.connection.send({"command": command, **kwargs})
        return self._receive(3600)

    def generate(self, requests):
        return self.call("generate", requests=requests) if requests else []

    def _shutdown(self):
        if self.connection is not None:
            self.connection.close()
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            except ProcessLookupError:
                self.process.wait()

    def close(self):
        try:
            if self.process.poll() is None:
                self.connection.send({"command": "close"})
                self._receive(10)
                self.process.wait(timeout=15)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            pass
        finally:
            self._shutdown()
