"""JSON-lines external agent, with strict action validation and bounded I/O."""
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import math
import subprocess

from splendor_zero import _engine
from splendor_zero.engine import OBS_SIZE, ACTION_COUNT


class PluginError(RuntimeError):
    pass


class Plugin:
    """A trusted local subprocess per side; stderr inherited, no shell."""
    def __init__(self, command, timeout=120):
        if not command or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("plugin needs a command and positive finite timeout")
        self.command = list(command)
        self.timeout = timeout
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True,
                                        encoding="utf-8", bufsize=1)
        self.io = ThreadPoolExecutor(max_workers=1)
        self.closed = False
        try:
            info = self._request(dict(op="init", protocol=1, obs_size=OBS_SIZE, action_count=ACTION_COUNT,
                                      cards=[(tier, bonus, points, list(cost)) for tier, bonus, points, cost in _engine.cards()],
                                      nobles=[(points, list(req)) for points, req in _engine.nobles()]))
            if (info.get("ok") is not True or not isinstance(info.get("name"), str)
                    or not info["name"].strip() or not isinstance(info.get("config"), dict)):
                raise PluginError(f"invalid plugin init response: {info!r}")
            self.info = info
        except BaseException:
            self._terminate()
            raise

    def _exchange(self, message, reply):
        self.process.stdin.write(json.dumps(message, allow_nan=False) + "\n")
        self.process.stdin.flush()
        if not reply:
            self.process.stdin.close()
            return
        line = self.process.stdout.readline()
        if not line:
            raise PluginError("plugin closed stdout before replying")
        result = json.loads(line)
        if not isinstance(result, dict):
            raise PluginError("plugin reply must be a JSON object")
        json.dumps(result, allow_nan=False)
        if "error" in result:
            raise PluginError(str(result["error"]))
        return result

    def _request(self, message, reply=True):
        if self.closed:
            raise PluginError("plugin is closed")
        try:
            if self.process.poll() is not None:
                raise PluginError(f"plugin exited with code {self.process.returncode}")
            result = self.io.submit(self._exchange, message, reply).result(timeout=self.timeout)
            if reply and self.process.poll() is not None:
                raise PluginError(f"plugin exited with code {self.process.returncode}")
            return result
        except TimeoutError as exc:
            self._terminate()
            raise PluginError(f"plugin {message['op']} timed out after {self.timeout:g}s") from exc
        except (OSError, ValueError, PluginError) as exc:
            self._terminate()
            raise PluginError(f"plugin {message['op']} failed: {exc}") from exc
        except BaseException:
            self._terminate()
            raise

    def _ack(self, **message):
        response = self._request(message)
        if response.get("ok") is not True:
            self._terminate()
            raise PluginError(f"plugin {message['op']} did not acknowledge")

    def game_start(self, game_index, seed, seat):
        self._ack(op="game_start", game_index=game_index, seed=seed, seat=seat)

    def game_end(self, result):
        self._ack(op="game_end", outcome=result["outcome"], scores=result["scores"])

    def choose(self, decision, rng):
        response = self._request(dict(op="act",
            obs_b64=base64.b64encode(decision.obs.tobytes()).decode("ascii"),
            mask_b64=base64.b64encode(decision.mask.tobytes()).decode("ascii"),
            rng_seed=int(rng.integers(0, 2**64, dtype="uint64"))))
        action = response.get("action")
        if (type(action) is not int or not 0 <= action < ACTION_COUNT
                or decision.mask[action] != 1):
            self._terminate()
            raise PluginError(f"plugin returned illegal action {action!r}")
        if "meta" in response and not isinstance(response["meta"], dict):
            self._terminate()
            raise PluginError("plugin meta must be an object")
        self.last_meta = response.get("meta")
        return action

    def _terminate(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.io.shutdown(wait=True, cancel_futures=True)
        self.process.stdin.close()
        self.process.stdout.close()

    def close(self):
        if self.closed:
            return
        try:
            self._request(dict(op="close"), reply=False)
            try:
                code = self.process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired as exc:
                raise PluginError("plugin close timed out") from exc
            if code:
                raise PluginError(f"plugin exited with code {code} on close")
        finally:
            self._terminate()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        else:
            self._terminate()
