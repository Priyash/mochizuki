"""The `colab` command (google-colab-cli), signed in with Application Default Credentials, and
redacting what it prints before it reaches a log."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from .config import SESSION_PREFIX


class ColabCLI:
    """The `colab` command (google-colab-cli), signed in with Application Default Credentials."""

    def __init__(self, exe: str = "colab", auth: str | None = None):
        self.exe = exe
        self.auth = auth if auth is not None else os.environ.get("COLAB_AUTH", "adc")

    def _cmd(self, args: list[str]) -> list[str]:
        return [self.exe, *(["--auth", self.auth] if self.auth else []), *args]

    def run(self, args: list[str], timeout: float | None = 600) -> tuple[int, str]:
        try:
            r = subprocess.run(self._cmd(args), capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return 124, f"timed out after {timeout} s: {out[-500:]}"
        return r.returncode, (r.stdout or "") + (r.stderr or "")

    def stream(self, args: list[str], deadline: float, on_line=None) -> tuple[int, str]:
        """Run a long command, echoing its output; kill it at `deadline` (unix time)."""
        p = subprocess.Popen(self._cmd(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail: list[str] = []
        killer = threading.Timer(max(1.0, deadline - time.time()), p.kill)
        killer.start()
        assert p.stdout is not None
        try:
            for line in p.stdout:
                line = line.rstrip()
                print(line, flush=True)
                tail = (tail + [line])[-60:]
                if on_line:
                    on_line(line)
            code = p.wait()
        finally:
            killer.cancel()
        return code, "\n".join(tail)

    def balance(self) -> float | None:
        code, out = self.run(["usage"], timeout=120)
        m = re.search(r"Current balance:\s*([\d.]+)", out)
        return float(m.group(1)) if code == 0 and m else None

    def rate(self) -> float | None:
        """The units an hour Colab bills the account's VMs at now ("Usage rate: 0.08/hr"), None if unknown."""
        code, out = self.run(["usage"], timeout=120)
        m = re.search(r"Usage rate:\s*([\d.]+)", out)
        return float(m.group(1)) if code == 0 and m else None

    def sessions(self) -> list[str]:
        code, out = self.run(["sessions"], timeout=120)
        return re.findall(rf"\b({re.escape(SESSION_PREFIX)}[\w-]+)", out) if code == 0 else []

    # Runs in the runner's own Python (the CLI's package is installed there) with the CLI's client, signed in the
    # same way: the CLI's `sessions` shows only what its local state knows, and a runner has no local state.
    _PY = (
        "import json,sys\n"
        "from colab_cli.auth import AuthProvider, get_credentials\n"
        "from colab_cli.client import Client, Prod\n"
        "c = Client(Prod(), get_credentials(None, provider=AuthProvider.ADC))\n"
        "if sys.argv[1] == 'list':\n"
        "    print(json.dumps([{'endpoint': a.endpoint, 'accelerator': str(a.accelerator.value),\n"
        "                       'shape': 'hm' if a.machine_shape.name == 'HIGH_RAM' else 'std'}\n"
        "                      for a in c.list_assignments()]))\n"
        "elif sys.argv[1] == 'adopt':\n"
        "    from colab_cli.state import SessionState, StateStore\n"
        "    for a in c.list_assignments():\n"
        "        if a.endpoint == sys.argv[3]:\n"
        "            p = a.runtime_proxy_info\n"
        "            StateStore().add(SessionState(name=sys.argv[2], token=p.token, url=p.url, endpoint=a.endpoint,\n"
        "                                          token_expires_at=p.expires_at(), variant='GPU',\n"
        "                                          accelerator=str(a.accelerator.value),\n"
        "                                          machine_shape=a.machine_shape.name))\n"
        "            print('adopted'); break\n"
        "    else:\n"
        "        sys.exit(3)\n"
        "else:\n"
        "    c.unassign(sys.argv[2]); print('unassigned')\n"
    )

    def assignments(self) -> list[dict] | None:
        """Every VM assigned to the account on Colab's side (local CLI state does not survive a runner): its
        endpoint, accelerator ("NONE" for a CPU VM) and shape ("hm" for the high-RAM one, else "std")."""
        try:
            r = subprocess.run([sys.executable, "-c", self._PY, "list"], capture_output=True, text=True, timeout=120)
            return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
        except Exception:  # noqa: BLE001
            return None

    def unassign(self, endpoint: str) -> bool:
        try:
            r = subprocess.run([sys.executable, "-c", self._PY, "unassign", endpoint],
                               capture_output=True, text=True, timeout=120)
            return r.returncode == 0
        except Exception:  # noqa: BLE001
            return False

    SESSIONS = "~/.config/colab-cli/sessions.json"

    def endpoint(self, session: str) -> str | None:
        """The endpoint of the VM the CLI opened as `session` (its session file keeps it with the VM's token,
        which is never read here), or None: the VMs nobody asked for are told apart from this one by it."""
        try:
            data = json.loads(Path(self.SESSIONS).expanduser().read_text(encoding="utf-8"))
            return str(data[session]["endpoint"]) or None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def adopt(self, session: str, endpoint: str) -> bool:
        """Open `session` on a VM Colab assigned after its request gave up, as if `colab new` had returned it: the
        assignment lists the VM's proxy address and token, so the CLI's local state can be written for it, and
        upload, exec, download and stop work on it by the session's name."""
        try:
            r = subprocess.run([sys.executable, "-c", self._PY, "adopt", session, endpoint],
                               capture_output=True, text=True, timeout=120)
            return r.returncode == 0
        except Exception:  # noqa: BLE001
            return False

    # The CLI keeps a debug log of every call, with its tokens, auth headers and cookies masked by its own
    # formatter. The `new` command prints a stock line for any 502, 503 or 504 (including a hint about accepting
    # the Colab Terms, which only a first-time account needs) and drops what Colab really answered; the log keeps it.
    LOG = "~/.config/colab-cli/colab.log"

    def _log_path(self) -> Path:
        return Path(self.LOG).expanduser()

    def log_mark(self) -> int:
        """Where the CLI's log ends now, to read what a command wrote after it (answers_since)."""
        try:
            return self._log_path().stat().st_size
        except OSError:
            return 0

    def answers_since(self, mark: int, limit: int = 3) -> list[str]:
        """What Colab answered to the assignment requests made since `mark`, as short lines ("503 Service
        Unavailable x4: <what its body said>"), a repeated answer once with its count. Only answers that are
        errors; only their status and body, never a request's headers; each cut short and redacted, as the
        action logs are public."""
        try:
            with open(self._log_path(), "rb") as f:
                f.seek(mark)
                text = f.read(2_000_000).decode("utf-8", "replace")
        except OSError:
            return []
        return _errors_in(text)[-limit:]


_RECORD = re.compile(r"(?m)^(?=\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d[,.]\d+ - )")
_MESSAGE = re.compile(r"\A\S+ \S+ - [^\n]*? - [A-Z]+ - (.*)\Z", re.S)


def _errors_in(log: str) -> list[str]:
    """The failed assignment requests in a stretch of the CLI's debug log (see ColabCLI.answers_since)."""
    found: list[list] = []                           # [status and reason, what the body said, times in a row]
    asked: str | None = None                         # the path of the request being read
    pending: str | None = None                       # the status and reason of an error awaiting its body

    def done(body: str = "") -> None:
        nonlocal pending
        if pending:
            said = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", body)).strip()
            said = re.sub(r"\b[\w-]{32,}\b", "...", said)          # an opaque id or token is never worth printing
            if found and found[-1][:2] == [pending, said]:
                found[-1][2] += 1
            else:
                found.append([pending, said, 1])
        pending = None

    for rec in _RECORD.split(log):
        m = _MESSAGE.match(rec.rstrip("\n"))
        if not m:
            continue
        msg = m.group(1)
        if msg.startswith("Request: "):
            done()
            r = re.match(r"Request: \w+ (\S+)", msg)
            asked = urlparse(r.group(1)).path if r else None
        elif msg.startswith("Response: ") and asked:
            done()
            r = re.match(r"Response: (\d{3})\s*(.*)", msg, re.S)
            if r and int(r.group(1)) >= 400 and asked.endswith("/assign"):
                pending = f"{r.group(1)} {r.group(2).strip()[:60]}".strip()
        elif msg.startswith("Response Body: "):
            done(msg[len("Response Body: "):])
    done()
    return [_redact(f"{head}{f' x{n}' if n > 1 else ''}" + (f": {said[:160]}" if said else ""))
            for head, said, n in found]


def _redact(text: str) -> str:
    """Action logs are public: never print the Google account's address."""
    return re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<account>", text or "")
