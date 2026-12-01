"""A thin layer over Lightning AI's SDK (lightning_sdk, imported only when used): whose the keys are, the
teamspace the race uses and its credits, and one Studio (start it on a machine, run a command, move files,
stop it). The race and its tests talk to this, never to the SDK itself.

The keys come from the environment (GitHub secrets LIGHTNING_USER_ID and LIGHTNING_API_KEY); the SDK reads them
there. Nothing here prints them, or the account's e-mail."""
from __future__ import annotations

import os
from pathlib import Path

NAME = "lightning"
KEYS = ("LIGHTNING_USER_ID", "LIGHTNING_API_KEY")
RUNNING = ("Running", "Pending")          # a Studio in these bills credits (Pending: its machine is coming up)


def settings(p) -> dict:
    """The film's lightning.* settings (config.json)."""
    return dict(p.config.get(NAME) or {})


def configured() -> bool:
    """Both keys are in the environment."""
    return all(os.environ.get(k) for k in KEYS)


class Refused(RuntimeError):
    """Lightning would not start the machine: no capacity, not on the plan, or no credits."""


class LightningAPI:
    """The account the keys belong to. `teamspace` ("owner/name") picks a teamspace; else the account's default."""

    def __init__(self, teamspace: str | None = None):
        self._ts_name = teamspace or None
        self._client = None

    def client(self):
        if self._client is None:
            from lightning_sdk.lightning_cloud.rest_client import LightningClient  # noqa: PLC0415
            self._client = LightningClient(retry=False)
        return self._client

    def whoami(self) -> str:
        """The account's username (not its e-mail)."""
        return str(self.client().auth_service_get_user().username)

    def _membership(self):
        ms = self.client().projects_service_list_memberships(filter_by_user_id=True).memberships or []
        if self._ts_name:
            want = self._ts_name.rpartition("/")[2]
            for m in ms:
                if m.name == want:
                    return m
            raise ValueError(f"this Lightning account has no teamspace {self._ts_name}")
        for m in ms:
            if m.is_default:
                return m
        if ms:
            return ms[0]
        raise ValueError("this Lightning account has no teamspace")

    def teamspace(self) -> str:
        """The teamspace the race uses, as "owner/name"."""
        if self._ts_name and "/" in self._ts_name:
            return self._ts_name
        return f"{self.whoami()}/{self._membership().name}"

    def balances(self) -> dict:
        """Every credit balance Lightning reports for these keys (what the free credits count against differs by
        plan): the teamspace's ("project"), the user's ("user"), and the teamspace membership's ("membership")."""
        out: dict[str, float | None] = {"project": None, "user": None, "membership": None}
        try:
            m = self._membership()
        except Exception:  # noqa: BLE001 - no teamspace: no balance either
            return out
        out["membership"] = _num(getattr(m, "balance", None))
        try:
            out["project"] = _num(self.client().billing_service_get_project_balance(project_id=m.project_id).balance)
        except Exception:  # noqa: BLE001
            pass
        try:
            out["user"] = _num(self.client().billing_service_get_user_balance().balance)
        except Exception:  # noqa: BLE001
            pass
        return out

    def balance(self) -> float | None:
        """The credits a run spends: the teamspace's, else the user's, else the membership's; None if unreadable."""
        b = self.balances()
        for k in ("project", "user", "membership"):
            if b[k] is not None:
                return b[k]
        return None

    def studio(self, name: str) -> Studio:
        """The Studio called `name` in the race's teamspace, made if it does not exist yet (made stopped)."""
        import lightning_sdk  # noqa: PLC0415
        return Studio(lightning_sdk.Studio(name=name, teamspace=self.teamspace(), create_ok=True), lightning_sdk)


def _num(v) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


class Studio:
    """One Studio: its files live on, stopped or running; only a running machine spends credits."""

    def __init__(self, s, sdk):
        self.s, self.sdk = s, sdk

    @property
    def status(self) -> str:
        return str(getattr(self.s.status, "value", self.s.status)).rpartition(".")[2]

    def start(self, machine: str, max_runtime: int, interruptible: bool = False) -> None:
        """Start on `machine` (a lightning_sdk Machine name, e.g. "A100_40GB" or "CPU"). Refused if Lightning won't."""
        m = getattr(self.sdk.Machine, machine, None)
        if m is None:
            raise Refused(f"no machine called {machine} in this lightning_sdk")
        try:
            self.s.start(machine=m, interruptible=interruptible, max_runtime=int(max_runtime))
        except Exception as e:  # noqa: BLE001 - the SDK raises RuntimeError and API errors alike
            raise Refused(" ".join(str(e).split())[:300] or type(e).__name__) from e

    def run(self, cmd: str) -> tuple[str, int]:
        return self.s.run_with_exit_code(cmd)

    def upload(self, local: Path, remote: str) -> None:
        self.s.upload_file(str(local), remote, progress_bar=False)

    def download(self, remote: str, local: Path) -> None:
        self.s.download_file(remote, str(local))

    def stop(self) -> None:
        if self.status in RUNNING:
            self.s.stop()
