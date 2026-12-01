"""Lightning AI: the owner's free credits, one Studio started on a GPU for a finish test and stopped after it.

Set up: an account at lightning.ai (phone check, no card), then its two keys as GitHub secrets LIGHTNING_USER_ID
and LIGHTNING_API_KEY. `python -m engine lightning-check` reads the account and its credits; with --smoke it also
runs a free round trip on the Studio's CPU machine."""
from .api import KEYS, NAME, LightningAPI, Refused, Studio, configured, settings
from .runner import JOB, run_inputs, run_minutes, smoke, stop_left_behind, wait_cap_seconds

__all__ = ["JOB", "KEYS", "NAME", "LightningAPI", "Refused", "Studio", "configured", "run_inputs", "run_minutes",
           "settings", "smoke", "stop_left_behind", "wait_cap_seconds"]
