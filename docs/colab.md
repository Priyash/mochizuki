# Stills and keyframes on Google Colab (pay-as-you-go)

> **Where files are:** the engine is `engine/`; each film is a folder in `films/` (this repository's is `films/mochizuki/`). Film paths below (`shots.csv`, `config.json`, `style_bible/`, `prompts/`, `assets/`, `media/`, `ledger.sqlite`) are inside the film's folder. `python -m engine where` prints it.

Qwen-Image needs a GPU with bf16 (Ampere or newer); Kaggle's T4s give blank images. Colab rents
A100s and L4s by **compute units**: 100 units cost $9.99 and last 90 days. An A100 uses about
5.4 units an hour, an L4 about 1.7. The pipeline drives Colab from GitHub Actions with Google's
Colab CLI; you never open a notebook.

How it runs: when stills or keyframes are due, the producer packs a batch, puts it in the repo's
`batches` release and starts the **colab-run** workflow. That workflow checks your real unit
balance, opens a Colab VM (A100 first, then L4), runs the same worker as on Kaggle, downloads the
results, **stops the VM**, and starts the producer again to collect them. The review and the gates
carry on as before. Video and the 4K upscale stay on Kaggle.

## Money guards

- `colab.total_cap_units` (100) in `config.json`: the producer sizes every batch to what is left,
  counting each batch's time at the A100 rate. When it is used up, Colab batches stop and the
  issue says so. Raising it is your decision.
- `colab.min_balance_units` (3): no VM is started below this real balance.
- The VM is stopped at the end of every run, any mochizuki VM left behind is stopped at the start
  of the next run, and the job on the VM gives its VM back by itself at its deadline.

## One-time setup

1. **Buy units.** colab.research.google.com → sign in → *Pay As You Go* → 100 compute units.
2. **Sign-in for GitHub.** On your Mac, in Terminal:

   ```bash
   brew install --cask google-cloud-sdk
   gcloud auth application-default login \
     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
   ```

   A browser opens; sign in with the Google account that has the units, and allow access.
   Optional check: `pip install google-colab-cli && colab --auth adc usage` should print your balance.
3. **Give it to GitHub.** Copy the file it wrote:

   ```bash
   pbcopy < ~/.config/gcloud/application_default_credentials.json
   ```

   GitHub → the repo → Settings → Secrets and variables → Actions → New repository secret →
   name `COLAB_ADC_JSON`, paste, save. Do not paste it anywhere else.
4. **Test with one still.** GitHub → Actions → colab-run → Run workflow → mode `test`. It makes one
   style still on a Colab GPU (well under one unit), prints the units used, and attaches the still
   to the run as `colab-test`. Production starts on its own after that.

## About that secret

It holds a long-lived Google sign-in token (Google Cloud and Colab access for your account).
It stays in GitHub's encrypted secrets and is deleted from the runner after each run. To revoke it
at any time: `gcloud auth application-default revoke` on the Mac, or Google Account → Security →
Third-party connections → "Google Auth Library" → remove access. Then make a new one as above.

## Settings (`config.json` → `colab`)

| Setting | Meaning |
|---|---|
| `enabled` | the producer sends stills and keyframes to Colab |
| `stages` | which stages go to Colab |
| `gpus` | GPUs to ask for, in order (`A100`, `L4`; never T4) |
| `units_per_hour` | Colab's rate per GPU, for the cap |
| `total_cap_units` | the budget you agreed; the producer stops at it |
| `min_balance_units` | no VM below this balance |
| `batch_hours` | the most one batch may run (GitHub stops a job at 6 h) |
| `gpu_wait_minutes` | keep asking for a GPU this long, round after round (0: one round); nothing bills meanwhile |
| `late_vm_wait_seconds` | after its last request, how long the runner still looks for a VM Colab assigned late (120) |
| `adopt_gpus` | optional: the GPUs (`A100`, `A100:hm` for the 80 GB card) a late VM may be kept on; default `gpus` |

## A request that gave up may still be filled

Colab answers a GPU request with 502, 503 or 504 when nothing is free, and may assign the VM minutes
later. Nobody is told, and the VM bills from the moment it is assigned (12 Dec: an A100 sat idle for
1.8 units while the test went on asking for other GPUs, then was stopped). So after every failed
request, every 30 seconds while it waits between rounds, and for `late_vm_wait_seconds` after the
last request, the runner looks at the account's VMs:

- A GPU VM that is **new since the run began** and is of a GPU the run may use is **kept**: the run
  opens its session on it (the VM's own address and token, as `colab new` would have stored them)
  and uses it in place of another request. The log says `vm.adopted`, the result says `adopted`.
  Which GPUs count: `adopt_gpus`, else `gpus` (a batch is sized at the dearest of them). In the
  finish race: the GPU being asked or any bf16 GPU of `finish_gpus` (a T4 only for its own request),
  and only where the balance covers the whole run at that GPU's own rate, so a late H100 is not kept
  on 40 units. The shape counts too: a late 40 GB A100 is not the `A100:hm` that was asked for.
- Any other new GPU VM is stopped at once, and again when the run ends. A VM that comes up while
  another request is granted is stopped as soon as the granted VM is known (it would bill for the
  whole run).
- A race lists the account's VMs once, when it begins; a VM that came up between two of its
  requests is the race's own, not the owner's.

## What Colab answered

The Colab CLI prints one stock line for every 502, 503 or 504, including a hint about accepting the
Colab Terms that only a first-time account needs, and drops what Colab really said. That hid the
answer for two hours on 12 Dec. The CLI writes every call to `~/.config/colab-cli/colab.log`
(tokens, auth headers and cookies masked by the CLI itself); the runner reads the assignment
answers from it, and a refusal now reads like `A100: 503 Service Unavailable x4: <what the body said>`
(a repeat once, with its count; HTML taken out; emails masked; 160 characters). The race's one-line
reason keeps a short excerpt, and the GPU probe (`colab-gpus`) reports `colab_said` for each GPU it was refused. The
CLI's own debug output to stderr is never turned on in Actions: its request lines carry the sign-in
token.

## Colab GPUs on this account belong to the pipeline

Every colab-run (run, test, smoke) first stops any **GPU** VM on the signed-in Google account,
because a GPU VM nobody is using still bills compute units, and a VM can come up after a slow
request has already given up. CPU VMs are left alone. If you want to use a Colab GPU by hand on
the same account, do it while no colab-run is running.
