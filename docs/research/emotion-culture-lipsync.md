# Mochizuki research notes: emotion, culture and lip sync on free GPUs

*Researched 2026-11-29. This is a research report, not a change to the pipeline.*

## Summary

**The question.** With today's open tools, how close can one person on free GPUs get to studio-grade emotion, cultural nuance and lip sync in a 3D CG anime short?

**The answer in brief.**
* **Lip sync can reach, and exceed, the anime-studio standard.** Anime itself animates three mouth drawings to a pre-drawn timing and fits the voices afterwards.
* **The mechanics of acting (timing, gaze, holds, restraint) can reach CG-anime standard, if the owner acts the hero shots.**
* **The voice is the weakest link.** No open TTS has been shown to deliver held-back grief, crying or a convincing elderly woman at an actor's level, and nothing measures that reliably.
* **Cultural nuance can be grounded in evidence, but only viewers from both audiences can confirm it.**

Two things in the current build undermine what it already does well, and both are cheap to fix:
* **The AI finish as configured cannot keep the mouth or the eyes** (from the code, not yet a GPU run). The depth guide carries no face at all, and the 16 fps round trip moves a third of the mouth changes by a frame.
* **The lip sync draws many wrong vowel shapes.** English shapes come from spelling (by a hand check, about 37 of the script's 101 distinct words get the wrong one), and Japanese shapes come from written kana rather than pronunciation (long vowels, devoicing).

### The breakthroughs that matter most

| # | Breakthrough (date) | Licence | Runs on | Changes | Gain | Risk |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **A layered face for the AI finish**: VACE's mask keeps the face; each language's mouth is composited back (VACE mask semantics, diffusers 2025; Wan2GP practice 2026) | Apache-2.0 | T4 | `guides.py`, `WanFinish`, `assemble.py` | mouths and eyes exact by construction; the dubs can be finished too | seams; mixed render-and-depth input untested |
| 2 | **The TTS's own timing and phonemes** (Kokoro `pred_dur`, every language; VOICEVOX per-mora lengths) | Apache-2.0; LGPL + per-voice terms | CPU | `kokoro_say.py`, `voice.py`, `lipsync.py` | exact timing (25 ms / 10.7 ms steps against a 45 ms threshold); right vowels | bookkeeping through trims and speed-ups |
| 3 | **Pronunciation-aware Japanese** (Open JTalk: long vowels, upper-case devoiced vowels) | MIT / BSD | CPU | `lipsync.syllables_ja` | right shapes on です, ます, ありがとう | Open JTalk misreads some names |
| 4 | **Qwen3-ForcedAligner** (Jan 2026): 43 ms mean timing error against WhisperX's 133 | Apache-2.0 | CPU, Mac, T4 | lip sync for engines without timings; delivery checks | any engine, any actor | 43 ms is the size of the threshold |
| 5 | **VoxCPM2** (Apr 2026): directed and designed voices, Japanese included | Apache-2.0 | Mac (MPS/MLX), T4 fp32 | the `command` engine in `voice.py` | per-line direction with a fixed identity (role-play 71.4 against 80.1 for the best paid model) | run-to-run variance: take best of N |
| 6 | **Qwen3-TTS VoiceDesign** (Jan 2026), plus **Step-Audio-EditX** edits (Nov 2025): breaths, murmur, child and older | Apache-2.0; ⚠ EditX weights unverified | Mac; T4 (AWQ) | voice design seeds; a post-voicing edit pass | one Tsumugi at 7, 27 and 87; no chipmunk pitch shifts | EditX defaults to bf16 |
| 7 | **IndexTTS-2.5** (Aug 2026): an 8-value emotion vector and a speed factor | ⚠ bilibili licence: disclaimer in the credits | T4 | map sheet emotion to vector; `fit()` | the finest emotion control | Japanese emotion undemonstrated |
| 8 | **Blender 5.3 per-light shader nodes** (Light Evaluation, Light Accumulation, Shadow Raycast) and EEVEE light/shadow linking | GPL; the output is yours | Mac, real time | `toon.py`, `anime.py` | ball-shaded faces, SDF face shadows, contact shadows | new nodes |
| 9 | **THA3-style per-channel retargeting**: gains, dead zones, switches | MIT / CC BY 4.0 | CPU | `retarget.py` | captured faces that read at anime scale | per-face tuning |
| 10 | **MaAI listener-nod models** (Kyoto, ICMI 2025) | code MIT; ⚠ nod weights unconfirmed | CPU | a new culture "listening" rule | no frozen listeners (Japanese nods 2–3× English) | over-nodding |
| 11 | **Audio2Face-3D open-sourced** (Aug–Sep 2025): emotion-driven upper face | SDK MIT, models NVIDIA Open Model License; ⚠ Audio2Emotion restricted | T4 (CUDA 12.8 + TensorRT 10.13, untested) | `plan.face_track` | brows, lids and eyes for lines nobody acted | Japanese unverified |
| 12 | **Qwen3-VL as a calibrated judge** (Sep–Oct 2025), plus deterministic legibility checks | Apache-2.0 (repo) | Mac (mlx-vlm), T4 (4B) | a new `acting/legibility.py` | flags beats that cannot read | no data on its agreement with people on anime |

### Do these first

1. **Protect the face in the AI finish before its first GPU test:** layered face, 24 fps, fixed line guides, the 14B distilled model at 480p (K1–K6).
2. **Draw the mouth from the TTS's own phonemes and timing, read Japanese as pronounced, and let restraint shrink the jaw** (L1, L2, L4).
3. **Designed, directed voices, best of 3–5 takes ranked automatically;** drop pitch-shift aging (V1, V3, V4, V7, V8).
4. **Eyes and restraint that read:** saccadic gaze, per-channel retargeting, the inner-brow leak, and a legibility-floor variant for the English dub (E1–E3, C1, C5).
5. **Listening nods, word-anchored beats per dub, and a small two-culture panel to judge it** (C3, L5, C8, C9).

### How close, in numbers

* **Lip-sync timing.** Exact to 25 ms (Kokoro) or 10.7 ms (VOICEVOX), against detectability limits of 45 ms (sound first) and 125 ms (picture first) in ITU-R BT.1359. No validated automatic lip-sync metric exists for anime mouths: SyncNet's LSE scores come from real faces.
* **Voice.** Read speech matches human recordings on objective metrics (English WER 2.24 against 2.14). On English emotional expressiveness (EmergentTTS-Eval, win rates against gpt-4o-mini-tts, which counts as 50%):
  * Kokoro scores 18%;
  * the strongest open-weight models 69% (Higgs Audio V2, licence not checked) to 82% (Fish S2-Pro, non-commercial);
  * a paid model 97%.

  There are no figures for any open model on restrained emotion, crying, old voices or children.
* **Reading faces.** Human annotators agree on about 61% of photo emotion labels (AffectNet). A human-trained estimator reaches valence CCC 0.82–0.90 on photos, but is non-commercial and untested on anime. No study measures any machine's agreement with viewers on 3D anime renders.
* **Gesture.** The best system scores close to motion capture on human-likeness (about 69 against 71), but only about half on fitting the speech (0.39 against 0.81).
* **Culture.** Recognition carries an in-group advantage of about 9 percentage points. Japanese viewers weigh the eyes and Western viewers the mouth. A panel of 12–16 raters per group gives reliable clip means (ICC ≥ 0.75) if a single rater's ICC is 0.2.

## How this was researched, and its limits

* **Scope.** What would improve the existing pipeline ([README](../../README.md), [docs/cgi-pipeline.md](../cgi-pipeline.md)), not a survey from scratch: the acting sheets and their arc and culture pack, Kokoro voices, per-language kuchipaku, the Blender toon render and the Wan VACE "AI finish".
* **Sources.** Primary sources only: papers, official repositories (README, LICENSE and source code), model cards, standards. Each claim gives its source, its date and its status: peer-reviewed (venue), preprint, or code, blog or talk.
* **A hard limit of this environment.** The network proxy refused arxiv.org, the arXiv and Semantic Scholar APIs, huggingface.co, github.com's web pages, Wikipedia, PubMed Central, the ACL Anthology, itu.int, tech.ebu.ch, blender.org and pypi.org. Only `raw.githubusercontent.com` (repositories' files) was reachable. The blocks were not worked around. So:
  * licences, venues, dates and code behaviour were verified from official repositories wherever they live on GitHub, marked **(fetched)** or **(code-verified)**;
  * claims that could only come from papers, standards or model cards on blocked sites are given with their identifiers (arXiv id, DOI, venue) and marked **(from memory, not fetched)**. Treat their exact numbers as leads to check before relying on them.
* **Compute assumed.** Kaggle's free T4 (16 GB, fp16, no bf16, about 30 GPU hours a week, 12 h sessions), GitHub's free CPU runners, the owner's Mac (M2 Max), Colab only with the owner's units.
* **Licences.** The film will be published, so every model and dataset is treated as commercial use. **NC** marks non-commercial or research-only terms, **SA** share-alike, **⚠** anything else restrictive.

## The shortlist, in detail

Each item says what to change, where, what it costs, how to know it worked, and what could go wrong. All five respect the constraints: free compute, licence-clean for a published film, and nothing personal in the public repo.

### 1. Protect the face in the AI finish, before its first GPU test

* **Why first.** The 1-05 finish test is the next GPU run (README), and as configured the finish will invent mouths and eyes (K1). The fix also lets the Japanese dub use the finish.
* **Change.**
  * [`guides.py`](../../engine/cgi/render/blender/guides.py): add a face-parts matte, a mouth matte per language, a no-mouth beauty pass and the motion-vector pass. In the lines pass, draw the iris and lid, render the eye-whites black, drop the fills, put ink at 2.5 px or more at finish resolution, and A/B the polarity.
  * `WanFinish`:
    * the masked input of K2;
    * clips chained with kept 5- or 9-frame overlaps and a crossfade, not a reference image;
    * one seed per shot;
    * 24 fps, or 12 fps on twos for locked-off shots.
  * A composite step after Real-ESRGAN: colour-matched face parts, then each language's mouth.
  * [`assemble.py`](../../engine/assemble.py): a dub becomes the finish plus its own mouth layer.
  * `engines.ai_finish`: the 14B distilled model at 832×480, with an A/B of 4 and 8 steps, and a cel or painted `style`.
* **Cost.** About 5–8 T4 minutes per 81-frame clip at 480p (estimate), so about 5–7 GPU hours for all 56 Hero shots.
* **Done when.** On 1-05: registration ≤ 0.5 px (M1); mouth openness against the plan r ≥ 0.98 at lag 0 (M2); invented mouth pixels ≤ 0.5% (M3); seam ΔE ≤ 2 (M4).
* **Risk.** Seams, and the untested case of render pixels inside the mask with depth outside it. If either fails, keep the finish to the background and costume only.

### 2. Draw the mouth from the TTS's own phonemes and timing, read Japanese as pronounced, let restraint shrink the jaw

* **Change.**
  * [`kokoro_say.py`](../../engine/audio/tts/kokoro_say.py) writes each sentence's phonemes and `pred_dur` (and its breaths) to a sidecar JSON.
  * [`voice.py`](../../engine/audio/voice.py) carries the times through trimming and tempo.
  * [`lipsync.py`](../../engine/audio/lipsync.py):
    * draws the five shapes and closures from phoneme spans: misaki's for English, pyopenjtalk's for Japanese, with long vowels held, devoiced vowels nearly shut, and a flatter Japanese U;
    * falls back to the loudness method;
    * gains a jaw factor from intensity and restraint, floored by framing;
    * adds a shape check to `sync_report`;
    * flags any mismatch between `ja_kana` and what Kokoro read.
  * For engines without timings, Qwen3-ForcedAligner.
* **Cost.** CPU only, on the existing runners.
* **Done when.** Tests show ありがとう ends on a held O; です has no open U; "you", "I" and "mother" draw U, A and A; a restraint-0.85 line peaks at no more than about 0.6 open; and every existing sync test still passes.
* **Risk.** Low: misaligning `pred_dur` with the filtered phonemes, which tests catch.

### 3. Designed, directed voices, best of several takes

* **Change.**
  * [`dialogue.json`](../../films/mochizuki/style_bible/dialogue.json) voices gain a design text per language, a seed reference kept outside git, and a model revision.
  * A `voxcpm` engine, or a `command` template with `{ref}` and `{style}`; seeds designed once with Qwen3-TTS VoiceDesign (Mac).
  * Pitch shifts drop to 0; age comes from design or from Step-Audio-EditX's child and older edits, once its weights' licence is confirmed.
  * A new `delivery.py` voices 3–5 takes per line and ranks them by:
    * ASR character error rate (Qwen3-ASR);
    * the aligned pause at marked words;
    * speaker similarity to the seed;
    * a licence-clean emotion score;
    * UTMOS.
  * Loudness is normalised per scene, not per line, and the trim threshold lowered.
* **Cost.** Mac hours (mlx-audio or MPS), or Kaggle T4 in fp32; no money.
* **Done when.** The owner prefers the new takes in a blind A/B against Kokoro on the 1-11, 1-14, 1-22 and 1-24 lines.
* **Risk.** Japanese style control is unverified, and takes vary. For the two or three lines that carry the film, a consenting actor recorded privately is still the studio-grade option. The voice stays out of the repo.

### 4. Eyes and restraint that read

* **Change.**
  * [`retarget.py`](../../engine/cgi/acting/retarget.py):
    * per-channel gains with dead zones and switches, fitted per character by bounded least squares;
    * restraint keeps 75–100% of the inner-brow raise and adds a pressed mouth.
  * [`plan.py`](../../engine/cgi/plan.py) `gaze_curves`:
    * eyes on ones, with saccades of 1–2 frames;
    * head share rising with the size of the shift, and a blink on shifts over about 30°;
    * scheduled aversions, and small darts during holds.
  * [`timing.py`](../../engine/cgi/acting/timing.py): moving holds on threes, with the eyes still on ones.
  * Culture pack: `leak`, and a legibility-floor variant for the English dub.
* **Cost.** CPU only.
* **Done when.** In the panel (item 5), the restrained close-ups (1-11, 1-24) reach the intended emotion family for at least 40% of each group, and the Japanese group's naturalness doesn't drop.
* **Risk.** Overacting the eyes, so tune on one close-up first.

### 5. Listening nods, word-anchored beats per dub, and a small two-culture panel

* **Change.**
  * [`culture.py`](../../engine/cgi/acting/culture.py) gains `listening`, `speech_act`, `setting`, `toward`, `status`, `alone` and `thinking` conditions; `nods`, `bow`, `leak`, `baseline_smile`, `posture` and `tempo` effects; and an `evidence` grade per rule.
  * Nods come from phrase-final particles and commas (no licence risk), or from MaAI once its weights' licence is confirmed.
  * Beats can anchor to a word per language (`cue`), resolved from the TTS timings.
  * An answer-gap check (≤ 300 ms unless a *ma* is written).
* **Cost.** CPU. The panel: about US$200–250 for 40 raters on Prolific (unverified price), ¥10,000–15,000 for 20 on a Japanese platform, or free volunteers.
* **Done when.** ICC(2,k) ≥ 0.75 on clip means, and Group J rates naturalness ≥ 4 on every ritual and listening clip.
* **Risk.** Stereotyping: bows and nods as decoration. The `evidence` grade and the panel's open question are the guard.

**Also worth doing next.**
* Blender 5.3 per-light toon shading and contact shadows (K3): free, real time.
* Painted background plates projected onto the sets (K8).
* Audio2Face-3D for the upper face of lines nobody acted (E4), once a T4 test passes.
* Visual prosody on stressed syllables (E6).
* Deterministic legibility checks and a vision-language judge calibrated on the owner's labels (E9).

## 1. Emotion: a performance that reads, and checking that it does

### What is built

* **Acting sheets** ([`direction.py`](../../engine/cgi/acting/direction.py), [`timing.py`](../../engine/cgi/acting/timing.py)) time each beat: emotion, intensity, restraint, gaze target and hold.
* **Anime timing:** twos by default, fast moves on ones, hit stops, key poses by Ramer–Douglas–Peucker.
* **Blinks** land on changes of thought. The eyes lead and the head follows.
* **Emotion becomes face shapes** through a fixed table per emotion ([`retarget.py`](../../engine/cgi/acting/retarget.py)). Restraint damps every mouth and brow shape by up to 65% and moves the feeling into the eyes.
* **Captured performances** (Live Link Face or MediaPipe) are smoothed, mapped from ARKit to VRoid by a hand table, and exaggerated 15% across the board.
* **Nothing measures what the rendered frames show.** The arc report ([`arc.py`](../../engine/cgi/acting/arc.py)) compares the *planned* feeling of each shot with the intended arc.

The findings below are ordered by how much they would change what a viewer sees.

### E1. Retarget a real face to an anime face per channel, with dead zones and switches, not a flat 15%

* **Practice (code-verified).** Talking Head Anime 3 maps iPhone ARKit shapes onto anime face controls, with gains, dead zones and switches tuned per channel. Code is MIT, weights CC BY 4.0 (`pkhungurn/talking-head-anime-3-demo`, `tha3/mocap/ifacialmocap_poser_converter_25.py`, fetched).
  * **Gains:** brow-down ÷0.4 (2.5×), eye-wide ÷0.5 (2×), blink ÷0.8, frown ÷0.6, iris ×1.33.
  * **Rescaled ranges:** cheek-squint from 0.1–0.7 to 0–1; jaw (x − 0.1)/0.3, a dead zone then 3.3×.
  * **A soft switch:** a smile degree from 0.4 to 0.6 turns the eyes into a happy arch and suppresses angry brows.
  * **Mouth vowels:** fitted by bounded least squares against A/I/U/O prototypes.
* **Perception (from memory, peer-reviewed).**
  * Caricaturing expressions by 50% made them rated more intense and recognised faster (Calder et al., *Proc. R. Soc. B* 264, 1997).
  * More facial motion raises perceived intensity but lowers naturalness, and the effect depends on how stylised the character is (Hyde et al., ACM SAP 2014; *ACM TAP* 13(2), 2016).
  * Exaggeration raises intensity, with strangeness mostly at the extremes (Mäkäräinen, Kätsyri & Takala, *Cognitive Computation* 6, 2014).
  * Shape stylisation dominates perceived realism and expression intensity; material dominates appeal (Zell et al., *ACM TOG* 34(6), SIGGRAPH Asia 2015).
  * Geometric retargeting loses the perceived expression on stylised characters, and a mapping learned from human perception labels keeps it (Aneja et al., ACCV 2016 and WACV 2018; their FERG-DB is **NC**).
* **What it means.** The direction of the 15% boost is right. Its size is probably too small, and it should vary by channel and by character.
* **Change** in `retarget.map_capture`/`fit_mapping`:
  * Replace `amplify=1.15` with a per-target table of gain, dead zone and knee, seeded from values like THA3's.
  * Fit it per character by bounded, non-negative least squares on the 6–10 poses the owner already records.
  * Gate the switches: eye joy only above a smile threshold; angry brows × (1 − smile).
* **Gain.** Captured performances that read at anime scale. The dead zones also stop capture noise from making held faces twitch once they are stepped on twos.
* **Risk.** Hand-tuned gains overshoot on some faces; fit them per character.

### E2. Gaze: the eyes jump, the head follows, and looking away has a reason

* **Now.** `plan.gaze_curves` eases the head over 0.3 s to 65% of the angle, with the eyes leading by 0.12 s, then steps everything on twos.
* **Evidence (from memory).**
  * Saccades last about 21 ms + 2.2 ms per degree (Carpenter 1988): a 20° shift takes about 65 ms, 1–2 frames at 24 fps. An eased 0.3 s eye move reads as drift.
  * The head's share of a gaze shift grows with its size; small shifts are eyes only (Freedman, *Biol. Cybern.* 98, 2008).
  * Large gaze shifts come with blinks (Evinger et al., *Exp. Brain Res.* 100, 1994).
  * Looking away serves thinking, managing intimacy and handing over the turn, and well-timed aversions make a character seem thoughtful (Andrist et al., IVA 2013 and HRI 2014).
  * Gaze for big stylised eyes needs limits on travel and convergence (Pejsa, Mutlu & Gleicher, "Stylized and performative gaze for character animation", *CGF* 32(2), 2013).
  * The review: Ruhland et al., *CGF* 34(6), 2015.
* **Change** in `plan.gaze_curves` and `timing`:
  * Exempt the eye channels from the twos step, as blinks already are, so the eyes jump in 1–2 frames.
  * Keep the head on twos, with no head share below about 15° of shift and a share rising with the shift's size.
  * Counter-rotate the eyes as the head lands; blink on shifts over about 30°.
  * Schedule aversions: away at the start of a line, a brief look down in long mutual gaze, back to the partner at the end of a turn. The culture section's "thinking looks down" is the same mechanism.
  * Small eye darts during holds, more with fear or restraint.
  * Clamp eye travel and convergence through VRM's per-direction `lookAt` range maps (verified in the VRM 1.0 spec).
* **Gain.** Eyes that look alive. Gaze is the main carrier of restrained feeling here.
* **Risk.** Too many darts read as nervous; scale them by emotion.

### E3. Restraint that reads: keep the leak, add the signs of control

* **Now.** Restraint r damps every mouth *and brow* shape by up to 0.65 × r and adds wet eyes, highlights, tears and blinks.
* **Evidence (from memory).**
  * The inner-brow raise is one of the "reliable" muscles that leak held-in sadness (Ekman, *Ann. NY Acad. Sci.* 1000, 2003).
  * Tears raise perceived sadness and remove ambiguity (Provine et al., *Evol. Psych.* 7, 2009).
  * Averted or downcast gaze strengthens perceived sadness and fear; direct gaze strengthens anger and joy (Adams & Kleck, *Psych. Sci.* 14, 2003; *Emotion* 5, 2005).
  * Masked feelings leak in brief partial expressions (Porter & ten Brinke, *Psych. Sci.* 19, 2008).
  * Japanese viewers weigh the eyes, US viewers the mouth (Yuki et al. 2007; see C1).
* **Change** in `retarget.emotion_face`:
  * Damp `Fcl_BRW_Sorrow` by only 0–25%: it is the leak.
  * Keep damping the mouth, and add a *held* mouth: a lip press or a thin pressed line on code-made faces.
  * Look down or away on restrained sorrow.
  * Let the eye highlight tremble on ones over held tears, an anime convention.
  * Add the culture section's leak-then-hold (C5) and its legibility floor for the English dub (C1).

### E4. Audio2Face-3D for the upper face of lines nobody acted; never for the mouth (licences fetched)

* **What it is.** NVIDIA's audio-to-face system, open-sourced in 2025 (paper arXiv 2508.16401, 22 Aug 2025, preprint, abstract not fetched).
  * Parts: a C++ SDK with regression models (v2.3: Mark, Claire, James) and a diffusion model (v3.0), a training framework, Maya and Unreal plugins, and Audio2Emotion.
  * Output: skin and tongue geometry, a jaw transform, and eye rotations with saccades. A CPU or GPU solver turns the geometry into weights on an existing blendshape rig; NVIDIA's sample configs drive ARKit-named shapes.
  * Emotion inputs: ten emotions (amazement, anger, cheekiness, disgust, fear, grief, joy, out of breath, pain, sadness), with strength, contrast, separate upper- and lower-face strength, and smoothing.
  * Sources: `NVIDIA/Audio2Face-3D`, `Audio2Face-3D-SDK`, `-Samples` and `-training-framework` READMEs and configs, fetched 2026-11-29.
* **Licences.**
  * SDK and plugins MIT, training framework Apache-2.0, pretrained models under the NVIDIA Open Model License. That licence's terms (commercial use allowed, attribution required) are from memory: read it before use.
  * **⚠ Audio2Emotion** is "use allowed with Audio2Face only", so it can't serve as a stand-alone voice-emotion rater.
  * **⚠** The Claire sample data is evaluation-only.
  * **⚠** The hosted microservice is under NVIDIA's enterprise licence: not the free route.
* **Compute.**
  * The SDK needs Linux or Windows, CUDA 12.8–12.x, TensorRT 10.13–10.x and 4 GB+ of GPU memory, and has an fp16 engine option. A Kaggle T4 (Turing) is plausible but untested; the risk is Kaggle's driver version for CUDA 12.8.
  * No Mac, and no CPU inference (only the blendshape solve has a CPU path).
  * Training needs Docker and at least 6 GB of VRAM, so not Kaggle, Colab or the Mac. Custom data would need 50+ shots on one fixed mesh: impractical here.
* **Japanese.** The models were "trained in different languages", not named. Japanese is unverified.
* **Change.**
  * In `plan.face_track`, for lines with no capture, run A2F on the line's audio in a Kaggle batch. Keep only the brow, lid, cheek and eye channels, through `map_capture` (E1). Keep the drawn A I U E O mouth: A2F's continuous mouth would fight the kuchipaku.
  * Pass the beat's emotion as A2F's preferred emotion: sorrow to sadness or grief, wonder and surprise to amazement, bittersweet to joy plus sadness.
  * Lower its lower-face and emotion strength as restraint rises, then step it on twos.
* **Gain.** Brows, lids and eyes timed to the voice, with saccades, on lines nobody acted. No verified numbers.
* **Risk.** Like capture, a realistic face's motion under-reads on an anime face (E1). The ARKit rig files for the solver are on Hugging Face and could not be checked.

### E5. The other audio-to-face models: ARKit-52 is the hub, and the rest are mostly non-commercial

| Model | What it gives | Licence |
| --- | --- | --- |
| EmoTalk (ICCV 2023, arXiv 2303.11089) | 52 ARKit shapes, emotion read from the audio. Its encoders are English wav2vec2, so Japanese is weak. | **NC** (CC BY-NC 4.0) |
| SAiD (arXiv 2401.08655) | ARKit-style blendshapes, diffusion | code Apache-2.0; **⚠** trained on BlendVOCA, derived from VOCASET (NC, from memory) |
| UniTalker (ECCV 2024) | multi-dataset, with a blendshape head | code Apache-2.0; **⚠** trained on restricted datasets |
| EMOTE (SIGGRAPH Asia 2023) | FLAME, emotion control | **NC** ("non-commercial scientific research") |
| DiffPoseTalk (*ACM TOG* 43(4), 2024) | FLAME plus head pose | **⚠** no licence file |
| ARTalk (arXiv 2502.20323) | FLAME, eyes, blinks, head | code MIT; **⚠** FLAME's terms apply |
| EmoFace (IEEE VR 2024) / MEDTalk (arXiv 2507.06071) | MetaHuman rig controls | **⚠** no licence stated |

None targets drawn anime faces; anything usable lands in ARKit-52 and goes through `map_capture`. Licences fetched from each repository on 2026-11-29. Leads seen only as titles in an arXiv digest, not read: CETalk (continuous valence–arousal control, arXiv 2608.15110, Aug 2026), which could take `arc.py`'s circumplex directly; FMReward, a human-preference reward model for 3D facial animation (2608.15296); KeyframeFace, text to facial keyframes (2512.11321).

### E6. Body and gesture: learned models fall short of motion capture, and their data is mostly non-commercial

* **Evidence.**
  * GENEA 2023 (from memory): the best system's human-likeness was close to motion capture (median about 69 against 71), but its appropriateness to the speech was far lower (about 0.39 against 0.81 for mocap), and appropriateness to the other person was near chance. In 2022 most entries were barely above chance on appropriateness.
  * EMAGE (CVPR 2024) and its BEAT2 data use SMPL-X and FLAME, whose model licences are **NC** (from memory).
  * BEAT (ECCV 2022, fetched): 76 h from 30 speakers, with ARKit-52 faces at 60 fps and 75-joint BVH bodies, 8 emotions. Only 2 h are Japanese. **⚠** No dataset licence on the README.
  * ZeroEGGS has styles such as Sad, Old, Tired and Still, but **NC** code and "all rights reserved" data. Bandai Namco's motion dataset is **NC**.
  * CMU mocap is "free for use in research and commercial projects" (fetched), and `vrm-c/bvh2vrma` (MIT) converts BVH to VRM animation.
* **Change: visual prosody instead of a gesture model.** Drive a brow raise or a small nod on stressed syllables from the lip-sync pass's syllable nuclei (L1 gives them exactly), on twos, scaled by emotion and damped by restraint. The basis is visual prosody (Graf et al., FG 2002; Busso et al., *IEEE TASLP* 2007; from memory). For wide shots, add body-posture cues per emotion (Roether et al., *J. Vision* 9(6), 2009). Otherwise keep anime's still bodies, one key pose per thought: that is the convention, and it hides the mitten hands.

### E7. Anime timing: the code already matches documented practice; add the moving hold

* **Practice (from memory; talks).**
  * Arc System Works' GDC 2015 talk on Guilty Gear Xrd: stepped keys with no interpolation, models cheated per pose, hand-edited normals, hit stops.
  * Sony Pictures Imageworks on *Spider-Man: Into the Spider-Verse*: characters mostly on twos, moving to ones as Miles masters his powers, the camera on ones.
  * Calm acting in Japanese TV anime is often on threes.
* **AniMatrix**, cited in the docs, exists as titled: "ANIMATRIX: An Anime Video Generation Model That Thinks in Art, Not Physics", arXiv 2605.03652, 2026, per a third-party curated list (`SerialLain3170/AwesomeAnimeResearch`, fetched). Its abstract and the docs' summary of it were not verifiable. No published statistics on holds or steps (e.g. from Sakuga-42M) could be reached.
* **Change.** Allow threes on quiet beats, but keep the eyes, blinks and highlights on ones: a "moving hold". Cheat eye and mouth scale slightly in close-ups.

### E8. Blinks: the design fits the evidence; add blinks on gaze shifts

Evidence (from memory):
* Viewers' blinks synchronise at story breakpoints (Nakano et al., *Proc. R. Soc. B* 276, 2009), which supports a blink on each change of thought.
* A fast close and a slower opening reads as natural (Trutoiu et al., *ACM TAP* 8(3), 2011), the shape of the pipeline's blink curve.
* People blink about 17 times a minute at rest and 26 in conversation (Bentivoglio et al. 1997). The pipeline's 10 a minute is a stylisation, and fine.

Add the blink on large gaze shifts from E2.

### E9. Checking whether a rendered shot reads: three tiers that respect the licences, calibrated against the owner

**What not to use.** The human-face estimators are almost all non-commercial, and none is shown to work on anime faces:
* EmoNet (*Nature Machine Intelligence*, 2021): on AffectNet's cleaned test set, valence CCC 0.82–0.90, arousal CCC 0.75–0.80, accuracy 0.75 over 8 classes (README fetched). **NC** (CC BY-NC-ND 4.0), trained on AffectNet.
* HSEmotion: 61–63% over 8 AffectNet classes; code Apache-2.0. **⚠** Weights have no stated licence and are tuned on AffectNet.
* LibreFace: USC research licence. OpenFace 3.0 (FG 2025): **NC**.
* Py-Feat: code MIT, but its v2 weights are "designated for noncommercial research" (verified). Its dataset register lists AffectNet, DISFA, BP4D, CK+, JAFFE, RAF-DB, AFEW-VA and EmotioNet as non-commercial or research-only; Aff-Wild2's newer agreement limits covered models to universities; WIDER FACE, used to train the face detectors, is CC BY-NC-ND. It is the best primary source on these inherited restrictions.
* Face landmarkers also need human geometry, which the code-made sphere head does not have. Anime faces needed dedicated detectors (`hysts/anime-face-detector`, MIT code; **⚠** its weights' licence is unstated).
* Verdict: don't use these for the film's checks.

**Tier 1: deterministic legibility checks** (CPU, in a new `acting/legibility.py`, writing to the review sheet beside the arc report's planned feeling):
* **Face size per beat.** Project each acting face's height in pixels at 4K, 1080p and phone size. Flag sorrow, fear, anger or disgust beats on small faces: happiness and surprise survive low resolution and distance; the other expressions degrade first (Du & Martinez, *J. Vision* 11(13), 2011; Smith & Schyns, *Psych. Sci.* 20, 2009; from memory).
* **Visible change.** Diff each beat's face crop against a neutral-face pass. For code-made faces, estimate it from the shape weights times each feature's size on screen. Flag beats whose intensity × (1 − 0.65 × restraint) changes nothing visible.
* **Holds.** Check each held pose's frames against its `hold`.

**Tier 2: an anime tagger on face crops** (CPU):
* The SmilingWolf Danbooru taggers have tags such as smile, tears, crying, blush, closed eyes and frown. Over 5,500 tags, the older models reach F1 0.69–0.70 at the threshold where precision equals recall, about 0.60 on rarer tags. The author warns these figures are optimistic (README fetched).
* **⚠** The model zoo states no licence, and it is trained on scraped Danbooru images: use it only as an internal check, never in the film.
* It is untested on cel-shaded 3D renders.

**Tier 3: a vision-language model judging short clips:**
* **Model.** Qwen3-VL: dense 2B, 4B, 8B and 32B models, released Sep–Oct 2025. The repository is Apache-2.0 (fetched); the weights' licence is from memory. It samples video at 2 fps by default, so it can judge expression and gaze over a clip, but not timing on twos.
* **Compute.** On the Mac, mlx-vlm (MIT) runs it (its examples use Qwen3-VL-4B, fetched). On a T4, a 4B model fits; an 8B needs 4-bit or two GPUs. Qwen2.5-VL needs 5.75 GB (3B) and 13.17 GB (7B) in bf16, about 1.2× that in practice (fetched). fp16 overflow on a T4 is a risk. **⚠** Qwen2.5-VL-3B is research-licensed (from memory).
* **Protocol.** For each clip, ask for a forced choice among the sheet's 11 emotions, valence and arousal on a 1–9 Self-Assessment Manikin scale, and "is the feeling held in?".
* **Calibration first.** The owner labels about 100 clips once. Report Cohen's κ between judge and owner and the tagger's per-tag precision, and let a judge block a shot only at κ ≥ about 0.6.

**Agreement today.**
* Human annotators of AffectNet agreed on 60.7% of emotion labels; valence agreement is well above arousal agreement (from memory).
* Machine–human agreement on in-domain photos is about as good as human–human (EmoNet above).
* On video in the wild (Aff-Wild2), winning systems' mean valence/arousal CCC rose from about 0.45–0.5 in 2020 to about 0.6–0.7 in 2022–2025 (from memory, low confidence).
* **No study was found of how well any recogniser or vision-language model agrees with people on 3D anime renders.**

The leads seen only as titles: AnimationBench (arXiv 2604.15299); "Aligning anime video generation with human feedback" (2504.10044); THEval (2511.04520).

Expect machines, and often people, to read restrained beats as neutral. Score a restrained beat by whether its cues are present (tears, gaze down, highlight, held mouth), not by its emotion class.

## 2. Voice: emotional speech, prosody and aging

### What is built

Every line is voiced in English and Japanese by Kokoro-82M (Apache 2.0) on GitHub's CPU runners ([`voice.py`](../../engine/audio/voice.py), [`kokoro_say.py`](../../engine/audio/tts/kokoro_say.py)). The voice of each age is made by an ffmpeg pitch shift (−3 to +4.5 semitones) and a speed change, and every line is normalised to −18 LUFS. Lines are fitted into their shot by starting earlier, shortening breaths, and speeding up by at most 15% ([`dialogue.py`](../../engine/audio/dialogue.py)). A `command` engine slot takes any other TTS with an `{instruct}` direction. The docs already say Kokoro "will not cry or break on a word".

Only official repositories could be read, so every benchmark below is **vendor-reported**: real, but self-published.

### V1. VoxCPM2: the best licence-clean engine for directed lines in both languages (README fetched)

* **What it is.** OpenBMB's 2B TTS at 48 kHz, released April 2026 (VoxCPM-0.5B came in September 2025, 1.5 in December 2025). It covers 30 languages, Japanese among them.
  * **Voice design** from a description in parentheses, e.g. "(A young woman, gentle and sweet voice)".
  * **Controllable cloning**: a reference voice plus a style text such as "(slightly faster, cheerful tone)" steers "emotion, pace, and expression while preserving the original timbre".
  * Source: `OpenBMB/VoxCPM` README, fetched 2026-11-29.
* **License.** "Weights and code released under the Apache-2.0 license, free for commercial use." The training data is described only as "over 2 million hours", with no sources named; impersonation and fraud are forbidden.
* **Compute.** About 8 GB of VRAM; runs on CPU, MPS (Apple Silicon) or CUDA 12+, and mlx-audio supports it on the Mac.
  * Speed: real-time factor about 0.30 on an RTX 4090; about 1.76 through llama.cpp Q8_0 on an M4 Pro.
  * On a T4, run it in fp32: an inference from the docs, untested.
* **Numbers** (vendor):
  * InstructTTSEval (English voice design): APS 84.2, DSD 83.2, role-play 71.4, against Qwen3-TTS's 68.4 and Gemini-flash's 80.1.
  * Japanese, MiniMax multilingual set: WER 4.63, speaker similarity 82.8, the best similarity in its table.
* **Change.** A `voxcpm_say.py` wrapper, or a `command` template with two new placeholders: `{ref}`, a designed seed voice kept outside git, and `{style}`, built from `dialogue.instruct_for()`. Each voice in `dialogue.json` gets a design text per language; designed voices set `"pitch": 0`.
* **Gain.** One model gives each character a fixed identity plus per-line direction.
* **Risks.**
  * "Results can vary between runs", so generate 3–5 takes and pick the best automatically (V7).
  * No duration control beyond "faster" or "slower", and no phoneme timings, so lip sync needs the aligner (L7).
  * Japanese voice design and style control are unverified.

### V2. IndexTTS-2.5: the finest emotion control, with a speed control, but a licence with obligations (README and LICENSE fetched)

* **What it is.** bilibili's 0.8B model, released 2026-08-10, for Chinese, English, Japanese, Spanish and Arabic. Timbre and emotion are set separately:
  * the voice comes from a speaker prompt;
  * the emotion from a reference clip, or an 8-value vector `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`, or a Qwen-based reading of the text;
  * `emo_alpha` sets the strength from 0 to 1, and `duration_factor` the speed from 0.5 to 2.0;
  * Japanese reading hints in the form `<上手|じょうず>`.

  Papers: arXiv 2502.05512 and 2506.21619, preprints, not fetched.
* **License ⚠.** The "bilibili Model Use License Agreement" is royalty-free, and commercial use is allowed up to 100M monthly users. But:
  * it counts model outputs as derivative works, whose distributors must print a fixed disclaimer "in the distribution page or accompanying documentation" (clause 4.1(a));
  * it may not be used to improve any AI model;
  * it is governed by PRC law, with the Chinese text prevailing.

  For the film this means a disclaimer in the credits or the video description.
* **Compute.** CUDA only, nothing documented for Mac or CPU. fp32 costs about the same as bf16 on a 4090 (RTF 0.206 against 0.207), so fp32 on a T4 should be fine (inference).
* **Numbers** (vendor, CV3-eval Japanese, WER/similarity): IndexTTS 2.5 5.66/74.6 (its RL version 5.30/75.4), against Qwen3-TTS 5.89/70.2 and VoxCPM2 6.69/72.9. No emotion or MOS figures in the README, and every emotion example is in Chinese.
* **Change.** Map each line's (emotion, intensity, restraint) to the emotion vector and `emo_alpha`: sorrow becomes sad + melancholic, and restraint lowers alpha and adds calm. Let `fit()` re-voice with `duration_factor` instead of `atempo`, and feed `ja_kana` in as reading hints.
* **Risk.** Japanese emotion control is undemonstrated; the licence obligations; Kaggle only.

### V3. Qwen3-TTS: best for *designing* each voice, weak for directing a fixed one (README, LICENSE and mlx-audio docs fetched)

* **Facts.** Released 2026-01-22 in 0.6B and 1.7B, Apache-2.0, 10 languages including Japanese.
  * **Base** models clone a voice from 3 seconds.
  * **CustomVoice** has 9 preset speakers that take an `instruct` direction; the only Japanese one is Ono_Anna ("playful, light, nimble").
  * **VoiceDesign** (1.7B) makes a voice from a description.
  * mlx-audio (MIT) runs all five checkpoints on the Mac, including 6- and 8-bit versions. The 1.7B CustomVoice in 6-bit runs at 20.8 tokens/s in 3.9 GB, about 1.7× real time (arithmetic, hardware not stated).
* **What it means for the docs' plan.** `instruct` exists only for the presets and for VoiceDesign, and "voice cloning is only supported on the Base models", which take no instruct. A designed voice saved as a clone prompt loses its direction. The plan in the docs works only through presets, or through VoiceDesign called per line, where the voice may drift.
* **Best role.** Design each character's seed voice once, natively in each language. Commit only the description, seed and model revision; keep the audio out of git.
* **Numbers** (vendor): Japanese WER 3.82, similarity 0.788 (1.7B Base); InstructTTSEval role-play 68.4. A competitor's table reports WER 36.1 when it clones a Chinese voice into Japanese, so never clone across languages with it.

### V4. Step-Audio-EditX: re-direct a take after it is voiced (README and LICENSE fetched)

* **What it is.** StepFun's 3B audio-editing model. It takes an existing line and changes, over iterative passes:
  * emotion (14 kinds);
  * style (32, including child, older, whisper, murmur, warm, gentle and story);
  * paralinguistics: sigh, inhale, breath, laugh, chuckle, cough;
  * speed.

  Japanese was added on 2025-11-28. Crying is only "planned".
* **License.** Apache-2.0 for the code. **⚠** The weights' licence is on Hugging Face and unverified.
* **Compute.** CUDA, about 12 GB at batch 1 ("16 GB safer"), or 8–10 GB with AWQ 4-bit. It defaults to bf16, so a T4 needs fp16 or AWQ (untested).
* **Numbers** (vendor; the judge is not stated): emotion accuracy, Chinese and English averaged, rises from 55.6% to 74.3% over three edit passes (English alone, 51% to 67%); closed systems score about 75%. Nothing reported for Japanese.
* **Uses.**
  * A breath held at the marked word ("a breath held on 'mother'"), or a murmur, edited into an otherwise good take.
  * **Aging with one identity:** voice Tsumugi at 27, then apply "child" or "older" edits, so she is recognisably the same person at 7, 27 and 87.

### V5. Exact-length lines instead of time-stretching: OmniVoice and others (READMEs fetched)

* **OmniVoice** (k2-fsa / Xiaomi, Apache-2.0, 0.8B; arXiv 2604.00688).
  * Zero-shot speech in 600+ languages, with 36,914 hours of Japanese in training.
  * Voice-design attributes include age (child to elderly) and pitch; tags such as [laughter] and [sigh].
  * `duration=` forces an exact length in seconds. That is what `fit()` needs instead of a 15% `atempo` speed-up.
  * Runs on CUDA or MPS.
  * Caveats: voice design is "trained on Chinese and English data only", and **⚠** the weights' licence and training data are not stated.
* **MOSS-TTS v1.5** (Apache-2.0, 8B, Japanese): `tokens=` sets the duration (12.5 tokens per second) and `[pause 3.2s]` a pause, but it has no emotion control and is too big for a T4.
* **Fun-CosyVoice3-0.5B** (Alibaba, December 2025, Apache-2.0; small enough for a T4):
  * Tags: [breath], [sigh], [laughter], `<strong>` and others; a fixed instruct list ("very soft voice", "very sad"…).
  * It matches human recordings on objective read-speech metrics (English WER 2.24 against 2.14).
  * Japanese input must be katakana. Derive it with `pyopenjtalk.g2p(kana=True)`, which turns the particle は into ワ, not by converting `ja_kana`'s hiragana.
* **Risk.** Forcing a length can make such models pad or re-read words (Irodori-TTS's documentation says so). Check every forced line with ASR (V7).

### V6. The Japanese CPU engines: the only ones that let you fix pitch accent and mora timing

* **VOICEVOX** (engine dual-licensed LGPL-3.0 or proprietary; READMEs, models and character policies fetched).
  * Its AudioQuery exposes global speed, pitch, intonation, volume and pause scales; per accent phrase, the accent position and pauses; per mora, the consonant and vowel with their lengths and pitch. All of it is editable before synthesis.
  * The user dictionary takes `accent_type`, so the names (あかり, つむぎ) can be fixed. And it gives exact mora timing for lip sync (L1).
  * Terms: the voices are usable commercially with a "VOICEVOX:<name>" credit plus each character's own terms (ずんだもん's and ちび式じい's were verified).
  * But all its voices are anime character voices. The only elderly one is an old man (ちび式じい), and no talk voice reads as an old woman. Wrong register for Sayo; usable for Akari, or a child.
* **AivisSpeech** (LGPL-3.0, VOICEVOX-compatible, CPU). Style strength through `intonationScale`, but per-mora pitch and lengths are "unsupported, always 0.0". Its ACML 1.0 model licence allows commercial use; **NC** for ACML-NC models.
* **Style-Bert-VITS2** (AGPL-3.0 code, CPU). Style vectors with a continuous strength. **SA**: models trained on the JVNV corpus inherit CC BY-SA 4.0. The Amitaro voice models allow commercial use with a visible credit.
* **Pitch accent today.** Kokoro's Japanese reader (misaki's default cutlet backend) outputs no accent marks and takes no override, so the pipeline has no lever on Japanese accent at all. Ways to improve OpenJTalk-based readers:
  * pyopenjtalk-plus (MIT) fixes accents and phrase boundaries "on a large scale";
  * marine (Apache-2.0; Interspeech 2022) and tdmelodic (BSD-3; ICASSP 2020).

  No accuracy numbers were reachable.

### V7. Checking delivery automatically: what is licence-clean, and how far to trust it

* **Words and timing: Qwen3-ASR with Qwen3-ForcedAligner-0.6B** (Apache-2.0, 2026-01-29, 11 languages including Japanese; README fetched).
  * Japanese timestamp error is 42.2 ms on MFA-labelled data. Its average of 42.9 ms compares with 129.8 ms for NeMo's aligner and 133.2 ms for WhisperX, and 32.4 ms on human-labelled data. Also in mlx-audio.
  * Uses: character error rate against the line's text (catches kanji misreadings); the length of the pause at a marked word; speaking rate; and timings for lip sync with any engine (L7).
* **Emotion in the voice.**
  * The dimensional model everyone cites, audeering's wav2vec2 MSP-Dim (Wagner et al., *IEEE TPAMI* 2023), is **NC** (CC BY-NC-SA 4.0; commercial use needs audeering's paid product).
  * A realistic level, verified from the Odyssey 2024 challenge baseline (WavLM on MSP-Podcast): CCC 0.58 for arousal, 0.58–0.61 for valence, 0.41 for dominance, and an 8-class F1-macro of 0.31.
  * emotion2vec+ (code MIT) gives 9 classes and no valence or arousal, and its weights' licence is unverified.
  * Step-Audio 2 mini (Apache-2.0) can act as an open "listener" for paralinguistics: 82 on emotion in its own benchmark. It needs 4-bit on a T4.
  * **⚠** No Japanese validation numbers exist for any of these.
* **MOS predictors.** UTMOSv2 (SLT 2024; MIT code) placed first or second on every VoiceMOS 2024 Track 1 metric. **⚠** Its weights' provenance includes SOMOS (CC BY-NC-SA). It was trained on English listening tests, so it judges naturalness, not acting.
* **Verdict.** A CCC around 0.6 means large errors on single lines, and restrained lines sit near neutral. So emotion recognition catches gross misses, mostly through arousal: a lively take of a murmured line, a sad take of a joyful one. It cannot judge held-back sorrow.
* **How to use it.** Rank N takes of the same line; don't pass or fail on it, and calibrate it first on Japanese acted speech (JVNV, for evaluation only).
* **Change.** A new `engine/audio/delivery.py`, called from `voice_shot()`, voices N takes per line, with the take seed in `line_key`. It scores each take:
  * ASR character error rate;
  * the aligned pause at marked words;
  * the valence/arousal distance to the line's point on the circumplex (which `arc.py` already has);
  * speaker similarity to the seed voice;
  * UTMOS.

  It picks the best take and sends the flags to the review sheet.

### V8. Aging a voice: a tape-speed shift makes speakers bigger, not older

* **What `voice.py` does.** `asetrate`, `aresample`, then `atempo`: pitch *and every formant* move together by 2^(s/12), −13% at −2.5 semitones and +30% at +4.5, and WSOLA then restores the duration.
* **Why it fails.** Lower formants sound like a larger speaker, not an older one; +4.5 semitones on an adult voice sounds like a chipmunk. Age lives in voice quality (breathiness, jitter, tremor), in rate and in pauses, and children's formants rise less than their pitch (Lee, Potamianos & Narayanan, *JASA* 1999; Harnsberger et al., *J. Voice* 2008, 2010; from memory). The shift is plausible at ±1–2 semitones, not for an 87-year-old or for 7- and 8-year-olds.
* **Better options.**
  * Design the age in the TTS (Qwen3-TTS VoiceDesign, VoxCPM2, OmniVoice's age attribute, Step-Audio-EditX's child and older edits) and set the pitch shift to 0.
  * If you keep DSP, shift pitch and formants separately (WORLD/pyworld, or Praat through parselmouth, GPL), add a 4–6 Hz tremor (ffmpeg's `vibrato` filter is present on the Mac; `rubberband` is not), and slow the speech in the TTS, not with `atempo`.
  * Voice conversion onto a *designed synthetic* target: RVC (MIT), OpenVoice V2 (MIT, Japanese native), Seed-VC (GPL-3.0; speaker similarity 0.868 against OpenVoice's 0.755 in its own evaluation). A real person's voice needs consent and stays out of the repo.

### V9. What to rule out, or use with care

* **Licence (fetched unless marked).**
  * **NC:** F5-TTS weights (CC BY-NC, through the Emilia data); Fish Audio S2-Pro (the strongest numbers, EmergentTTS-Eval 81.9% overall, but the Fish Audio Research License is non-commercial); Higgs Audio v3; Voxtral TTS; audeering's emotion model; Vox-Profile. From memory: MaskGCT, Spark-TTS, Llasa, XTTS-v2.
  * **⚠** VibeVoice is research only, and its TTS code was removed on 2025-09-05.
  * **⚠** Fish Drama 3's Community License allows commercial use only under USD 500k annual revenue, with a "Built with Fish Audio" credit (and it is 35B, far beyond a T4).
  * **⚠** Chatterbox Multilingual (MIT, Japanese, one "exaggeration" knob, every output watermarked) is "retired research" since August 2026.
* **Weak emotion.** Zonos v0.1 (Apache-2.0, Japanese, an 8-value emotion vector) scores 6.96% on EmergentTTS-Eval's emotions. GPT-SoVITS (MIT) takes its emotion only from a reference clip. EmoSphere-TTS and EmoSphere++ (valence–arousal–dominance control, Interspeech 2024 and *IEEE TAC* 2025) are trained on English and Mandarin and state no licence: a research reference only.
* **Corpora.**
  * The ITA corpus text is public domain (424 sentences, 100 of them emotional; recordings follow their recorders' terms).
  * **SA:** JVNV and JSUT's labels are CC BY-SA 4.0.
  * From memory: JSUT and JVS audio restrict commercial products; JTES and OGVC are research corpora; Hi-Fi-CAPTAIN is **NC**.

### V10. Two small fixes in the existing chain

* **Loudness.** Normalising every line to −18 LUFS makes a whisper as loud as a full line. Normalise per character or scene, and keep a gain offset for quiet deliveries.
* **Trimming.** `trim_silence`'s threshold (0.012) may cut a soft breath at the start or end of a line, which is part of the acting.

### A voice plan per character (licence-safe)

All voices are designed and synthetic: no real person's voice is involved. Drafts stay on Kokoro on the runners. Final lines are voiced on the Mac (mlx-audio or MPS) or on a Kaggle T4 in fp32, 3–5 takes per line ranked by `delivery.py`, and the owner approves. Replace the one-process-per-line `command` engine with a persistent worker: 2B models reload slowly.

| Character | Plan |
| --- | --- |
| Sayo | Design a native Japanese voice (Qwen3-TTS VoiceDesign or VoxCPM2: "a woman in her late seventies, low, warm, slightly husky, unhurried"). Voice each line by VoxCPM2 controllable cloning with the style from `instruct_for` ("quiet, murmured, holding the sorrow back"), plus a Step-Audio-EditX breath at the marked word. A separately designed English voice, as dubs are cast. With its disclaimer accepted: IndexTTS-2.5 with sad + melancholic + calm, strength = intensity scaled down by restraint. |
| Tsumugi, 27 | A designed adult voice: her root identity. |
| Tsumugi, 7 and 87 | Step-Audio-EditX "child" and "older" edits of the 27-year-old voice, or designed if the edits sound wrong; no pitch shift. Laughs from tags ([laughter]) or EditX laugh/giggle. |
| The child, 8 | A designed child voice (VoiceDesign, or OmniVoice's age attribute). |
| Akari | Keep Kokoro with the lantern effect; re-voice the fear (4-38) and tender (5-23) lines with VoxCPM2 from a Kokoro seed clip. |

Credits: none needed for Apache/MIT models; the bilibili disclaimer if IndexTTS is used; "VOICEVOX:<name>" if VOICEVOX is used.

### How close open TTS gets

* **Read speech** matches human recordings on objective metrics (CosyVoice3: English WER 2.24 against 2.14 for the human recordings). For Japanese, the best open models reach WER 2.8–6.7 depending on test set and vendor. No human reference row exists for Japanese, and no human MOS appears in any README that could be read.
* **Emotion, English** (EmergentTTS-Eval, NeurIPS 2025 Datasets & Benchmarks; judged by Gemini-2.5-Pro as win rates against gpt-4o-mini-tts, which counts as 50%):
  * Kokoro 18.0% (paralinguistics 5.9%); Zonos 7.0%; Chatterbox 28.0%; Orpheus 39.1%;
  * Higgs Audio V2 69.3% (licence not checked); Fish S2-Pro 81.9% overall in its own README (**NC**); Gemini-2.5-Flash TTS, a paid service, 97.3%.
* **Directed role-play** (InstructTTSEval): VoxCPM2 71.4, Qwen3-TTS 68.4, Gemini-flash 80.1.
* **Restrained emotion, crying, old voices and children:** no human or automatic numbers exist for any open model, in either language. No verified open engine has a crying control. This is the film's largest gap: for the lines that carry it, a consenting actor is still the studio-grade answer.

## 3. Culture: display rules, Japanese nonverbal behaviour, and who is watching

### What is built

The culture pack ([`engine/cgi/acting/culture.py`](../../engine/cgi/acting/culture.py), `style_bible/culture.json`) plays display rules into every acting sheet, unless a hand-written beat sets the field. Its rules: a child shows joy and wonder openly; elders hold grief in, eyes down; adults mask distress before a child; anger is held in; and *ma*, a held pose after a strong feeling. They cite Ekman & Friesen (1969) and Matsumoto (1990, 2008). Restraint damps the mouth and brows and lets the eyes do more.

The research below supports that core. It adds three things the pack does not model yet: **who is watching** (both the characters in the scene and the audience of each dub), **listening behaviour** (nods and aizuchi), and **ritual** (bows, seiza, the offering).

Almost all the psychology here could only be cited from memory, because journals and DOIs were blocked from this environment. Each item gives its DOI, and the confidence of the recollection is noted where it matters. Check a claim before putting it in a rule's `why`. Model and dataset licences were fetched.

### C1. Japanese and Western viewers read different parts of the face: restraint costs the English dub legibility

* **Evidence (from memory, peer-reviewed).**
  * Japanese viewers weigh the eyes and Americans the mouth when judging emotion (Yuki, Maddux & Masuda, *JESP* 43, 2007, doi:10.1016/j.jesp.2006.02.004).
  * East Asian observers fixate the eyes and confuse fear with surprise and disgust with anger more often (Jack et al., *Current Biology* 19, 2009, doi:10.1016/j.cub.2009.07.051).
  * East Asian mental models of expressions carry intensity in early eye activity, Western ones in brows and mouth (Jack et al., *PNAS* 109, 2012, doi:10.1073/pnas.1200155109).
  * Japanese judgements of a central cartoon figure's emotion shift towards the faces around it; Americans' barely do (Masuda et al., *JPSP* 94, 2008, doi:10.1037/0022-3514.94.3.365).
  * Across cultures, emotions are recognised above chance, with an in-group advantage of about 9 percentage points that shrinks with exposure (Elfenbein & Ambady, *Psychological Bulletin* 128, 2002, doi:10.1037/0033-2909.128.2.203).
* **What it means here.** Restraint played "the anime way", with a still mouth and expressive eyes, is exactly how Japanese viewers decode. It also removes the cues English-speaking viewers rely on most. Sayo in 1-11, 1-14 and 1-24 risks reading as blank or cold in the English dub.
* **Change.** Add a *legibility floor*: at any restraint, keep a small share (start around 25–35%: a proposal here, not a published figure) of the mouth-corner depressor or lip press and of the inner-brow raise. Make it a variant and let the panel (C9) decide. Don't judge a restrained face in a two-shot apart from the other face, since Japanese viewers won't (Masuda 2008).
* **Risk.** Set too high, it undoes the restraint.

### C2. *Ma* is a craft convention, not slow conversation

* **Evidence.** In natural question–answer pairs across ten languages, everyone avoids overlap and long silence; the most common gap is 0–200 ms. Japanese had the shortest mean gap, about 7 ms, against about 236 ms for English and 469 ms for Danish (Stivers et al., *PNAS* 106, 2009, doi:10.1073/pnas.0903616106; from memory, high confidence on 7 and 469 ms). Longer Japanese silences are documented in specific settings, such as first meetings in the CUBE-G German–Japanese corpus and negotiations (from memory, low confidence).
* **Change.** Keep rule 5 (the held pose), and rewrite its `why` as an animation and staging convention (*ma* in the arts), not conversational fact. Don't lengthen gaps in the Japanese dub. Add a review check for both dubs: a reply to a question starts within about 300 ms, unless the sheet writes a *ma* on purpose (1-24, where not answering is the point).

### C3. Listener nods and aizuchi: the biggest missing Japanese behaviour, and there is a CPU model for it (model code-verified)

* **Evidence (from memory, medium confidence on exact rates).**
  * Japanese listeners give backchannels and nods far more often than American English listeners: roughly two to three times as often in casual pairs. They come mid-turn, after phrase-final particles and pauses (Maynard, *Linguistics* 24, 1986 and *J. Pragmatics* 14, 1990; White, *Language in Society* 18, 1989; Clancy et al., *J. Pragmatics* 26, 1996).
  * Speakers nod with particles like ね too (Kita & Ide, *J. Pragmatics* 39, 2007).
  * A rule needing no model: backchannels follow a region of low pitch (Ward & Tsukahara, *J. Pragmatics* 32, 2000).
* **The model.** MaAI (Kyoto University, Kawahara lab; repository fetched 2026-11-29) runs in real time, "even exclusively on CPU".
  * Its Japanese nod models take the speaker's and the listener's audio (2 channels, 16 kHz). They output nod probability at 5–20 Hz and the nod's type (short; long; long with an upswing), amplitude, speed and number of repetitions.
  * A backchannel model times reactive ("un") and emotional ("oh") responses.
  * Papers: Kato, Inoue, Lala, Ochi & Kawahara, ICMI 2025, arXiv 2507.23298; Inoue, Lala, Skantze & Kawahara, NAACL 2025.
* **License.** The code and the `*_kyoto` turn-taking models are MIT. **⚠ The nod and backchannel models' licences are on Hugging Face (blocked here) and unconfirmed. One readme credits "CG-CA Gene (c) 2023 by Nagoya Institute of Technology, Moonshot R&D".** Confirm before any nod it outputs goes into the published film.
* **Change.** A new rule, "a listener nods at the speaker's phrase ends". Its source is either MaAI run on the Japanese dub, or, with no licence risk, rules: nod at phrase-final ね, よ, の and at commas in `ja_kana` (the lip-sync pass already times these), or at low-pitch regions. Turn the result into nod beats, and in the English render retime the same nods to English phrase ends (C8).
* **Gain.** No frozen listener in 1-04, 1-11, 3-22, 4-15/16 and 5-04/05.
* **Risk.** Metronomic nodding reads as robotic or comic, so cap the rate and vary the type. A model trained on attentive adult listeners may overdo it for a 7-year-old.

### C4. Display rules depend on who is present and on status; two current `why`s overreach

* **Evidence (from memory).**
  * Japanese and American students watching a stressful film alone made similar faces; with an experimenter present, the Japanese masked negative feeling with smiles (Ekman 1972; Friesen 1972; book chapter and thesis).
  * Japanese rated showing negative feelings to in-group members as less appropriate than Americans did, but anger towards out-groups and lower-status people as *more* appropriate (Matsumoto 1990, doi:10.1007/BF00995569).
  * Japanese rules allow less anger, contempt and disgust than both North American samples (Safdar et al., *Can. J. Behav. Sci.* 41, 2009, doi:10.1037/a0014387).
  * Anger display rises with status in Japan and falls with status in the US (Park et al., *Emotion* 13, 2013; medium-low confidence).
  * The 32-country study (Matsumoto et al. 2008, doi:10.1177/0022022107311854) surveyed mostly students. It found a universal norm of more expression towards in-groups. Its exact Japan ranking could not be checked.
* **Change.**
  * New `when` keys: `present`/`alone`, read from the scene, not the shot (in 1-24 Sayo is alone in frame but Tsumugi watches from 1-23); `toward` (family, guest, the dead, a stranger); `status` (higher, lower, equal).
  * Re-scope rule 4 to "anger is held in towards family and elders".
  * Re-cite rule 2: its sample was students, not elders (C6).
  * An optional "alone, grief may show" rule would change the film's tone. That is the owner's call.

### C5. The feeling shows first, then it is held

* **Evidence (from memory, medium).** Olympic judo medallists' first reactions, in about the first second, looked alike across cultures. They were reshaped within seconds, more so in collectivist cultures, and silver medallists often gave social (non-Duchenne) smiles (Matsumoto & Willingham, *JPSP* 91, 2006, doi:10.1037/0022-3514.91.3.568; Matsumoto, Willingham & Olide, *Psychological Science* 20, 2009). Brief leaks while masking: Ekman & Friesen 1969.
* **Change.** A new `then.leak` (about 0.3–0.6 s): a strong beat opens at low restraint for a few frames of brow or eye, then ramps to its target restraint.
* **Gain.** Restraint reads as the effort of holding a feeling, not as no feeling. That helps the English audience too (C1).
* **Risk.** Used everywhere, it becomes a tic.

### C6. Gaze, smiles and elders

* **Thinking looks down.** While thinking, Japanese participants looked down, Canadians up, and Trinidadians kept eye contact (McCarthy et al., *JCCP* 37, 2006, doi:10.1177/0022022106292079; context-dependent in the 2008 follow-up). Japanese rated a live face with direct gaze as angrier and less approachable than Finns did (Akechi et al., *PLoS ONE* 8, 2013, doi:10.1371/journal.pone.0059312). In live pairs, British adults looked more at the eyes and mouth, Japanese at the centre of the face (Haensel et al., *Sci. Rep.* 10, 2020, doi:10.1038/s41598-020-58802-0). Add a "thinking looks down" rule; optionally cap mutual gaze in formal, apology and ritual moments. Never apply it to warm family looks: Sayo lifting her eyes to Tsumugi in 1-11 is right.
* **The masking smile is the riskiest cue.** Suppressing emotion costs rapport with Western-values partners more than Asian-values ones (Butler, Lee & Gross, *Emotion* 7, 2007, doi:10.1037/1528-3542.7.1.30). Smiles manage hierarchy more than bond in culturally homogeneous countries (Rychlowska et al., *PNAS* 112, 2015, doi:10.1073/pnas.1413661112). If the pack adds "a small smile over grief before a child", keep the eyes sad and the smile small: mouth-readers will otherwise read happiness, which Yuki 2007 tested directly.
* **Elders.** Older adults report fewer negative emotions and more control across cultures (Gross et al., *Psychology and Aging* 12, 1997, doi:10.1037/0882-7974.12.4.590). Wrinkles make neutral old faces read sadder or angrier and lower decoding accuracy (Fölster, Hess & Werheid, *Front. Psychol.* 5, 2014, doi:10.3389/fpsyg.2014.00030). Restraint 0.8 plus eyes down on every sad beat can read as depression across a chapter. Add a faint warmth baseline (mouth corners up about 0.1) on an elder's neutral beats. Make old Tsumugi ("amused, very sure") an exception to the elder rule.

### C7. Bows, seiza and the offering: codified etiquette, no measured motion data

* **What exists.** Etiquette sources, not experiments, all from memory:
  * standing bows are about 15° (*eshaku*), 30° (*keirei*) and 45° or more (*saikeirei*); seated bows (*zarei*) put the hands on the floor;
  * words come before the bow (語先後礼): go down steadily, pause, rise more slowly; the junior bows deeper and longer and rises last;
  * at a butsudan or a meal set for someone absent: seiza, palms together, a small seated bow before and after, both hands for each dish.
  * Ethnography: R. J. Smith, *Ancestor Worship in Contemporary Japan*, Stanford UP, 1974.
  * No kinematic study of bowing was found.
* **Change.** A `bow` effect (depth by status and occasion, seated or not, words first, down/hold/up times) and `speech_act`/`setting` conditions. Take the timing from the owner's own captured bow (the Live Link Face head pitch), not invented numbers. Akari's light can bow the same way: dim, hold, brighten more slowly.
* **Gain.** Correct ritual in 1-21–1-26, 2-18–2-20 (tōrō nagashi), 5-03 and 5-22, the scenes Japanese viewers will judge hardest.
* **Risk.** High if bows are scattered as decoration to signal "Japan".

### C8. Two dubs: fit the words to the body, not the body to the words

Dubbing theory asks the translation to agree with visible gestures ("kinesic synchrony", Chaume 2004). The in-group advantage shrinks with exposure, so anime-literate English viewers should read the Japanese performance better than general audiences do (Elfenbein & Ambady 2002). A small study found Americans could tell Japanese from Japanese-American posers by their expressions alone (Marsh, Elfenbein & Ambady, *Psychological Science*, 2003; from memory). No study of re-acting an animation per dub was found.

**Recommendation.** Keep one performance, since the characters are Japanese in both dubs. Per language, retime only nods, reactions and word-anchored beats to that dub's phrase ends (see L5 in the lip-sync section), and let the panel decide whether the English dub needs the legibility floor (C1).

### C9. Checking culture: deterministic checks, plus a small human panel

**Deterministic checks for the review sheet** (CPU):
* nods against particle times (or MaAI peaks), within ±0.3 s, and a nod-rate band per listener;
* answer gaps per dub;
* bows only on speech acts or rituals, words before the bow, the junior deeper and longer;
* "thinking" beats looking up;
* elder neutral beats with restraint ≥ 0.8;
* a legibility proxy: restraint ≥ 0.8 with no other cue (hands, hold, gaze shift, line);
* a stereotype budget: the share of each character's beats changed by culture rules.

Don't use facial-expression classifiers as judges of culture: they are trained mostly on Western faces and are out of domain on toon faces (see the emotion section). An LLM reviewing frames can screen with a checklist, but LLMs carry a measured Western bias (Tao et al., *PNAS Nexus*, 2024; from memory). It is a screen, not a judge.

**A small panel** (the only real test of cultural nuance):
* **Hypotheses.** H1: the pack raises Japanese viewers' sense of authenticity. H2: it lowers non-Japanese viewers' recognition or perceived intensity. H3: the legibility floor recovers H2 without hurting H1.
* **Raters.** Group J: native Japanese adults raised in Japan, ideally five or more over 60. Group E: English-native adults not raised in Japan, with anime exposure recorded. Pilot with 20 per group; 12 is the minimum; 30+ per group to test the group × version interaction.
* **Stimuli.** About 16 clips of 4–6 s (e.g. 1-04, 1-05, 1-11, 1-14, 1-22, 1-24, 1-26, 3-22, 4-15, 5-05), each in three versions: pack off, pack on, pack on with the floor. A silent block, then a block in the rater's own dub. Latin-square order, two catch trials, about 20 minutes.
* **Measures.** Forced-choice emotion (7 + "other"); displayed and felt intensity (1–7); "natural for these people" (1–7); A/B preference; and an open question: "anything wrong, exaggerated or stereotyped?". Have the Japanese labels checked by a native speaker ("tenderness" has no exact equivalent).
* **Analysis.** ICC(2,1) and ICC(2,k), two-way random, absolute agreement, with 95% CIs; Krippendorff's α (nominal) on labels; ordinal mixed models of rating by version × group, with rater and clip as random effects.
* **Targets.**
  * ICC(2,k) ≥ 0.75 on clip means. The usual bands are below 0.50 poor, 0.50–0.75 moderate, 0.75–0.90 good, above 0.90 excellent: verified in pingouin's `intraclass_corr` docstring, after Koo & Li 2016.
  * α ≥ 0.667 on clear beats: 0.800 is the usual minimum (verified in the fast-krippendorff README), and 0.667 is the threshold for tentative conclusions (Krippendorff 2004, from memory). Low α on restrained beats is itself a finding.
  * A clip fails if fewer than 40% of either group pick the intended emotion family, or Group J's naturalness mean is below 4.
* **Rater numbers** (Spearman–Brown, k = R(1−r)/(r(1−R))):

  | Single-rater ICC (r) | Raters for clip means at 0.75 | at 0.80 |
  | --- | --- | --- |
  | 0.2 | 12 | 16 |
  | 0.3 | 7 | 10 |
  | 0.4 | 5 | 6 |

* **Power** (two-sided α = .05, 80%).
  * Version effect within raters: 20 raters detect d ≈ 0.66; 34 detect 0.5.
  * Group × version interaction: 20 per group detect d ≈ 0.9; 64 per group detect 0.5.
  * Per-clip accuracy has a 95% CI of about ±21 points at n = 20 and ±15 at n = 40.
* **Cost** (the owner's choice; prices from memory, unverified).
  * Prolific: about US$200–250 for 40 raters × 20 minutes, but its Japanese pool may be small.
  * Japanese crowd platforms (CrowdWorks, Lancers, Yahoo! Crowdsourcing): roughly ¥10,000–15,000 for 20 raters.
  * Free: volunteers through an unlisted video and a form.
  * Keep raw responses out of the public repo. Chapter 2 depicts an atomic blast followed by tōrō nagashi: give Japanese raters a content warning, and ask about 2-08–2-22 specifically.

### Proposed culture-pack additions

Give every rule an `evidence` grade (experiment, survey, etiquette or craft), so the owner can tell science from convention; `problems()` can validate it.

```json
{"name": "a listener nods at the speaker's phrase ends", "when": {"listening": true},
 "then": {"nods": {"source": "particles", "types": ["short", "long", "long_p"], "min_gap": 0.8}},
 "evidence": "experiment", "why": "Maynard 1986, 1990; Clancy et al. 1996; Kita & Ide 2007"}
{"name": "thinking looks down", "when": {"thinking": true, "age": [6, 120]}, "then": {"gaze": "down"},
 "evidence": "experiment", "why": "McCarthy et al. 2006, 2008"}
{"name": "the feeling shows, then is held", "when": {"emotion": ["sorrow", "fear", "surprise"], "intensity": [0.5, 1], "age": [13, 120]},
 "then": {"leak": 0.4}, "evidence": "experiment", "why": "Matsumoto & Willingham 2006; Matsumoto et al. 2009"}
{"name": "anger is held in towards family and elders", "when": {"emotion": ["anger"], "toward": ["family"], "status": ["equal", "higher"]},
 "then": {"restraint_min": 0.6, "intensity_scale": 0.8}, "evidence": "survey", "why": "Safdar et al. 2009; Matsumoto 1990; Park et al. 2013"}
{"name": "an elder's neutral face keeps warmth", "when": {"emotion": ["neutral"], "age": [60, 120]},
 "then": {"baseline_smile": 0.1}, "evidence": "experiment", "why": "Fölster, Hess & Werheid 2014"}
{"name": "words first, then the bow", "when": {"speech_act": ["greeting", "thanks", "apology", "offering"]},
 "then": {"bow": {"depth": "by_status", "after_words": true}}, "evidence": "etiquette", "why": "語先後礼"}
{"name": "at an offering: seiza, both hands, slow", "when": {"setting": ["offering", "ritual"]},
 "then": {"posture": "seiza", "tempo": 1.3, "gaze": "down", "bow": {"seated": true, "depth": 15}, "hold_min": 0.6},
 "evidence": "etiquette", "why": "Smith 1974"}
```

**Code.**
* `culture.py`'s `WHEN` gains `present`, `alone`, `toward`, `status`, `setting`, `listening`, `speech_act`, `thinking` and `language`. `THEN` gains `leak`, `smile_mask`, `baseline_smile`, `bow`, `nods`, `posture` and `tempo`, with matching `OWNS` and `Beat` fields.
* `listening` and `speech_act` come from `dialogue.json` (lines ending です/ます mark polite register); `alone` and `present` come from the scene.

### Datasets and models: what a published film may use

* **Clean today.** MaAI's code and its `*_kyoto` turn-taking models (MIT), and the particle or pitch rules, which need no model at all.
* **Unconfirmed.** MaAI's nod and backchannel models (licence on Hugging Face, blocked here).
* **Flagged** (verified on their repositories unless marked):
  * BEAT: 76 h, 30 speakers, 8 emotions, but only 2 h of Japanese, from speakers who also recorded English. Code is Apache-2.0; the dataset licence isn't on its README, so treat it as research-only until confirmed. BEAT2 uses SMPL-X/FLAME, whose model licences are non-commercial (from memory).
  * Meta's Seamless Interaction: 4,000+ h, **NC** (CC BY-NC 4.0).
  * J-Moshi, a full-duplex Japanese dialogue model with aizuchi: **NC** (CC BY-NC 4.0; Ohashi et al., arXiv 2506.02979).
  * Bandai Namco Research Motion: three professional actors, BVH, **NC** (CC BY-NC 4.0).
  * AIST++: no licence on its README; its SMPL parameters fall under SMPL's licence.
  * Research-only or paid (from memory): CEJC (NINJAL, paid), Hazumi (NII IDR, by application), JAFFE (**NC**), ATR DB99 and JACFEE (paid).
* **Nothing measured exists** for bow kinematics, for cross-cultural recognition of manga emotion symbols (catalogued by Cohn & Ehly, *J. Pragmatics* 92, 2016), or for how Japanese and Western viewers read anime faces specifically. Masuda 2008's cartoon figures and Koda et al.'s avatar studies (*AI & Society* 24, 2009; Koda & Ruttkay, IVA 2009: Japanese weigh avatars' eyes, Hungarians the mouth) are the closest.
* **Culture-aware agents.** CUBE-G found smaller, less forceful Japanese gestures and different pauses and posture. Agents built from that corpus were preferred by their own culture's viewers for some behaviours only (Endrass, André, Rehm & Nakano, *JAAMAS* 27, 2013; from memory). The studies used tens of student raters per country, and their effect sizes could not be recovered here. Recommendation: no manga symbols beyond tears and blush.

## 4. Lip sync in two languages

### What is built

[`engine/audio/lipsync.py`](../../engine/audio/lipsync.py) draws kuchipaku from each line's audio and text: one of five vowel shapes per syllable (Japanese from the `ja_kana` reading, English from spelling), bilabial closures for m, b, p and ん, timing from loudness peaks in the 500 Hz–3 kHz vowel band (de Jong & Wempe 2009), three openness steps held on twos, the picture one frame ahead of the sound, and a check of every phrase edge and closure against ITU-R BT.1359 (+45 ms sound first / −125 ms picture first). Each language gets its own mouths and its own render of every on-screen speaking shot. While someone speaks, the flap curves replace the mouth outright ([`engine/cgi/plan.py`](../../engine/cgi/plan.py), `overlay_talk`), and openness is scaled to each line's own 90th-percentile loudness.

That design is sound: the timing already passes the broadcast limits on test speech (README). What can still improve is **which shape is drawn**, **how big it is**, and **what else in the shot has to move with the words in the dub**.

### L1. The voice engine already knows the timing and the phonemes: use them (code-verified)

* **What.** Kokoro-82M returns, for every language, a predicted duration per input phoneme (`Result.pred_dur`; one unit = 600 samples at 24 kHz = 25 ms; every phoneme gets at least one unit; durations are divided by `speed`), and for English also per-word `start_ts`/`end_ts`. Japanese gets no word timestamps, but its `pred_dur` lines up with its phoneme string (each character mapped through the vocabulary, unknown ones dropped, a 0 token added at each end). The repo's [`kokoro_say.py`](../../engine/audio/tts/kokoro_say.py) already iterates `for _graphemes, _phonemes, audio in pipe(...)` and throws the phonemes away. VOICEVOX's `AudioQuery` gives every mora's consonant and vowel phoneme with its length in seconds, synthesized on a 93.75 frames/s grid (10.7 ms), a pitch that is 0 for devoiced mora tails, and pause moras; all of them can be edited before synthesis.
* **Sources.** `hexgrad/kokoro` `kokoro/pipeline.py` (`MAGIC_DIVISOR = 80`, timestamps only `if self.lang_code in 'ab'`) and `kokoro/model.py` (`pred_dur = torch.round(duration).clamp(min=1)`, `duration = ... / speed`), main branch, fetched 2026-11-29: code, not a paper. `VOICEVOX/voicevox_engine` `tts_pipeline/model.py` (Mora: text, consonant, consonant_length, vowel, vowel_length, pitch; AccentPhrase: moras, accent, pause_mora, is_interrogative) and `tts_pipeline/tts_engine.py` (`FRAMERATE = 93.75  # 24000 / 256`; unvoiced mora tails get `f0 = 0`), fetched 2026-11-29.
* **License.** Kokoro and misaki: Apache 2.0 (LICENSE files fetched). VOICEVOX: see the voice section (engine and per-character terms).
* **Compute.** Nothing new: the same CPU runners.
* **Change.** `kokoro_say.py` writes a sidecar JSON with the phonemes and durations of each sentence (and the 0.12 s breaths it inserts). [`voice.py`](../../engine/audio/voice.py) carries the times through its own steps: `trim_silence` shifts them, the pitch treatment keeps duration (`asetrate` + `atempo`), `tempo` divides them by its factor. `lipsync.py` gains a path that draws the five shapes and closures from known phoneme spans, keeping the loudness method for engines that give no timing. `sync_report` stays as it is: it still checks the result against the audio, independently.
* **Expected gain.** Vowel identity from the engine's own G2P instead of spelling. A hand check of the 101 distinct English words in `dialogue.json` against dictionary pronunciations found about 37 whose spelling rule gives a different anime vowel (I, you, your, we, me, she, be, to, who, now, how, come, some, sun, made, came, mother, another, water, warm, white, rice, find, soup, new…), several among the most frequent words; misaki's English G2P reads words from gold/silver pronunciation dictionaries with a neural fallback (`misaki/en.py`, fetched). Timing becomes exact by construction, to 25 ms (Kokoro) or 10.7 ms (VOICEVOX), instead of estimated from loudness peaks; fast speech and devoiced syllables no longer confuse the peak count. And the Japanese mouth follows what Kokoro actually said: today Kokoro reads the kanji line itself while the mouth is drawn from `ja_kana`, so a misreading by the TTS silently desyncs the two.
* **Risk.** The `pred_dur` alignment must follow Kokoro's filtering of unknown characters exactly (two boundary tokens, dropped symbols); misaki's Japanese output also carries pitch marks that must be skipped; `atempo` (WSOLA) moves sounds locally by a few ms. All testable on the existing synthetic-speech tests.

### L2. Read Japanese as it is pronounced: long vowels, devoicing, a flat U (code-verified tools; phonetics from memory)

* **What.** The kana table draws written vowels, not spoken ones. Run offline on the repo's own code: ありがとう → A I A O **U**, せんせい → E E **I**, きょう → O **U**, おとうさん → O O **U** A, where speech has one long vowel ([oː], [eː]). About five such words are in the script (ほんとうに, かんせい, ように, たいよう…). And Tokyo Japanese devoices high vowels between voiceless consonants and at phrase ends (です, ました, した); the table opens a U or I there. A count over the 24 lines with kana finds about 28 likely devoicing sites (した, でした, おすき, おつきさま, うめぼし, きゃくさん, います…). Japanese /u/ is also compressed ([ɯ]), not protruded like English /uː/.
* **Sources.** Open JTalk through `pyopenjtalk` (MIT; Open JTalk modified BSD; README fetched 2026-11-29) returns the pronunciation in katakana (`kana=True`, with ー for long vowels). Its phone set writes devoiced vowels in upper case. VOICEVOX's phoneme table, built on the same Open JTalk phones, lists "A", "E", "I", "O", "U" as the unvoiced vowels, with `cl` for っ, `N` for ん and `pau` for pauses (`voicevox_engine/tts_pipeline/phoneme.py`, `_UNVOICED_MORA_TAIL_PHONEMES`, fetched). ESPnet's tokenizer lower-cases `AEIOU` with the comment "deal unvoiced vowels as normal vowels" (`espnet2/text/phoneme_tokenizer.py`, fetched). pyopenjtalk is already installed with `misaki[ja]`, which imports it (`misaki/ja.py`, fetched; misaki's own phonemes keep long vowels as ː but drop devoicing). Devoicing rates (roughly 80–90% in the canonical environment, Maekawa & Kikuchi 2005, corpus study of the CSJ) and the compressed /u/ (Okada 1999, *Handbook of the IPA*) are from memory: domains blocked, verify.
* **Change.** In `syllables_ja`, read the phonemes of `ja_kana` from pyopenjtalk: a long vowel holds its shape; a devoiced vowel gets a small, nearly closed shape and no flap of its own; a per-language U (`Fcl_MTH_U` flatter for Japanese). Also compare `pyopenjtalk.g2p(ja, kana=True)` with `ja_kana` and Kokoro's phonemes, and list mismatches in the review sheet: they are reading mistakes, either in the sheet or in the TTS.
* **Gain.** Fewer wrong shapes on the words viewers watch most (sentence endings: です, ます, ました); robust timing where syllables are silent. **Risk:** Open JTalk misreads some names and kanji, so `ja_kana` stays the authority; devoicing varies by speaker and speed, and VOICEVOX's unvoiced flags or Kokoro's durations are the better evidence per line.

### L3. Five vowels on twos is already richer than TV anime; don't add visemes

* Japanese TV anime has long animated mouths with three drawings (closed, half, open), often on threes, drawn before the voices are recorded; actors fit their delivery to the drawn flaps (*afureko*), and English dubs of anime adapt their scripts to Japanese flaps. Full viseme sets (Preston Blair's 9–10 shapes, Oculus's 15, cloud TTS's ~22) come from prescored Western animation and realistic heads. VRM 1.0 standardises exactly five lip-sync presets (`aa`, `ih`, `ou`, `ee`, `oh`, procedural, with `overrideMouth` for expressions) — verified in the spec (`vrm-c/vrm-specification`, `expressions.md`, fetched). The production history (three-drawing kuchipaku, afureko, the rare prescored film) is from memory and books, not fetched.
* **Implication.** The pipeline's five shapes plus closures, per language, is above the anime norm; every English dub of an anime moves Japanese lips. The gains are in the correctness of the five (L1, L2) and in their size (L4), not in more shapes.
* **Threes for speech: no.** With exact timing, holding mouths on threes would quantize changes by up to two frames (83 ms). That is inside the picture-first limit (125 ms) but outside the sound-first one (45 ms) whenever a change lands late. Keep speech on twos with the one-frame lead, as built; threes suit held acting, not flaps.

### L4. Jaw and lips apart (JALI): let restraint and intensity reach the speaking mouth

* **What.** JALI (Edwards, Landreth, Fiume & Singh, *ACM TOG* 35(4), SIGGRAPH 2016; peer-reviewed; from memory) drives speech with two independent controls, jaw and lip, which span mumbled to over-enunciated speech from the same phonemes. The model is sold by JALI Inc.; the idea is free.
* **The gap it fills.** Here, flaps replace the mouth while someone speaks and openness is relative to the line's own loudest parts, so Sayo's murmured, restraint-0.85 lines open as wide as a child's laugh. Restraint changes her brows, eyes and tears, but never the mouth that is talking.
* **Change.** In `lipsync.mouth` (or `plan.overlay_talk`), scale the open level by a jaw factor from the line's `intensity` and `restraint` (for example 0.45 + 0.55 × intensity, times 1 − 0.5 × restraint), keep the vowel shape and every closure, and floor it by framing so a WIDE shot still reads. Anime plays quiet, held-in lines with small mouths.
* **Gain.** Restraint shows in speech too, which is where the film's key lines are. **Risk:** too small reads as no sync at all; tune on one close-up.

### L5. A dub is more than lips: kinesic synchrony across languages

* **What.** Translation studies split dubbing synchrony into lip (phonetic) synchrony, isochrony (the utterance's length) and kinesic synchrony (gestures and looks that fall on the right words) (Chaume 2004, "Synchronization in dubbing: a translational approach", in *Topics in Audiovisual Translation*, John Benjamins; from memory). A large study of professional dubs found that human dubbers relax isochrony and lip sync far more than automatic-dubbing research assumes (Brannon, Virkar & Thompson, *TACL* 2023, "Dubbing in practice"; from memory, verify).
* **The gap.** Each language has its own lips here, but the acting beats are timed once, in seconds. In 1-11 (6 s), Sayo's two Japanese lines are 39 morae against 13 English words. At her speed of 0.86, an estimated 6–7 morae a second, they are about as long as the shot, so `fit()` will pull them earlier and may speed them up. Her held breath (beat at 1.2 s, on "mother") and her eye-lift (2.6 s, meant for "So we made it better" / だから) then land on other words in the Japanese dub. This is an estimate: Kokoro's Japanese rate was not measured here.
* **Change.** Let a beat anchor to a word: `"cue": {"line": 1, "word": "better", "ja": "だから"}`, resolved per language from the TTS timings (L1). Dubbed shots are already rendered once per language, so each can carry its own beat times. Keep lines inside the shot with duration-aware TTS (see the voice section) rather than speed-ups.
* **Gain.** The dub's looks and breaths fall where they mean something. **Risk:** small; a beat with no cue keeps its seconds.

### L6. Measuring sync: keep the analytic check, don't trust SyncNet on anime, add a shape check

**The limits viewers notice** (all from memory: itu.int, tech.ebu.ch and the journals were blocked from this environment):

| Source | Sound first (audio leads) | Picture first (audio lags) | Notes |
| --- | --- | --- | --- |
| ITU-R BT.1359-1 (1998), detectability | 45 ms | 125 ms | the repo's limits |
| ITU-R BT.1359-1, acceptability | 90 ms | 185 ms | |
| EBU R37 (2007), end-to-end tolerance | 40 ms | 60 ms | broadcast chain |
| ATSC IS-191 (2003) | 15 ms | 45 ms | at the encoder input |
| Steinmetz, *IEEE JSAC* 14(1), 1996 | ±80 ms judged "in sync" for head-and-shoulders | | more tolerance at wider framing |
| Dixon & Spitz, *Perception* 9, 1980 | 131 ms | 258 ms | mean detection, speech |
| van Wassenhove et al., *Neuropsychologia* 45, 2007 | ~30 ms | ~170 ms | McGurk integration window |

In natural speech the mouth often moves before the voice at phrase starts (Chandrasekaran et al., *PLoS Comput Biol* 2009: 100–300 ms), but across all events the asynchrony ranges from small audio lead to large audio lag (Schwartz & Savariaux, *PLoS Comput Biol* 2014). Both support the built one-frame lead. All of these were measured with live-action faces. No study was found on tolerance for few-shape anime mouths; habituation to afureko suggests anime viewers tolerate more, but that is unmeasured.

**SyncNet and LSE-C/LSE-D.** SyncNet (Chung & Zisserman, ACCV 2016 workshop; code MIT) is the basis of the standard lip-sync metrics. Its code assumes 25 fps video and 16 kHz audio, searches offsets in whole frames (±10 by default in `calc_pdist`), and computes confidence as the median minus the minimum audio-visual distance (`SyncNetInstance.py`, fetched). LSE-D and LSE-C (Prajwal et al., ACM MM 2020, Wav2Lip) are that distance and confidence. Typical real LRS2 video scores about 6.7 and 7.8 (from memory), and Wav2Lip, trained against a SyncNet, scores about as well or better than real video, so the metric can be gamed. It was trained on BBC footage of real faces: there is no evidence it reads drawn anime mouths, and its one-frame (40 ms) step is as coarse as the 45 ms threshold. Wav2Lip's repo states its models are for "personal/research/non-commercial purposes" only (fetched); the SyncNet weights inherit research-only data terms. LatentSync's retrained SyncNet reaches 94% accuracy on VoxCeleb2 and HDTF (README, fetched), still on real faces. PEAVS (Amazon, 2024), a metric trained on viewers' sync ratings, is reported to agree with people better than SyncNet does (from memory, not fetched); it too was trained on real faces.

**What to add instead.**
1. **A shape check.** For Kokoro and VOICEVOX lines, the TTS phonemes are the ground truth: check that each syllable's drawn vowel is its phoneme's. For other engines, classify each syllable's vowel from the audio (F1/F2 by LPC separates the five Japanese vowels well; or MFCC templates as uLipSync does) and compare. Add `shape_ok` to `sync_report`. Pure Python, CPU.
2. **Framing-aware limits.** Keep the ITU limits for CU/ECU/MCU, where the face is large; report, but don't fail, small misses in MS and wider shots (Steinmetz 1996).
3. **A post-finish check.** The AI finish as configured does not keep the mouth (look section, K1): the depth guide carries no mouth, and the 24 → 16 → 24 fps round trip moves a third of mouth changes by a frame (simulated here; drawings are kept, but holds become 1, 2 and 3 frames). Measure mouth openness in the finished frames at the known mouth position against the plan's mouth matte; correlation and lag are the test (K2, M2).

### L7. For engines that give no timing: free aligners (code-verified)

* **Qwen3-ForcedAligner-0.6B** (Apache-2.0, 2026-01-29; README fetched by the voice research). Reported Japanese timestamp error is 42.2 ms, and its average across languages is 42.9 ms, against 129.8 ms for NeMo's aligner and 133.2 ms for WhisperX (vendor figures). It also runs in mlx-audio on the Mac. It is the best aligner found, but a mean error of about 43 ms is the size of the 45 ms threshold itself. That is why the TTS's own durations (L1) are preferred, and the aligner serves engines without them (VoxCPM2, Qwen3-TTS, IndexTTS, a cast actor) and the checks.
* **WhisperX** (BSD-2-Clause, LICENSE fetched): wav2vec2 forced alignment after Whisper. Japanese uses `jonatasgrosman/wav2vec2-large-xlsr-53-japanese`, aligned per character (`alignment.py`, fetched); English uses torchaudio's `WAV2VEC2_ASR_BASE_960H`. The Japanese model's licence and training-data terms are from memory; its card was blocked.
* **Montreal Forced Aligner** (MIT, LICENSE fetched): phone-level alignment; its Japanese model and that model's license could not be checked (docs blocked).
* **Rhubarb Lip Sync** (MIT, fetched): Preston Blair shapes A–H and X; a PocketSphinx recognizer for English and a language-independent phonetic recognizer; dialogue text improves it. Its shapes map onto anime's (A closed; B, C to I/E; D to A; E, F to O/U).
* **uLipSync** (MIT, fetched): per-voice MFCC templates for A I U E O N, calibrated from the voice itself, baked offline, VRM 0.x and 1.0 supported. Unity, but the method ports to Python.

These matter only for directed-TTS engines or a cast actor. The energy method already gets the timing; what the aligners add is vowel identity.

### L8. Full-face speech for close-ups

Audio2Face-3D can move brows, lids and eyes with the voice (emotion section, E4), but its continuous mouth would fight the kuchipaku. Keep the drawn mouth, and take only the upper face from it.

## 5. Look: the toon render, and what the AI finish does to faces

### What is built

Blender EEVEE renders every shot natively in 4K ([`toon.py`](../../engine/cgi/render/blender/toon.py)).
* **Shading.** Diffuse light read back by Shader to RGB, cut into three flat bands, multiplied by the base colour, keeping the light's hue, plus a rim.
* **Ink.** Inverted-hull lines at a constant screen width.
* **Faces.** Drawn flat on a sphere head as unlit parts that are never outlined ([`anime.py`](../../engine/cgi/render/blender/anime.py)). Characters cast no shadow on themselves.
* **The AI finish** ([README](../../README.md#the-ai-finish), worker `WanFinish`, `engines.ai_finish` in `config.json`) repaints a shot with Wan VACE, guided by a depth or lines pass ([`guides.py`](../../engine/cgi/render/blender/guides.py)) plus up to two reference stills, in chained 81-frame clips at 16 fps. It is meant to keep camera, staging, timing and lip sync. Dubs never use it.

### K1. As configured, the finish cannot hold mouths, eyes or timing (repo audit, partly re-checked here)

* **The depth guide carries no face.**
  * The face parts sit about 1.5 mm off the skin (0.006 head heights, `anime.py`). In a medium shot (face 2.35 m away, near 2.1 m, far 6 m) the mouth differs from the skin by **0.23 of one 8-bit grey level**.
  * With `control: depth`, the model invents the mouth, eyes and brows.
* **The lines guide blurs them.** Every unlit face part is drawn plain white, so each eye becomes one white blob (no iris, gaze or catchlight), and blush, tears and nose ticks become blobs too.
* **The mouth is below the model's grid.** Wan's VAE compresses 8× in space and 4× in time, and the transformer's patch is 2×2. One model token is 16×16 px over 4 frames, and one latent frame at 16 fps lasts 250 ms, against mouth holds of 83 ms (`autoencoder_kl_wan.py`, `transformer_wan_vace.py` in diffusers, fetched). The widest-open mouth measures:

  | Framing | 480p | 720p | 4K render |
  | --- | --- | --- | --- |
  | CU | 21–24 px | 31–36 px | ~93–107 px |
  | MS | 7–8 px (about one VAE cell) | 10–12 px | 31–36 px |
  | MLS | 4–4.5 px | 6–7 px | 17–20 px |

  The other vowels are about half as tall.
* **The frame-rate round trip.** The worker resamples the 24 fps guide to 16 fps (`guide_frames`, ffmpeg `fps=16`), and assembly re-times it to 24 by repeating frames (`assemble._norm`, `-r 24`). Simulated here on a mouth held on twos: every drawing survives, but **a third of the mouth changes move by one frame (41.7 ms)**, and holds become 1, 2 and 3 frames in equal numbers. The timing stays inside ITU-R BT.1359, but the drawn cadence stutters.
* **The style prompt works against the face.** `engines.ai_finish.style` asks for "3D CGI… subsurface-lit skin, physically based materials, soft global illumination". That pushes drawn anime eyes and mouths toward sculpted ones.
* **So the README's "lip sync stays exactly as rendered" does not hold for the depth guide, and holds only weakly for the lines guide.** These are geometric and arithmetic results, not GPU measurements: the 1-05 finish test should confirm them.

### K2. Layer the face, as anime cels do: the finish never paints the face parts, and each language's mouth is composited back exactly (the strongest look finding)

* **The tools exist (verified).**
  * diffusers' `WanVACEPipeline` splits its input as `inactive = video * (1 - mask)`, `reactive = video * mask`: "black areas in the mask indicate conditioning regions, while white areas indicate regions for generation". In time, the mask is resized nearest-exact to one value per latent frame (`pipeline_wan_vace.py`, fetched and re-checked here).
  * The community front end Wan2GP documents depth plus a mask in practice: "black mask areas are kept as-is", and "depth instead of inpainting keeps geometry closer to the original" (`deepbeepmeep/Wan2GP` `docs/VACE.md`, November 2026).
  * Blender 5.3's compositor has Cryptomatte, ID Mask, Mask To SDF and Anti-Aliasing nodes.
* **Evidence that faces need their own path.**
  * Wan-Animate does not trust whole-frame conditioning for expressions. It feeds a separate face video of 512 px crops, encoded to a 20-number motion code per frame and injected after every fifth transformer block (`transformer_wan_animate.py`, fetched).
  * LatentSync 1.6 was retrained at 512×512 "to mitigate the blurriness problem".
  * MuseTalk's README says "lip shape and color" are not well preserved.
* **The recipe.**
  1. **New passes in `guides.py`, at the finish's own frame rate:** a face-parts matte (unlit parts white, occluders black); a mouth matte per language; a *no-mouth* beauty pass (mouth hidden, the skin showing); EEVEE's motion-vector pass; and a fixed lines pass (K5).
  2. **A keep-region:** the eyes, brows and lids plus the union of every mouth shape over the shot *and all languages*, dilated 8 px at finish resolution and unioned over each 4-frame latent group.
  3. **The VACE input:** the guide everywhere except the keep-region, which shows the no-mouth beauty pixels. The mask is 1 outside the keep-region and 0 inside.
  4. **The composite**, after Real-ESRGAN to 4K:
     * fit a per-channel gain and offset from render to finish on a skin ring 3–12 px around the face parts, smoothed over ±6 frames;
     * apply it to the native-4K face-part layer and composite that over the finish with the anti-aliased matte;
     * then composite **each language's own mouth**.
  5. **The style:** an anime cel or painted look that suits flat drawn parts, not "subsurface-lit, physically based".
* **Change.** `guides.py` (the passes); `WanFinish` (the masked input); a post-step after the upscale (the composite); and `assemble.py`, where `fin = None if dub else …` becomes "the finish plus this language's mouth layer".
* **Gain.**
  * Eyes, blinks, gaze, and mouth shape and timing are **exact by construction**: correlation 1, lag 0.
  * The dubs can use the finish too, so one GPU pass serves both languages.
* **Risks.**
  * Feeding the render's own RGB inside the keep-region with depth elsewhere is what Wan2GP does. It is not confirmed as a case VACE was trained on, so test it.
  * A seam appears if the finish's style drifts far from flat drawn parts; that is why the style prompt must change.
  * VRM models have mouth geometry and textured faces, so their mattes must come from materials.

### K3. Blender 5.3 ships per-light shading in materials: the cheapest look upgrade (verified in source)

* **What it is.** The `blender-v5.3-release` source lists four new shader nodes, none of them present in 5.0–5.2 (re-checked here in `source/blender/nodes/shader/CMakeLists.txt`):
  * **Light Accumulation:** "adds the result of all the evaluated lights and stores each input into its respective Compositing Pass".
  * **Light Evaluation:** inputs Position, **Normal** and Roughness; outputs Factor, Mask, Direction and Distance.
  * **Light Info:** light colour, power and position.
  * **Shadow Raycast:** position and softness in, shadow colour out.

  Shader to RGB is still there. EEVEE has light and shadow linking: present in the 4.5 and 5.3 sources, absent from 4.2's, which was the first EEVEE Next release (the renderer rewritten in Blender 4.2 LTS, July 2024, from memory). The docs' marketing name, "Material Lighting nodes", could not be checked (the release notes were blocked); the substance holds. Only an EEVEE implementation was seen, none for Cycles.
* **Change in `toon.py`.**
  * Build each light's band and colour inside a Light Accumulation zone.
  * Feed Light Evaluation a sphere normal from the head centre, so faces shade as one clean ball without edited mesh normals.
  * An SDF face-shadow map: compare the head-space light angle from Light Info with a threshold texture, the way anime games shade faces (community practice; the HoYoverse talk was not fetched).
  * Shadow Raycast with softness 0 for hard shadows.
* **Change in `anime.py`.** Replace `visible_shadow = False` with light and shadow linking: one character light that only characters receive and only the set blocks, and one set light that both block. Characters then cast contact shadows on the tatami without shadowing their own faces.
* **Optional.** The compositor's Kuwahara filter (GPU, "painterly") on the background only, through a set matte.
* **License and compute.** GPL, and the output is yours. Real time in EEVEE: no GPU budget at all.
* **Risk.** New nodes, new bugs: pin the Blender version per chapter.

### K4. Chaining and frame rate in `WanFinish`

* **Chaining.** VACE's user guide makes long videos as "5s video clips one by one" with its *firstclip* extension, keeping the previous clip's frames under a black mask (`ali-vilab/VACE` `UserGuide.md`, fetched). The worker instead passes the previous clip's last frame as a *reference image*. diffusers letterboxes it, encodes it as its own latent frame and prepends it (re-checked here), so the model treats it as a subject to include, not as the previous moment. Diffutoon-2's long-video code pins the last 2 latent frames and crossfades over 5 frames (`DiffSynth-Studio`, `video_segments.py`, fetched).
* **Changes.**
  * Overlap clips by 5 or 9 frames, aligned to the VAE's 1 + 4k frame grouping, kept under a black mask, then crossfade.
  * Use one seed for every clip of a shot (the code changes it per clip).
  * Finish at **24 fps**, or, for locked-off shots, on the **12 unique drawings per second** of a twos performance. Both keep exact timing, and the 12 fps path is about 25% cheaper than 16 fps.
* **Risk.** Wan was trained at 16 fps, so 24 fps motion needs a test. Camera moves are keyed on ones and need 24.

### K5. Guide content and polarity

* **Lines may be the wrong way round (inferred, test it).**
  * VACE's scribble annotator, an anime line-drawing model, outputs its map scaled by 255 with **no inversion** (`vace/annotators/scribble.py`, fetched).
  * controlnet_aux runs the same family of models and inverts their output (`255 - detected_map`) to get white lines on black (`controlnet_aux/lineart`, fetched).
  * So VACE was probably trained on black lines on white, and the pipeline sends white on black.
* **Depth is fine as it is.** VACE trained on per-frame-normalised MiDaS or Depth Anything disparity, near = white, the same polarity as the repo's fixed-range disparity.
* **Fix the lines pass.** Draw the lid line and the iris and pupil, render the eye-whites black, drop the blush, tears and nose fills, and render at the finish's own resolution with ink of at least 2.5 px there. `outline_px` 2.2 at 720p becomes about 1.5 px at 480p.

### K6. Cost: the 14B distilled model at 480p is the cheap setting (first-principles estimate; no published T4 timings were found)

| Setting | FLOPs per 81-frame clip | T4 time (20–30 TFLOPS) | GPU-s per film second |
| --- | --- | --- | --- |
| 1.3B, 832×480, 30 steps with CFG (`ai_finish` now) | 3.2e16 | 18–27 min | ~210–320 |
| 14B distilled, 4 steps, no CFG, 1280×720 (`ai_finish_720`) | 3.95e16 | 22–33 min | ~260–400 |
| **14B distilled, 4 steps, 832×480** | **9.9e15** | **5.5–8 min** | **~70–100** |

Plus a few minutes of fp32 VAE per clip.
* **At these rates,** finishing all 56 Hero shots (256 s) costs about 5–7 GPU hours at 480p with the distilled 14B, against about 15–23 hours for the "quick" 1.3B and 28–43 hours at the config's guesses (400 and 600 GPU-s per second), which are conservative.
* **Quality risks.** Wan2GP says original VACE needs "at least 15 steps" and accelerator LoRAs "about 8–10", so the 4-step setting must be compared with 8.
* **fp16.** VideoX-Fun lists a 16 GB V100 (no bf16 either) among its tested environments, which suggests an fp16 path works (inferred).
* **Official figure:** Wan2.1 1.3B takes 8.19 GB and about 4 minutes for 5 s at 480p on an RTX 4090.

### K7. What the docs cite, checked

* **Diffutoon-2 exists, but not for a T4.** The DiffSynth-Studio README lists "Diffutoon-2: Toon Shading with Video Diffusion Models (arXiv 2611.30945)", code Apache-2.0.
  * Its example scripts run on **MiniMax-H3, a 33B omni-modal model in bf16**, at 992×992, with line-art and blurred-colour controls at scale 0.4 and a 4-step LoRA.
  * **⚠** The MiniMax H3 Community License is only on Hugging Face, so it was not read: treat it as restricted.
  * Maybe usable on Colab with the owner's units.
  * What to borrow: feed the render's own blurred colours, use a low control scale, and copy its chaining recipe.
* **Diffutoon v1** (IJCAI 2024): SD1.5 with tile and lineart ControlNets plus AnimateDiff; it fits a T4 in fp16. **⚠** Its checkpoint's CivitAI licence is unverified.
* **Wan-Animate** (released 2025-09-19, Apache-2.0) is verified. **⚠** Its optional "enhanced retargeting" uses FLUX.1-Kontext-dev, non-commercial (from memory). **"Wan-Animate-2 (Apache 2.0, Aug 2026)" is unverified:** the name appears only in Wan2GP's notes (October 2026), not in the official Wan 2.2 README. Not for dialogue shots in any case: its expression code was learned on real faces, and it regenerates the character.

### K8. Move the AI into the assets: painted sets and plates, cel characters

This is anime's own split: painted backgrounds, cel characters. It gives zero temporal error, faces are never touched, and the cost is one image per camera setup instead of per frame.
* **StableGen** (Blender add-on, GPL-3.0; README fetched) projects generated views onto meshes from scene cameras. SDXL needs about 8 GB and Qwen-Image 16 GB or more; it runs on Apple Silicon and Blender 5.1+.
  * Qwen-Image (August 2025) is Apache-2.0.
  * **NC:** Qwen Image 2.1 (Qwen Research License) and Bria FIBO 2.0 (CC BY-NC), per StableGen's README.
* **Projected background plates.** Paint one plate per set-up (Qwen-Image on Colab, as the stills are now; or SDXL), guided by the set's depth or lines, and project it onto the set with UV Project.
* **Excluded.** **⚠** Hunyuan3D-2.1's licence territory "exclud[es] the European Union, United Kingdom and South Korea". **⚠** MV-Adapter states no licence.
* **Generated textures,** like character models, stay out of the public repo.

### K9. Exact motion vectors: for measuring more than for noise warping

* **The pass exists.** EEVEE 5.3 has a motion-vector pass, disabled when motion blur is on.
* **Integral noise warping** (ICLR 2025) takes flows directly; **⚠** its licence is not stated.
* **Go-with-the-Flow** (CVPR 2025) fine-tuned CogVideoX only. **⚠** Its "Modified Apache 2.0" licence requires naming all 13 authors in the film's credits.
* **Diffusers' VACE pipeline** accepts starting latents but has no `strength`, so warped noise on an un-fine-tuned VACE is speculative.
* **Recommendation:** use the vectors for exact warp-error and "boil" metrics (K10).
* **Excluded older methods.** **⚠** FRESCO and Rerender-A-Video are under the S-Lab License (commercial use needs the authors' permission). TokenFlow is MIT but SD-era in quality.

### K10. Measuring the finish (run on the final 24 fps frames)

| Check | What it measures | Pass |
| --- | --- | --- |
| M1 Registration | phase correlation between the finish's edges and the render's lines around the head | offset ≤ 0.5 px at finish resolution |
| M2 Mouth | openness from mouth-coloured pixels at the projected mouth, against the plan's mouth matte | correlation ≥ 0.98, cross-correlation peak at lag 0 (searched ±6 frames), every m/b/p closure shut, no mouth open in silence |
| M3 Invented mouth | mouth-like pixels in the mouth ring outside the composited matte | ≤ 0.5% |
| M4 Seam | median colour difference (ΔE2000) across the matte edge on skin | ≤ 2 |
| M5 Boil | mean frame-to-frame change inside the character matte on held (twos) frames, against the render's (about 0) | near the render's |
| M6 Warp error | finish ÷ render, with EEVEE's exact vectors and an occlusion test | ≤ 1.5 (a proposal) |
| M7 SyncNet | only as a *change* from render to finish, and only if its offset curve on the render's own face crops peaks at 0 | not an absolute score: it was trained on real faces (L6) |

Lip-sync repair models are the wrong tool here. The exact mouth already exists in the render, and these models are trained on real faces and re-time the mouth to the audio, not to the anime plan:
* LatentSync: Apache-2.0, 8–18 GB.
* MuseTalk: MIT code; weights usable "for any purpose, even commercially".
* InfiniteTalk: Apache-2.0, on Wan 14B; regenerates the frame.
* KeySync: **⚠** no licence stated.
* OmniSync: no code found.

### K11. Line methods and industry face shading

Mostly from memory; only Blender's source could be checked.
* **Inverted hull:** GPU-cheap and stable, but silhouettes only.
* **Line Art:** still CPU-only in 5.3 (verified: `lineart_cpu.cc`), with creases, intersections and shadow lines. Grease Pencil v3, the rewrite of Grease Pencil's data that shipped in Blender 4.3 (November 2024, from memory), did not change that. For real-time ink, the inverted hull plus compositor edges stays the fast path. Line Art suits hero stills and baked crease lines.
* **Freestyle:** CPU and slow.
* **Screen-space edges:** compositor filters on Normal, Z or Cryptomatte passes; cheap and constant-width, but can alias.
* **Arc System Works' GDC 2015 talk** ("GuiltyGearXrd's Art Style"): hand-edited normals, vertex-colour shadow bias and outline width, inner lines drawn into the texture.
* **SDF face-shadow maps** come from game practice.
* **Pencil+ 4 (PSOFT)**, the Japanese anime industry's line renderer, is **paid**.

Everything except Pencil+ can now be done in Blender 5.3 for free (K3).

### The finish, honestly

* **With the layered composite:** mouth shape and timing are exact by construction. What remains is registration and seams, which the 1-05 test must measure (M1, M4).
* **Leaving the face to the model:** in a medium shot at 480p the mouth is about one latent cell, a latent frame lasts three mouth holds, and the depth guide gives the mouth a quarter of a grey level. Expect failure in MS and wider.
* **No published temporal-consistency figures** (warp error, CLIP frame similarity) for TokenFlow, FRESCO, Diffutoon or Generative Rendering could be reached: arXiv and CVF were blocked.
* **The next 1-05 `finish-test`** should run these A/B pairs together:
  * lines polarity as now against inverted;
  * face parts kept against not;
  * 24 against 16 fps;
  * 4 against 8 steps;
  * the 14B distilled at 480p.

## 6. How accurately can this be done today?

Numbers marked † were fetched from primary sources in this research (vendor-reported where noted). The rest are from memory of the literature, with the source named in the section.

| What | Best free route now | Numbers | Studio reference | Gap |
| --- | --- | --- | --- | --- |
| Lip-sync timing | TTS durations, kuchipaku on twos, one-frame lead (L1) | Kokoro steps of 25 ms†, VOICEVOX 10.7 ms†; limits +45 / −125 ms (ITU-R BT.1359), ±80 ms "in sync" for head shots (Steinmetz 1996); best aligner 43 ms mean error, WhisperX 133 ms† (vendor) | TV anime: three drawings, voices recorded afterwards | **None** for timing |
| Lip-sync shapes | phonemes from the TTS, Japanese from Open JTalk (L1, L2) | spelling picks a wrong vowel for ~37 of 101 distinct English words (hand check); 5 long-vowel words and ~28 devoicing sites in 24 Japanese lines (counted) | full visemes in Western prescored animation; anime uses three openness steps | **Small** after L1–L2 |
| Measuring lip sync | the analytic check, plus shape and post-finish checks (L6, K10) | SyncNet: 25 fps, whole-frame (40 ms) offsets, real faces only†; Wav2Lip **NC**† | human QC on close-ups | **No validated metric for anime mouths:** keep one human look at a dubbed close-up per chapter |
| Mouths through the AI finish | the layered composite (K2) | MS mouth at 480p ≈ 7–8 px, about one VAE cell; latent frame 250 ms against 83 ms holds†; round trip shifts 33% of mouth changes by a frame (simulated) | — | **Large** if not layered; registration only if layered |
| Read speech | Kokoro, VoxCPM2, Qwen3-TTS | English WER 2.24 against a human 2.14 (CosyVoice3); Japanese WER 2.8–6.7† (vendor) | actor | **Small** |
| Emotional speech | VoxCPM2 / IndexTTS-2.5 / EditX, best of N (V1–V4) | EmergentTTS-Eval win rates: Kokoro 18%, Higgs Audio V2 69%, Fish S2-Pro 82% (**NC**), Gemini-2.5-Flash (paid) 97%†; role-play 71.4 (VoxCPM2) against 80.1 (paid)† | actor | **Large** for held-back grief, crying, elders and children: no published numbers for any open model |
| Checking delivery | ASR + aligner, licence-clean emotion recognition, UTMOS (V7) | emotion-recognition CCC 0.58–0.61 for arousal and valence, 0.41 for dominance, F1 0.31 (Odyssey 2024 baseline)†; no Japanese validation | the director's ear | **Large:** rank takes, don't judge them |
| Facial performance | owner's capture with anime retargeting, plus gaze and restraint fixes (E1–E3) | THA3 channel gains 1.25–3.3× with dead zones† (practice, not perception data) | CG-anime studios also capture | **Small–medium** for acted shots; **medium** for procedural ones |
| Checking a face reads | legibility checks, tagger, calibrated VLM (E9) | human–human agreement 60.7% (AffectNet); EmoNet valence CCC 0.82–0.90 on photos† (**NC**); Aff-Wild2 video ≈0.6–0.7; tagger F1 ≈0.69†; **no study on anime renders** | reviewers | **Large:** flags, not verdicts |
| Body and gesture | still bodies, visual prosody, captured key poses (E6) | GENEA 2023: human-likeness ≈69 against mocap 71; fit to speech ≈0.39 against 0.81 | mocap plus animators | **Medium–large**, plus mitten hands and props |
| Cultural nuance | evidence-graded rules, listener nods, panel (§3) | in-group advantage ≈9 points; Japanese reply gaps ≈7 ms; 12–16 raters per group for ICC 0.75 at r = 0.2 | Japanese staff and consultants | **Medium**, and verifiable only with viewers |
| Look | EEVEE toon plus 5.3 per-light nodes; the finish layered (K2, K3) | finish ≈70–100 GPU-s per film second (estimate), so ≈5–7 T4 hours for all Hero shots | studio pipelines, Pencil+ | Depends on craft; the finish is unproven |

**Where it stands.**
* **Lip sync** is the one dimension a solo pipeline can match or beat the anime studio on today. The work left is correctness (phonemes, pronunciation, jaw) and protection (the finish), not invention.
* **The mechanics of acting** (timing on twos and threes, holds, blinks on thought, gaze leading the head, restraint in the eyes) are documented conventions that code can play well. Readability then rests on two things: a human acting the hero shots, and the eye and gaze fixes above.
* **The voice is where the gap is largest and least measured.** Open TTS reads well, can be directed, and can be made to sound the right age without pitch tricks. But nothing shows it can hold back tears the way an actor does, and automatic emotion scores are too coarse to tell.
* **Cultural nuance** rests on solid psychology for the *direction* of each rule, and on etiquette and craft for much of the detail (bows, *ma*). It becomes trustworthy only once Japanese and non-Japanese viewers have watched it: a 20 + 20 panel is the cheapest real test.
* **No automatic measure here substitutes for the owner's eye.** The checks proposed (legibility, shape, mouth survival, answer gaps, nod timing) catch mechanical failures cheaply, so the owner's attention goes to taste.

## 7. Licences at a glance

**Usable for a published film** (licence fetched unless marked):
* **Voice and speech:**
  * Kokoro-82M and misaki (Apache-2.0); pyopenjtalk (MIT; Open JTalk modified BSD);
  * Qwen3-TTS, Qwen3-ASR and Qwen3-ForcedAligner (Apache-2.0); VoxCPM2 (Apache-2.0, weights and code); Fun-CosyVoice3 (Apache-2.0);
  * mlx-audio and mlx-vlm (MIT); RVC and OpenVoice V2 (MIT).
* **Lip-sync tools:** WhisperX (BSD-2); Montreal Forced Aligner code (MIT); Rhubarb Lip Sync and uLipSync (MIT); the SyncNet code (MIT).
* **Rendering and video:** Wan 2.1/2.2, VACE and diffusers (Apache-2.0); Blender (GPL; the output is yours); Qwen-Image (Apache-2.0); StableGen (GPL-3.0) used with Apache models only.
* **Face and motion:**
  * Talking Head Anime 3 (MIT code, CC BY 4.0 weights); MaAI code and its `*_kyoto` models (MIT);
  * Audio2Face-3D SDK (MIT) and training framework (Apache-2.0), with models under the NVIDIA Open Model License (read its text first);
  * CMU mocap (free for commercial projects); bvh2vrma (MIT).
* **Lip-sync repair, if ever needed:** MuseTalk (MIT, weights usable commercially); LatentSync (Apache-2.0).

**Usable with conditions (⚠):**
* **Credit or notice obligations:**
  * IndexTTS-2.5: a disclaimer on the film's distribution page or documentation; no use to improve AI models.
  * VOICEVOX voices: a "VOICEVOX:<name>" credit plus each character's terms.
  * AivisSpeech ACML 1.0: attach the licence when sharing models.
  * Go-with-the-Flow: name all 13 authors in the credits.
* **Copyleft or share-alike:** Style-Bert-VITS2 (AGPL code; JVNV-trained models CC BY-SA); Seed-VC (GPL-3.0).
* **Other limits:**
  * Fish Drama 3 (commercial use only under USD 500k revenue);
  * Hunyuan3D-2.1 (excludes the EU, UK and South Korea);
  * Chatterbox (MIT, but retired and watermarked).
* **Licence unconfirmed** (check before use):
  * the weights of OmniVoice, Step-Audio-EditX and MaAI's nod models;
  * Audio2Emotion (only with Audio2Face);
  * UTMOSv2's weights (trained partly on NC data);
  * the SmilingWolf taggers and anime-face-detector weights (no licence; internal checks only).

**Excluded (non-commercial or research-only):**
* **Speech and lip sync:** Wav2Lip; F5-TTS; Fish S2-Pro; Higgs Audio v3; Voxtral TTS; VibeVoice; audeering's MSP-Dim emotion model; Vox-Profile; MaskGCT, Spark-TTS, Llasa and XTTS-v2 (from memory).
* **Faces and emotion recognition:** EmoTalk; EMOTE; EmoNet; LibreFace; OpenFace 3.0; Py-Feat v2 weights; anything trained on AffectNet or Aff-Wild2; FERG-DB.
* **Bodies and motion:** SMPL-X/FLAME-based bodies (EMAGE/BEAT2); ZeroEGGS; Bandai Namco Research Motion; Meta Seamless Interaction.
* **Dialogue and corpora:** J-Moshi; JAFFE; CEJC and Hazumi (research access).
* **Image and video:** FRESCO and Rerender-A-Video (S-Lab licence); Qwen Image 2.1; Bria FIBO; FLUX.1 Kontext dev and Depth Anything V2 Base/Large (from memory).

## 8. Sources

All repository files were fetched from `raw.githubusercontent.com` on **2026-11-29**. They are code and documentation, not peer review; benchmark figures in them are vendor-reported. Papers marked *(from memory)* could not be fetched, because arXiv, DOI resolvers and publishers were blocked: check their numbers before relying on them.

### Fetched (repositories, code and specifications)

* **Kokoro and misaki:**
  * https://github.com/hexgrad/kokoro — `kokoro/pipeline.py`, `kokoro/model.py`, `LICENSE`
  * https://github.com/hexgrad/misaki — `misaki/ja.py`, `misaki/en.py`, `LICENSE`
* **VOICEVOX engine:** https://github.com/VOICEVOX/voicevox_engine — `voicevox_engine/model.py`, `tts_pipeline/model.py`, `tts_pipeline/tts_engine.py`, `tts_pipeline/phoneme.py`; character policies in `VOICEVOX/voicevox_resource`
* **Open JTalk wrapper:** https://github.com/r9y9/pyopenjtalk — `README.md`, `pyopenjtalk/openjtalk.pyx`; ESPnet `espnet2/text/phoneme_tokenizer.py` (https://github.com/espnet/espnet)
* **VRM 1.0 expressions:** https://github.com/vrm-c/vrm-specification — `specification/VRMC_vrm-1.0/expressions.md`
* **Lip-sync tools and metrics:**
  * Rhubarb Lip Sync: https://github.com/DanielSWolf/rhubarb-lip-sync
  * uLipSync: https://github.com/hecomi/uLipSync
  * Wav2Lip: https://github.com/Rudrabha/Wav2Lip (`README.md`, `evaluation/README.md`)
  * SyncNet: https://github.com/joonson/syncnet_python (`SyncNetInstance.py`, `LICENSE.md`)
  * LatentSync: https://github.com/bytedance/LatentSync
  * WhisperX: https://github.com/m-bain/whisperX (`whisperx/alignment.py`, `LICENSE`)
  * Montreal Forced Aligner: https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner
  * MMDAgent-EX: https://github.com/mmdagent-ex/MMDAgent-EX
* **Voice:**
  * https://github.com/OpenBMB/VoxCPM
  * https://github.com/index-tts/index-tts (README, LICENSE)
  * https://github.com/QwenLM/Qwen3-TTS
  * https://github.com/Blaizzy/mlx-audio (`mlx_audio/tts/models/qwen3_tts/README.md`)
  * https://github.com/stepfun-ai/Step-Audio-EditX
  * https://github.com/k2-fsa/OmniVoice
  * https://github.com/FunAudioLLM/CosyVoice
  * https://github.com/Aivis-Project/AivisSpeech-Engine and `Aivis-Project/ACML`
  * https://github.com/litagin02/Style-Bert-VITS2
  * https://github.com/QwenLM/Qwen3-ASR
  * https://github.com/audeering/w2v2-how-to
  * https://github.com/MSP-UTD/MSP-Podcast_Challenge (baseline report)
  * https://github.com/resemble-ai/chatterbox
  * https://github.com/fishaudio/fish-speech
  * RVC, Seed-VC and OpenVoice repositories
* **Faces and gesture:**
  * https://github.com/NVIDIA/Audio2Face-3D, `Audio2Face-3D-SDK`, `Audio2Face-3D-Samples`, `Audio2Face-3D-training-framework`
  * https://github.com/pkhungurn/talking-head-anime-3-demo (`tha3/mocap/ifacialmocap_poser_converter_25.py`)
  * https://github.com/face-analysis/emonet
  * https://github.com/av-savchenko/face-emotion-recognition
  * https://github.com/cosanlab/py-feat (`LICENSES/DATASETS.md`)
  * https://github.com/SmilingWolf/SW-CV-ModelZoo
  * https://github.com/QwenLM/Qwen3-VL
  * https://github.com/Blaizzy/mlx-vlm
  * https://github.com/PantoMatrix/BEAT
  * https://github.com/una-dinosauria/cmu-mocap
  * https://github.com/hysts/anime-face-detector
  * https://github.com/SerialLain3170/AwesomeAnimeResearch (AniMatrix title and arXiv id)
* **Culture:**
  * https://github.com/MaAI-Kyoto/MaAI (`README.md`, `readme/vap_nod*.md`, `readme/vap_bc_2type.md`, `LICENSE`)
  * pingouin's `intraclass_corr` docstring
  * the fast-krippendorff README
* **Look and finish:**
  * https://github.com/huggingface/diffusers — `pipelines/wan/pipeline_wan_vace.py`, `models/autoencoders/autoencoder_kl_wan.py`, `models/transformers/transformer_wan_vace.py`, `transformer_wan_animate.py`
  * https://github.com/blender/blender — branch `blender-v5.3-release`: `source/blender/nodes/shader/CMakeLists.txt`, `node_shader_light_*.cc`, `node_shader_shadow_raycast.cc`, compositor and EEVEE sources
  * https://github.com/ali-vilab/VACE (`UserGuide.md`, `vace/annotators/scribble.py`)
  * https://github.com/huggingface/controlnet_aux
  * https://github.com/deepbeepmeep/Wan2GP (`docs/VACE.md`, `docs/MODELS.md`)
  * https://github.com/modelscope/DiffSynth-Studio (README, `diffsynth/utils/diffutoon/video_segments.py`, Diffutoon examples)
  * https://github.com/MiniMax-AI/MiniMax-H3
  * https://github.com/Wan-Video/Wan2.1 and https://github.com/Wan-Video/Wan2.2
  * https://github.com/aigc-apps/VideoX-Fun
  * https://github.com/sakalond/StableGen
  * https://github.com/QwenLM/Qwen-Image
  * https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (`LICENSE`)
  * `yitongdeng-projects/infinite_resolution_integral_noise_warping_code`
  * `GoWithTheFlowPaper/GoWithTheFlowPaper.github.io` (`LICENSE`)
  * https://github.com/TMElyralab/MuseTalk
* **This repository** (read, not changed):
  * [`engine/audio/lipsync.py`](../../engine/audio/lipsync.py), [`voice.py`](../../engine/audio/voice.py), [`dialogue.py`](../../engine/audio/dialogue.py)
  * [`engine/cgi/plan.py`](../../engine/cgi/plan.py), [`acting/`](../../engine/cgi/acting/), [`render/blender/`](../../engine/cgi/render/blender/)
  * `worker/worker.py` (`WanFinish`, `guide_frames`), [`engine/assemble.py`](../../engine/assemble.py)
  * [`films/mochizuki/config.json`](../../films/mochizuki/config.json) and `style_bible/`

### Cited from memory (not fetched: domain blocked)

* **Standards:**
  * ITU-R BT.1359-1 (1998), *Relative timing of sound and vision for broadcasting*, https://www.itu.int/rec/R-REC-BT.1359
  * EBU R37 (2007), https://tech.ebu.ch/publications/r037
  * ATSC IS-191 (2003)
* **Audio-visual perception:**
  * Steinmetz, *IEEE JSAC* 14(1), 1996, doi:10.1109/49.481694
  * Dixon & Spitz, *Perception* 9, 1980, doi:10.1068/p090719
  * van Wassenhove, Grant & Poeppel, *Neuropsychologia* 45, 2007
  * Chandrasekaran et al., *PLoS Comput Biol* 5(7), 2009, doi:10.1371/journal.pcbi.1000436
  * Schwartz & Savariaux, *PLoS Comput Biol* 10(7), 2014, doi:10.1371/journal.pcbi.1003743
* **Lip-sync metrics and dubbing:**
  * Chung & Zisserman, ACCV 2016 workshops (SyncNet)
  * Prajwal et al., ACM MM 2020, doi:10.1145/3394171.3413532 (LSE-C/LSE-D)
  * Edwards et al., "JALI", *ACM TOG* 35(4), 2016
  * Chaume, "Synchronization in dubbing", in *Topics in Audiovisual Translation*, John Benjamins, 2004
  * Brannon, Virkar & Thompson, "Dubbing in practice", *TACL*, 2023
  * PEAVS (Amazon, 2024)
* **Japanese phonetics:**
  * Okada, "Japanese", *Handbook of the IPA*, 1999
  * Maekawa & Kikuchi, vowel devoicing in the CSJ, in *Voicing in Japanese*, 2005
* **Emotion and perception:**
  * Calder et al., *Proc. R. Soc. B* 264, 1997
  * Hyde et al., ACM SAP 2014 and *ACM TAP* 13(2), 2016
  * Mäkäräinen, Kätsyri & Takala, *Cognitive Computation* 6, 2014
  * Zell et al., *ACM TOG* 34(6), 2015
  * Aneja et al., ACCV 2016 and WACV 2018
  * Mollahosseini et al., *IEEE TAC*, 2017 (AffectNet)
  * the ABAW challenges, 2020–2025
  * GENEA 2022 and 2023
  * Carpenter 1988; Freedman, *Biol. Cybern.* 98, 2008
  * Andrist et al., IVA 2013 and HRI 2014
  * Pejsa, Mutlu & Gleicher, *CGF* 32(2), 2013; Ruhland et al., *CGF* 34(6), 2015
  * Nakano et al., *Proc. R. Soc. B* 276, 2009; Trutoiu et al., *ACM TAP* 8(3), 2011
  * Ekman, *Ann. NY Acad. Sci.* 1000, 2003
  * Adams & Kleck, *Psych. Sci.* 14, 2003
  * Du & Martinez, *J. Vision* 11(13), 2011
  * Graf et al., FG 2002; Busso et al., *IEEE TASLP*, 2007
  * Arc System Works, GDC 2015
* **Culture:**
  * Yuki, Maddux & Masuda 2007, doi:10.1016/j.jesp.2006.02.004
  * Jack et al. 2009, doi:10.1016/j.cub.2009.07.051, and 2012, doi:10.1073/pnas.1200155109
  * Masuda et al. 2008, doi:10.1037/0022-3514.94.3.365
  * Elfenbein & Ambady 2002, doi:10.1037/0033-2909.128.2.203
  * Stivers et al. 2009, doi:10.1073/pnas.0903616106
  * Matsumoto 1990, doi:10.1007/BF00995569
  * Safdar et al. 2009, doi:10.1037/a0014387
  * Matsumoto et al. 2008, doi:10.1177/0022022107311854
  * Matsumoto & Willingham 2006, doi:10.1037/0022-3514.91.3.568
  * McCarthy et al. 2006, doi:10.1177/0022022106292079
  * Akechi et al. 2013, doi:10.1371/journal.pone.0059312
  * Haensel et al. 2020, doi:10.1038/s41598-020-58802-0
  * Butler, Lee & Gross 2007, doi:10.1037/1528-3542.7.1.30
  * Rychlowska et al. 2015, doi:10.1073/pnas.1413661112
  * Gross et al. 1997, doi:10.1037/0882-7974.12.4.590
  * Fölster, Hess & Werheid 2014, doi:10.3389/fpsyg.2014.00030
  * Maynard 1986, 1990; Clancy et al. 1996; Kita & Ide 2007; Ward & Tsukahara 2000
  * Endrass, André, Rehm & Nakano, *JAAMAS* 27, 2013
  * Koda et al., *AI & Society* 24, 2009
  * Cohn & Ehly 2016, doi:10.1016/j.pragma.2015.11.008
  * Koo & Li 2016, doi:10.1016/j.jcm.2016.02.012
* **Papers whose code was fetched but whose text was not:**
  * Audio2Face-3D, arXiv 2508.16401
  * VACE, arXiv 2503.07598
  * Wan-Animate, arXiv 2509.14055
  * Diffutoon-2, arXiv 2611.30945
  * IndexTTS2, arXiv 2506.21619
  * Qwen3-TTS, arXiv 2601.15621
  * OmniVoice, arXiv 2604.00688
  * MaAI nods, arXiv 2507.23298 (ICMI 2025)
  * J-Moshi, arXiv 2506.02979
  * LatentSync, arXiv 2412.09262
  * AniMatrix, arXiv 2605.03652

## Appendix: what to verify before relying on it

1. **The standards' exact figures** (BT.1359, EBU R37, ATSC IS-191) and the perception thresholds. They are widely quoted and recalled consistently here, but were not fetched.
2. **Every psychology number in §3.** The direction of each finding is well established; the exact percentages and milliseconds come from memory.
3. **Model licences that live only on Hugging Face:** the NVIDIA Open Model License text, the weights of Qwen3-VL, OmniVoice, Step-Audio-EditX and MaAI's nod models, and the MiniMax H3 Community License.
4. **Vendor benchmarks** (WER, similarity, InstructTTSEval, EmergentTTS-Eval, aligner error). They are self-reported; test on this film's lines.
5. **K1's and K6's figures** are geometry and arithmetic from the repo's code, not GPU measurements. The 1-05 finish test should confirm them.
6. **Whether Audio2Face-3D runs on a Kaggle T4** (CUDA 12.8 and TensorRT 10.13 on Kaggle's driver), and whether it handles Japanese.
