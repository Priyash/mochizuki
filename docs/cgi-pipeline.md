# The 3D CG pipeline: build it once, perform it, render it

> **Where files are:** the engine is `engine/`; each film is a folder in `films/` (this repository's is `films/mochizuki/`). Film paths below (`shots.csv`, `config.json`, `style_bible/`, `prompts/`, `assets/`, `media/`, `ledger.sqlite`) are inside the film's folder. `python -m engine where` prints it.

This is the new direction for making Mochizuki: a real 3D CG anime pipeline that runs on your Mac.
It replaces "generate every shot with a video model" as the way the film's moving picture is made.
The generative models stay, but in the jobs they are good at.

It is written in `engine/cgi/` (plain Python, tested) and `engine/cgi/render/blender/` (runs inside Blender).

## Why change direction

The current pipeline makes each shot from scratch: Qwen paints keyframes from reference stills, and Wan 2.2 animates
each keyframe from a text prompt. A review of the code and of every test so far shows three limits that more GPU time
will not fix:

| What we need | What the generative pipeline gives | Why |
| --- | --- | --- |
| **Emotion** | Generic or wrong acting. The key-art tests came out with raised arms, crying when it should have been held in, and a third person in a two-person scene. | A prompt cannot direct a performance: when a look happens, how long it is held, how much is held back. |
| **Coherency** | Each shot re-invents the face, the costume, the set and the light, held together only by reference images. Long shots are chained 5 s clips that drift at the joins. | Nothing persists between shots. A video model sees one clip at a time. |
| **Speed** | 106 to 340 T4 GPU-hours for the film (README). About 30 minutes per 3.4 s clip on the Mac (budget in `config.json`, not yet measured). Up to 4 takes per hero shot. Native 720p, upscaled to 4K. Colab has granted no GPU in every try since 26 Nov. | Diffusion video is slow. Retakes are a lottery: a retake is a new random performance, not a fix. |

The research says the same. Keeping characters and places consistent across shots is still an active research problem
(HoloCine, CVPR 2026; VideoMemory, 2026), and the best results need 14B-parameter models on data-centre GPUs.
Anime-specific work (AniMatrix, 2026) finds that video models trained on real footage flatten anime's conventions.
And Alibaba's newer Wan versions (2.5 and later) are API-only, so Wan 2.2 is still the newest open Wan.

## The direction

Make the film the way 3D CG anime studios do. Build each character, prop and set **once**. Give each shot an **acting sheet**.
**Perform** the emotional shots. Let a real-time renderer draw every frame the same way every time. Use AI to make the
assets, to read human performances, and later to add a painterly finish to hero shots.

```
 shots.csv ──► acting sheet ──────────────┐   (camera, beats, restraint, gaze, timing; you approve it)
 style_bible/acting.json                  │
 arc.json + culture.json ─────────────────┤   (drafted feelings from the arc; display rules)
                                          ▼
 iPhone take (Live Link Face) ──► capture ──► retarget ──► face curves ─┐
 or any video (MediaPipe)        52 ARKit shapes   + anime layer       │
 dialogue.json ──► voices ──► lip sync: a mouth per language ───────────┤
                                                                        ▼
 sets.json + lights.json ───────────────────────────────────────►  PLAN (one JSON per shot and dub)
 VRoid models (assets/characters) ─┐                                    │──► continuity check at every cut
 props from code (bowl seams = data)                                    ▼
                                   └──────────────────────────► Blender 5 EEVEE: toon shading,
                                                                ink lines, native 4K, .blend per shot
                                                                        │
                                              (phase 3, GPU) optional AI finish on hero shots
                                                                        ▼
                                                  assemble: a cut per language ──► Resolve
```

### How each requirement is met

**Deeply emotional.** Emotion is directed, layer by layer, instead of being hoped for:

| Lever | Where it lives | What it does |
| --- | --- | --- |
| Performance | `cgi capture` | A human acts the shot. The iPhone records 52 face shapes at 60 fps. They are smoothed (One Euro filter), mapped onto the character and exaggerated 15%, because a real face under-reads on an anime face. |
| Beats | acting sheet | When each feeling arrives, who has it, how strong it is, and how long it is held. |
| Restraint | acting sheet | Held-in feeling is played the anime way: the mouth and brows move less, the eyes do more (wet eyes, bigger highlights, more blinks). Sayo's lines in 1-11 and 1-24 are written like this. |
| Eyes and blinks | `timing.blinks` | A blink lands on each change of thought. Slow blinks come with tenderness and awe, more blinks with fear or held-in tears. |
| Gaze and eyelines | `plan.gaze_curves` | The eyes lead and the head follows. Someone off screen can still be looked at from their mark, so eyelines match across cuts. |
| Timing | `timing` | Pose to pose, with key poses found by Ramer–Douglas–Peucker. Characters move on twos by default (`cgi.character_step`; this film moves them on ones, as a 3D CGI feature does), fast moves on ones, and the pose is held for three frames where a hit lands. |
| Camera | `layout` | Framing is fixed in metres of subject, so a CU is a CU at any lens. Emotional close-ups push in. Two-shots favour the first character named. A prop in front of a face is cheated out of the shot, as a camera crew would. |
| Light | `style_bible/lights.json` | Every scene has its own rig. The toon shader keeps the colour of the light, so the lantern reads warm and the moon reads cool on the same face. |
| Arc | `style_bible/arc.json` | The chapter's intended feeling over time. Every shot is measured against it, and a drafted shot with no feeling of its own plays it. |
| Culture | `style_bible/culture.json` | Display rules: how much of a feeling shows, by whom, and before whom. Sayo, at 78, holds grief in; a child's joy shows in full. |

Chapter 1's acting sheets are drafted in `style_bible/acting.json`. They cover every hero shot and the key inserts. Each
one says why the beat is played that way. All are `draft` until you change them to `approved`.

**Coherent by construction.** Every shot of a scene loads the same set (`style_bible/sets.json`), props, marks and light.
Continuity is data: the bowl has one gold seam until 3-06 mends the second crack (`cgi.props_state`). Each character is
one model per age, and the same model appears in every shot. The continuity supervisor checks every cut before a frame
is rendered: the 180° and 30° rules, eyelines, light, props and positions. Each shot is saved as a `.blend` file you can open and adjust
by hand.

**Super fast.** EEVEE is Blender's real-time renderer. On the Mac's GPU it should draw a toon frame in around a second
(an estimate), and the animatic plays back live in the viewport. The film is 14,400 frames at 24 fps. At an estimated 0.5–3 s per native 4K frame on the M2 Max,
that is roughly 2–12 hours for the whole film, unattended, with no takes. A re-render is the same shot with your change,
not a new random performance. `cgi render --chapter 1 --board` makes a storyboard of the whole chapter from the real sets
in minutes.

> These Mac numbers are estimates until measured. The first run of `cgi render 1-02 --preview` logs `seconds_per_frame`.
> In this cloud sandbox, which has no GPU, Blender's software renderer took about 8 s per 640×360 frame. That was enough
> to test everything, but it says nothing about the Mac's speed.

## What is built now (phase 1)

| Part | Module | State |
| --- | --- | --- |
| Acting sheets: rules that draft all 138 shots, hand-written chapter 1, validation | `acting/direction.py` | Tested. Every shot's sheet validates |
| Camera layout: framing, lens, angle, push/pull/pan/tilt/track/drift, cheating props | `staging/layout.py`, `plan.py` | Tested |
| Anime timing: key poses, twos/threes/mixed, hit stops, emotion curves, blinks | `acting/timing.py` | Tested |
| Face capture: Live Link Face CSV, MediaPipe video, One Euro, resampling | `acting/capture.py` | CSV path tested. MediaPipe path written, to be run on the Mac |
| Retarget: ARKit → VRoid shapes, restraint, anime layer, learned per-character mapping, Akari's light | `acting/retarget.py` | Tested |
| Shot plans for the whole film | `plan.py` | Tested on all 138 shots |
| Blender builder: toon shading that keeps light colour, ink lines at constant screen width, sets and props from code, stand-in actors whose faces act, VRM models posed (arms down, kneeling) and driven by the plan | `blender/` | Run in Blender 5.3 here, including a real VRM model through the VRM add-on |
| Runner: Blender or a bpy Python, structured logs, frame checks, H.264 or ProRes, storyboard | `render/runner.py`, `cli.py` | Tested, plus one real-Blender test |
| The cut uses CG renders when `cgi.use_in_cut` is on, and a dubbed cut uses each language's renders | `assemble.py` | Tested |
| Characters made from code: anime bodies, faces and hair for each age (Tsumugi at 7, 27 and 87, Sayo, the child), playing the same face channels as a VRoid model | `staging/figure.py`, `render/blender/anime.py` | Tested, and rendered in Blender 5.3 here |
| Dialogue: the script in English and Japanese, voices (Kokoro-82M, or any engine by command), lines fitted into their shot, one track per language, subtitles | `engine/audio/` (`dialogue.py`, `voice.py`, `subtitles.py`, `mix.py`) | Tested with the stub voice. Kokoro runs on the GitHub runners |
| Lip sync for dubbing: a mouth per language from its voice and text, timed to the sample, checked against broadcast limits; a render and a cut per language | `engine/audio/lipsync.py`, `plan.py`, `assemble.py` | Tested on synthetic speech with known timing and on real English and Japanese speech (macOS voices); not yet heard with Kokoro |
| The chapter unattended: voices, sharded renders (and dubs) that skip unchanged shots, board, cuts, review sheet | `auto.py`, `.github/workflows/cgi.yml` | Tested |
| Continuity supervisor: the 180° and 30° rules, eyelines, light, props and positions at every cut, from the plans | `continuity.py` | Tested on staged geometry; run on all five chapters |
| Emotional arc: each shot's feeling on the circumplex against the intended arc, drafted shots filled from it | `acting/arc.py`, `style_bible/arc.json` | Tested; chapter 1 drafted |
| Culture pack: display rules by emotion, age and company, never over a hand-written field | `acting/culture.py`, `style_bible/culture.json` | Tested |

Sets exist for scenes 1A (porch, Tsukimi night), 1B (snow) and 1C (the hearth). Any other scene renders on a plain
floor until its set is written.

## Characters made from code

No modelling is needed either. Without a model file, each character is built from code in every shot, so it is the same
character everywhere:

* **The body** (`staging/figure.py`, pure Python) has anime proportions for the character's age. A child of 7 is about 4.7 heads
  tall, with her eyes low in a round face. An adult woman is about 6.6 heads. At 80 and over the body is shorter and
  rounder, with a bowed back. The joints are worked out for the posture: standing, or kneeling in seiza on the heels
  with the hands on the lap. For a shot of the hands, the hands are held in front. The shot plan reads the eyes and hands
  from the same numbers, so the camera frames the face the builder makes.
* **The clothes** are smooth tubes along those joints (Blender's Skin modifier): a work jacket with sleeves, loose
  trousers, a sash and a white collar. The grandmother's clothes are rounder, with an apron.
* **The head** is a sphere with a narrowing jaw and a small chin. Its lighting normals are those of a ball eased
  towards the front, so light falls on the face in one clean shape, as in anime CG.
* **The face is drawn on the head:** the parts are flat and never outlined, and they are lit with the skin.
  * One shader draws both eyes: the white with the lid's shadow on it, an iris dark under the lid and warm below, a
    pupil, and two catchlights. All of it is clipped to the eye's shape, so the gaze moves inside the eye.
  * The upper lid is a thick line with a flick at the outer corner. Eyes close over the lower lid, and joy turns
    them into arches.
  * Brows, a mouth with shapes for A, I, U, E, O, smile and frown, blush and tears complete the face.
  * Old faces get lines at the eyes and beside the mouth.
* **Hair** is a cap whose edge follows the hairline, plus clumps: bangs, side locks, and then a bob, long hair, or
  combed-back strands into a bun with a hairpin.
* **Small movements of the face** (`acting/retarget.micro`): held-back grief trembles in the lips and brows, and light
  moves in wet eyes. The beats decide when; a light heart does not tremble.
* **What hangs follows late** (`staging/swing.py`): the ends of the hair, the apron and the jacket's skirt are each on a
  damped spring, so they start after the body, run past it, settle, and stir a little in the night air.
* **The front of the clothes** (`look.front`): `crossed` is a work kimono, her left side over her right, with a white
  under-collar at the throat; `open` is a jacket hanging open over a top with a crossed collar (`look.inner` its
  colour), and no sash. Laid on the jacket, they bend with it. Without one the jacket is a bare tube, and a finish
  gave it a shirt's buttons and pockets.
* **Sleeves and hands:** a sleeve ends where the costume's words end it, and the forearm past its cuff is bare. The
  words are the ones the finish is given for the person (`engines.ai_finish.who`: "wide three-quarter sleeves",
  "its sleeves rolled back"), read by `staging/costume.py` into the plan's `look.sleeve` (how far the sleeve reaches
  along the arm: shoulder 0, wrist 1; rolled back 0.58, three-quarter 0.78, long 1, short or none the elbow). Words
  that do not say leave the long sleeve the stand-in always had, and a `look.sleeve` of the film's own wins. The hand
  is a palm wider than the wrist, four fingers as one tapering block and a thumb that stands apart, on the inside.
  Every sleeve used to run to the wrist and end in a stub half its width: seen from behind, with no face and no
  back view on the model sheet, the finish painted Tsumugi's arms, reaching for the bowl, as two rolling pins
  (1-11, frames 66-78).
* `cgi.characters.<name>.look` in config.json sets each look by chapter (age, hair style, colours, `sleeve`). A VRM
  file in `assets/characters/` still replaces the character, and `"stand_in": "maquette"` brings back the simple
  stand-in.

Characters take light and shadow from the set but cast no shadow on themselves: a toon face shadowing itself turns to
grain. Rendering is also cleaner and faster now. Keys hold until the next one, as the plan intends (twos, hit stops,
blinks); before this fix, Blender eased between them when run as a module. Screen-space GI is off, and light shadows
are hard.

## Dialogue, automated

No actors are needed. `style_bible/dialogue.json` holds every line of the film, in English and Japanese, with the
Japanese reading in kana. Each line also says who speaks, when (its earliest start in the shot), the feeling, how it
is said, and whether the speaker is on screen. The lines the shot sheet only describes (the meal Sayo lays out in
1-22, Tsumugi teaching the child in 5-04) and the laughs are written out too.

1. **Voices.** Each character has a voice per language and per age: Tsumugi at 7, 27 and 87 sound different.
   * The default engine is **Kokoro-82M** (Apache 2.0). It has English and Japanese voices and is fast on a CPU, so
     it runs on GitHub's free runners as well as the Mac.
   * Any other engine plugs in as a command (`"engine": "command"`), for example Qwen3-TTS through mlx-audio on the
     Mac, which takes a direction such as "restrained, holding back tears". The acting sheet's emotion, intensity and
     restraint are passed to it.
   * Each voice then gets its own treatment: pitch, and for Akari a hollow, shimmering timbre, like a voice from
     inside paper. Every line is set to the same loudness (-18 LUFS).
   * Lines are cached, so a change re-voices only the lines that changed.
2. **Placing lines.** Lines never overlap, and each starts at its cue or after the line before it, plus a breath.
   If the lines would run past the cut, they first start earlier, then the breaths shorten, then the speech is sped
   up by at most 15%. Anything still too long is listed in the review sheet, so the line can be rewritten.
3. **Lip sync** (kuchipaku), in every language, accurate enough to dub (`engine/audio/lipsync.py`).
   * The text gives each syllable its vowel shape (A, I, U, E, O) and says where the lips shut for m, b, p and ん.
     Japanese is read from the kana; English from the spelling. A Japanese line with kanji and no kana reading is
     refused, with the line named, rather than drawn with the wrong mouth.
   * The voice gives the timing. It is measured in the vowels' band (500 Hz to 3 kHz), so the hum of a shut-lipped
     m and the hiss of an s never open the mouth. Syllables sit on the loudness peaks (de Jong & Wempe 2009). Each
     closure lasts from where the vowel before stops to where the next is released.
   * The mouth moves in anime's few steps and is held on twos, so it reads as drawn mouth flaps. A closure never hides
     a vowel, even in fast speech. Each frame shows the sound a frame ahead, and a line's mouth is timed to the
     sample, not to the nearest frame.
   * Each line is checked against the limits viewers notice (ITU-R BT.1359: sound more than 45 ms before the picture,
     or the picture more than 125 ms before the sound). The check measures every phrase's start and end, every
     closure, and any mouth open in silence. The result goes in the review sheet.
   * While a character speaks, their smile or grief softens around the words. Akari has no mouth, so its light
     pulses as it speaks.
4. **Dubs.** Each language is placed and lip-synced on its own timing. A shot where someone speaks on screen is
   rendered once per language (`1-11.mp4`, `1-11.ja.mp4`), with its own frames, plan and `.blend`. A shot with no
   words on screen is rendered once for every language. `cgi.dubs` in `config.json` is `"all"` (the default) or
   `"none"`.
5. **In the cut.** `chapter_N.mp4` has English as the main audio track and Japanese as a second track; YouTube can
   carry both. Each language gets an `.srt` file next to it. Laughs are not subtitled. `chapter_N.ja.mp4` is the
   Japanese dub: the Japanese renders, under the Japanese voices alone. A dub never uses an AI finish, which is
   painted over the primary language's lips. A speaking shot whose dub is not rendered yet keeps its original
   picture, and the cut lists it as `undubbed` (the run log warns `finish.undubbed`).

```bash
python -m engine cgi voices --chapter 1           # voice, place and lip-sync every line of chapter 1
python -m engine cgi voices 1-11 --engine stub    # a dry run with a test tone instead of a model
python -m engine cgi subtitles --chapter 1        # media/cgi/subs/chapter_1.en.srt and .ja.srt
```

Kokoro needs `pip install "kokoro>=0.9.4" "misaki[ja]" soundfile` and espeak-ng, on Python 3.10 to 3.12. The model
downloads once from Hugging Face.

## Continuity at every cut

`python -m engine cgi continuity --chapter N` checks each cut between two shots of one scene. It reads the plans
(the cameras, marks, eyelines, light and props Blender would render), so it runs before anything is rendered:

| Rule | What breaks it |
| --- | --- |
| `axis` | The 180° rule. The camera crosses the line between two characters in the scene, so they swap sides of the screen. Singles count too. A shot on the line (neutral) or a camera move across it sets the line again; a cutaway does not. |
| `jump` | The 30° rule. A cut to the same subject that moves the camera less than 30° and changes the size less than 1.5×. |
| `eyeline` | Two looks that meet across a cut point the same way, or the same look changes direction. A look at someone off screen goes down the lens. |
| `light` | The key light moves more than 15°, changes colour or strength, or the ambient or a practical light changes within a scene. |
| `props` | A prop seen on both sides of a cut moves, turns or changes state (the bowl's seams), unless the first shot acts on it. |
| `position` | A character seen on both sides of a cut jumps more than 0.3 m or turns more than 45°, unless walking. |

The rules come from Arijon's *Grammar of the Film Language* and Bordwell and Thompson's *Film Art* (continuity
editing). A break that is meant is accepted in the shot's acting sheet, with the reason:
`"continuity": {"axis": "the shot sheet asks for her from behind, not turning"}`. The findings at each cut go in the
review sheet; the command exits with 3 while any is not accepted.

## What reaches a face

The finish paints a face from three things, and on 12 Dec each was looked at:

| Source | What it carried | What it lacked |
| --- | --- | --- |
| The depth guide | The head's outline and turn. | The face itself: no eyes, brows, nose or mouth. The 3D's lip sync and expressions never reached the finish. |
| The model sheet | A turnaround (front, three-quarter, side) and an expression sheet (Sayo: gentle smile, determined, sad with wet eyes; Tsumugi: laughing, frightened, crying). | Expression panels were matched only by the shot's one-line description, so they almost never reached a finish. There are no back views. |
| The prompt | Who each still shows, what is in frame, who is turned away. | The acting: nothing said what the face does, so every finish gave the same pleasant smile; nor what a back's hands do. |

Animation studios keep a face's acting upstream: the storyboard notes it, the key animator draws it from the
expression sheet, and the animation director corrects faces in nearly every cut. So:

* **The acting reaches the prompt** (`steps.acting_line`). For each face the camera sees, the line gives each
  beat's feeling as a face shows it, "held in" where the beat holds it in, whom or what she looks at when it is in
  frame, and whether she speaks. For 1-11: *Sayo: tender and warm, looking at the bowl; then sorrow held in,
  looking at the bowl; then tender and warm, a small smile, looking at Tsumugi. Sayo speaks.* A face seen from
  behind gets none.
* **Hands that work.** `staging/hands.py` gives every hand a palm, four fingers and a thumb, and a shape (relaxed, cup,
  flat, grip, point), and plans where each is. The acting sheet's actions, beside `hold` and `give`: a `strike` with a
  `who` (her hands swing the mallet), `turn` (the rice folded in the mortar between strikes), `shape` (mochi rolled
  between the palms) and `trace` (a fingertip along the bowl's seam, the seam turned to the camera). The layout check
  stops a finish whose words have hands at work that no action does (`work`), or whose framed hands the camera does not
  see (`framed`).
* **A skeleton under one skin.** `staging/body.py` decides every joint of a figure on every frame: the back bows as far
  as the hands need to reach, arches and drops through a swing (the knees give, the feet stay), turns, leans towards
  whoever a beat says ("leans a little closer"), breathes and shifts its weight; someone who walks steps. The renderer
  builds an armature from its bones, makes the clothes one mesh in a bind pose and weights them to it (`anime.Rig`),
  so a sleeve bends at the elbow. A model from VRoid keeps its own skeleton.
* **Rice that gives.** `staging/dough.py` is the rice in the mortar as a soft body: from where the mallet's end is on
  each frame, as staged, it is pressed, bulges round the blow, clings to the mallet as it lifts and keeps the print
  until hands fold it over. The renderer gives it a mesh for each frame that differs. A blow also stirs the lantern on
  its cord and the grass in its vase (`plan.quake`), and mochi gives between the palms.
* **A key frame first.** The guide is grey: it does not say which figure is the grandmother, so who she becomes is a
  throw of the dice (1-04, three finishes, three women). `finish-test 1-04 --keys 4` (finish-reel's `keys`) paints only
  a shot's first frame, that many times, for about a minute's price each; `key 1-04 picture.png` keeps the right one in
  `style_bible/keys/`, and the shot's finish starts from it. Staged anew, a shot needs a new key frame.
* **The 3D's own colours.** `colour_start=0.85` (a finish setting, null: off) starts the painting from
  the render's colours under that share of noise, not from noise alone, so indigo stays indigo and a lit lantern a
  lantern in every frame. For that the 3D's figures wear their sheets' colours (`cgi.characters.<name>.look`).
  At 0.95 the painter still rearranged 1-04; at 0.85 who, where and what they wear held. The 3D's ink lines come
  through. The look in words is `look`: `anime3d`, the owner's (2 Jan: high-end Japanese 3D CGI anime, soft cel shading,
  deeply emotional faces); `drawn` after style.txt; null for the first one.
* **The camera's own numbers.** A sheet's camera may give `frame` (metres the frame's height holds), `azimuth`,
  `elevation`, and for a view of the place `height` and `side`, where a word is not enough.
* **Each clip its own acting.** A finish longer than 81 frames is painted in clips; each is told only the beats it plays
  (`steps.clip_prompts`).
* **A back's hands reach the prompt** (`steps.hands_line`). A back has no face to act with and the sheets have no
  back view, so what the hands do is said from the same holds and gives the 3D poses the arms by, for a person the
  guide shows turned away and a prop it shows: *Tsumugi is seen from behind. Tsumugi's two bare hands take the bowl
  from Sayo, then hold it.* In 1-11 (frames 66-78) the finish painted her reaching arms as two rolling pins: a sleeve
  to the wrist and a small stub, and nothing in the references or the words to say "hands". The 3D's own sleeve and
  hand were part of it (see Sleeves and hands, above).
* **The expression panels are matched by the acting** (`steps.acting_words`, `steps.acting_times`). Each
  character's panels are matched against her own acting, beat by beat: the face each beat shows, its feeling
  and action, and the delivery of her lines said in it, not the shot's one line alone. One still is painted
  into the whole clip, so the panels come in order of how long the acting shows each face: in 1-11 Sayo's
  gentle smile (3.4 s of 6) comes before her sad face (1.4 s), whose sorrow held in is the prompt's to carry.
  A third still (`max_refs` 3) gives her the smile beside her front view and the bowl.
* **The mouth shows in the depth guide.** A drawn mouth is drawn 10% deeper there, the hollow a mouth is at a
  close-up's distance, so the shape the voices' lip sync and the beats give it (open on a vowel, closed, a smile)
  is in the guide. The eyes are not, so the stand-in's anime eyes do not override the model sheet's.

Still missing: back views on the sheets (the owner's), and lip sync as exact as a dub's (a lip-sync pass on the
finished clip with the shot's voices would give it).

## Props in hands, and the layout check

In a studio the layout artist stages what the storyboard's notes say (who holds what, where, how big) before
anyone animates or paints, and the animation director checks every layout before it moves on. The paint
department decides none of it. Here the AI finish is the paint: whatever the words ask for that the 3D does not
stage, the finish invents, and invents differently every take. On 8 Dec three finishes of 1-11 gave three bowls
(in her hands; as big as her and floating; in the air until her hand came up), because the words had Sayo hand
Tsumugi the bowl and the 3D had it on the porch floor with both pairs of hands empty.

So a prop can be held (`engine/cgi/acting/holds.py`), and the 3D stages it in the hands, at its size:

```json
{"prop": "bowl", "do": "hold", "who": "tsumugi"}
{"prop": "bowl", "do": "hold", "who": "sayo", "at": 1.5}
{"prop": "bowl", "do": "give", "who": "sayo", "to": "tsumugi", "at": 2.6, "until": 3.6}
```

A hold is for the whole shot, or from `at` (picked up from its place in the set); a give passes it from one pair
of hands to the other between `at` and `until`, over a little arc. Two props in the same hands go one to each
side, and a look at a held prop follows it. As key animation moves the arms with a prop, the stand-in's arms
move with it (`arm_motion`): each wrist on its side of the prop and each elbow by two-bone IK, reaching for it in
a pick-up; in a give the taker's hands are on it before the middle and the giver's leave after, so for a moment
both hold it. (With the bowl passed through empty air, the finish hung it from her hand on a stick.) And as
layout cheats a prop to camera, a held prop its holder's own body would hide (a child seen from behind, holding
the bowl in front of her) is moved the least, out to the camera's side and up, that shows it
(`present_to_camera`; the plan's `presented`): unseen, the finish painted it back into the grandmother's hands. Where the sheet
gives none for a prop, they are read from the beats and the description as a layout artist reads the board: a
verb of hands before the prop in a clause acts on it ("offers the bowl", "takes it"; not "the bowl holds a
memory"); a giving beat, then a taking one by someone else, is a give; anything else is a hold. A prop that moves
on its own (a mallet that strikes) is left to its own motion. The finish holds props to the 3D like the rest of
the set, so a staged bowl is painted where the 3D has it, as big as it is.

`python -m engine cgi layout --chapter N` (or `--shot ID`) prints each held prop and checks every shot:

| Finding | What it means |
| --- | --- |
| `hands` | The words put a prop in someone's hands and the 3D does not (no hold or give, and none could be read). |
| `unseen` | The shot names a prop its 3D camera does not see (from the newest render's `seen.json`). |
| `carry` | A prop held at the end of a shot is in the next shot of the scene with its holder, and no one holds it. |
| `views` | The camera sees a character from a side her model sheet has no view of (a turnaround's back view): a note for the owner, whose sheets they are. |
| `unbuilt` | The shot names a prop the 3D has no model of yet (the radio, the ink line, the seed cloth): the finish paints it from words alone. A note: it needs modelling in `render/blender/props.py`. |

The first three exit 3, and the finish test runs the check after its render and stops before asking for a GPU:
no unit is spent on a shot whose 3D does not stage what its words ask. A finding is accepted in the shot's sheet
with how the prop is staged instead: `"layout": {"bowl": "on the table beside her: she only looks at it"}`. The
findings and the held props go in the chapter's review sheet.

## The emotional arc

`python -m engine cgi arc --chapter N` shows how the chapter feels, shot by shot, beside how it is meant to feel.

* Every emotion has a place on Russell's circumplex of affect: valence (unpleasant to pleasant) and arousal (calm to
  excited). A beat sits at its intensity times that place. A shot feels like its beats, each for as long as it lasts.
* The intended arc is `style_bible/arc.json`. For each chapter it is either points in the chapter's time, or one of
  the six shapes Reagan et al. found most stories follow (rags to riches, tragedy, man in a hole, Icarus, Cinderella,
  Oedipus).
* The report gives each shot's distance from the arc, how closely the chapter's valence follows it (a correlation),
  and which of the six shapes the chapter actually reads as. Shots more than 0.4 off go in the review sheet.
* With `"fill_drafts": true`, a drafted shot whose description gives no feeling plays the arc's feeling at that
  moment. In chapter 1, Sayo shapes the mochi with tenderness and presents the dishes bittersweet. Hand-written
  beats are never changed.

## The culture pack

`style_bible/culture.json` holds display rules: how a feeling is shown, by whom, and in front of whom. They follow
Ekman and Friesen's display rules and Matsumoto's measurements across cultures. In Japan, sadness and anger are played
down, the more so before others, and a child's open feeling is allowed. A rule's `when` names emotions, ages (from each
character's look by chapter), who else is in the shot, and intensity. Its `then` sets the most or least restraint, a
scale on intensity, where to look, and a held pause (*ma*).

The rules are played into every acting sheet, but a hand-written beat keeps every field it gives. Restraint is played
the anime way: the mouth and brows move less, and the eyes do more. `python -m engine cgi culture --chapter N` lists
every change. In chapter 1 the hand-written sheets already hold Sayo's grief in, so the pack adds held poses after the
strongest beats and gives the drafted 1-22 the elder's held-in grief, eyes down.

## Automated end to end

`python -m engine cgi auto --chapter N` makes a chapter with no one at the keyboard:

1. **Voices:** every line voiced, placed and lip-synced in every language.
2. **Render:** every shot built and rendered (previews, or `--final` for 4K), and each speaking shot again for each
   dub. A shot whose plan has not changed since its last render is skipped. `--shard 2/8` takes one share of the
   shots, so several machines can work on one chapter.
3. **Finish:** the storyboard, the chapter cut with its dialogue tracks and subtitles, a dubbed cut per language,
   and `media/cgi/review-chN.json`. For each shot, the review sheet holds:
   * the intent from the acting sheet;
   * three frames to judge;
   * the lines placed in it, and any line that runs over;
   * each spoken line's lip sync check, in every language;
   * the continuity findings at the cut into it;
   * its feeling against the emotional arc, and the culture rules that shaped its beats.

`.github/workflows/cgi.yml` runs the three stages on GitHub's free runners, splitting the renders across a matrix of
machines. It runs when acting sheets, scenes, sets, lights, dialogue, the arc, the culture pack or the CG code change
on `main`, or when started by hand.
The board, the cut, the dubbed cuts, the subtitles and the review sheet are uploaded to the release `cgi-chN`. Claude reviews them,
edits the sheets, sets and lines, and pushes, which starts the next round.

Nothing waits for a person. A sheet set to `"status": "hold"` is skipped: that is the owner's veto. Anything that
costs money (Colab units, a paid model, a cloud GPU) still needs the owner.

## On the Mac: first run

1. Install **Blender 5.3** from blender.org (free). In Blender, go to Edit → Preferences → Get Extensions, search for **VRM**,
   and install it.
2. Pull the repository, then check:
   ```bash
   cd ~/Documents/Projects/mochizuki && git pull && source .venv/bin/activate
   python -m engine cgi check
   ```
3. Render the opening shot, the mallet falling into the mortar, as a preview, then the whole of chapter 1 as a storyboard:
   ```bash
   python -m engine cgi render 1-02 --preview
   python -m engine cgi render --chapter 1 --board
   ```
   Clips, frames, plans and `.blend` files go in `media/cgi/<shot>/`, and the board in `media/cgi/board-ch1.png`.
   Logs go in `media/cgi/logs/cgi.jsonl`.
4. Make a character in **VRoid Studio** (free, Mac) and export it as VRM to `assets/characters/tsumugi-07.vrm`
   (see `assets/characters/README.md`). Shots with Tsumugi now use her instead of the stand-in.
5. Act a hero shot. Install **Live Link Face** on the iPhone (free), choose the ARKit mode, record yourself playing 1-05
   (the laugh), and AirDrop the CSV:
   ```bash
   python -m engine cgi capture 1-05 --who tsumugi ~/Downloads/take.csv --start 0.4
   python -m engine cgi render 1-05 --preview
   ```
   A plain video works too (MediaPipe; `pip install mediapipe` first): `cgi capture 1-05 --who tsumugi take.mov`.
6. Final 4K: drop `--preview`. Add `--prores` for the edit in Resolve.

Useful, and none of these needs Blender:

```bash
python -m engine cgi sheets --chapter 1        # every shot's acting sheet, one line each
python -m engine cgi sheet 1-11                # one in full: copy it into style_bible/acting.json to edit
python -m engine cgi continuity --chapter 1    # the cuts that break a continuity rule (exit 3 while one is open)
python -m engine cgi layout --chapter 1        # held props, and what the words ask that the 3D does not stage
python -m engine cgi arc --chapter 1           # each shot's feeling against the intended arc
python -m engine cgi culture --chapter 1       # what the display rules change in each sheet
```

## What to train (and what not)

* **A character LoRA per character, for the stills** (already wired: `mac-worker --train-lora`). Render the VRoid model
  on a turntable in Blender: 30 views, a few expressions, a few lights. Train Z-Image on those renders. Every still,
  poster and thumbnail is then on model, because the training images are the model.
* **A face mapping per character** (`retarget.fit_mapping`). You hold 6–10 poses (neutral, smile, laugh, sad, surprised,
  angry, and each mouth vowel) in front of the iPhone. It fits a ridge regression from ARKit's shapes to the character's
  shapes. Training takes milliseconds. This only matters for models whose shapes are not VRoid's.
* **Later, a style LoRA for an AI finish** (phase 3, needs a GPU). A Wan 2.2 5B LoRA trained on your approved key art and
  toon renders, so a finish pass on hero shots stays in the film's look.
* **Not** training or fine-tuning a video model. There is no dataset, no compute, and it would not solve coherency.

## Research borrowed

| Work | What we take from it |
| --- | --- |
| Russell, circumplex of affect (1980); Reagan et al., six emotional arcs of stories (EPJ Data Science, 2016) | The emotional arc: feelings as valence and arousal, and the shapes a chapter can follow. |
| Ekman and Friesen, display rules (1969); Matsumoto, display rules across cultures (1990, 2008) | The culture pack: how much of a feeling shows, by whom and before whom. |
| Arijon, *Grammar of the Film Language* (1976); Bordwell and Thompson, *Film Art* | The continuity supervisor's rules: the line of interest and neutral shots, eyeline matches, the 30° rule. |
| de Jong and Wempe, syllable nuclei (Behavior Research Methods 41, 2009); ITU-R BT.1359 | Lip sync: syllables on the loudness peaks, and the sync limits viewers notice (45 ms sound first, 125 ms picture first). |
| AniMatrix (Tencent HY, arXiv 2605.03652, 2026) | Anime is conventions, not physics, so make them explicit categorical directives. That is the acting sheet's fixed vocabulary of framing, timing, emotion and restraint. |
| One Euro filter (Casiez, Roussel, Vogel, CHI 2012) | Smoothing a captured face without lag on fast moves. |
| Ramer–Douglas–Peucker | Turning continuous capture into key poses, so motion reads pose to pose. |
| Wan-Animate (arXiv 2509.14055) and Wan-Animate-2 (Apache 2.0, Aug 2026) | Transfers a performer's body and face onto a character image. This is the generative alternative for a hero shot, and a candidate finish pass. It needs a CUDA GPU. |
| Diffutoon-2 (arXiv 2611.30945, Nov 2026) | Toon shading with a video diffusion model, guided by the outlines and blurred colours of the input. This is the shape of the phase-3 finish on our own renders, which already have clean outlines and colour. |
| TurboDiffusion (arXiv 2512.16093), Wan2.2-Lightning, FastWan 5B MLX (3 steps) | Any video model we still run uses a 3–4 step distilled version, not 40–50 steps. |
| SAM 3D Body (Meta; SAM License, commercial use allowed) | Body capture from an ordinary video, on the MHR rig rather than SMPL, whose licence forbids commercial use. Phase 2, on a Kaggle or Colab GPU. |
| Audio2Face-3D (NVIDIA Open Model License) | Faces from the recorded dialogue, with an emotion input. A phase-2 option for lines that are not captured. |
| AnimaMimic (CVPR 2026) | Animating a rigged mesh from a video model's motion. This is the "AI reference actor" route if you do not want to act a shot. |
| Blender 5.3 (Nov 2026) EEVEE Material Lighting nodes | Per-light control in shaders. This is the upgrade path for the toon shader: different shadow shapes per light, and normals bent on the face. |

## Next phases

**Phase 2: bodies and words.**
* Body capture from video: SAM 3D Body on a GPU writes BVH files, which are retargeted to the VRM humanoid. MediaPipe pose
  on the Mac is the fallback.
* Lip sync is done: per language, checked against broadcast limits. Audio2Face-3D is the upgrade for close-ups that
  need the full face to speak.
* Sets for chapters 2–5, the lunar colony and Akari's swarm.
* Spring-bone hair and sleeves.
* Physics for the chapter 4 action, where Blender's rigid bodies and low gravity do what video models cannot keep consistent.

**Phase 3: finish.**
* Compositing (built: `engine/composite.py`, the 撮影 / satsuei pass): each finished shot photographed with its
  scene's look, by its 3D. The finish paints every shot on its own and sharp everywhere (its guides are), so this
  pass steadies its colour over time, moves it part of the way to the scene's colour key (the art board every
  background of a location is painted from), lays aerial perspective by real distance (the depth guide and the
  3D's near and far), puts back the 3D camera's own depth of field (thin lens: its lens, f-stop, sensor and focus,
  which the guide render now writes into `seen.json`'s `camera` and the finish job carries; what the finish painted
  nearer than the 3D, a bowl held out where the 3D's hands are empty, keeps the finish's own depth from Depth
  Anything, so the focus needs torch), gives the brightest
  light its diffusion glow, and adds a vignette and grain. The look is `engines.ai_finish.composite` (a scene can
  set its own). `python -m engine composite`, and the `finish-check` workflow for every finish test, write
  `<finish>-composite.mp4` beside the finish with a before/after picture; `sequence-cut --composite` cuts the
  composites. There is no light wrap: the painted figures do not sit exactly on the 3D's, and a matte-driven wrap
  drew a second outline.
* An optional AI pass on hero shots, conditioned on our own depth or lines (built: `engines.ai_finish`,
  the worker's `WanFinish`, guide passes from `render/blender/guides.py`; the first GPU test is in the README).
  Every guide comes with a people pass (each figure white, the rest black), so the finish can hold the 3D firmly
  on the set (`set_conditioning_scale`) and softly on the characters (`conditioning_scale`), and keep the sheets
  at their own strength (`ref_conditioning_scale`), a prop's still at its own (`prop_conditioning_scale`: the 3D
  gives a prop its size, its still only its look). `python -m engine finish-check` (and the `finish-check`
  workflow, for any finish test) checks a finished shot against its 3D: things made up where the 3D is open,
  pop-ins where it is still, and jumps where chained clips meet.
  A sequence is finished shot by shot: the finish-test workflow with `then` (the shots after this one) starts
  each next test once one is done, with the same settings (`colab_only` keeps Kaggle's GPU hours for the
  account's other notebooks), and with `sequence` the last one starts the `sequence-cut` workflow
  (`python -m engine sequence-cut 1-01..1-17`): the shots in their newest finishes, at the finish's size,
  under the chapter's dialogue and subtitles, a shot not finished yet in its 3D render, on the release
  finish-tests as `seq-<first>-<last>-<UTC>.mp4`.
* ProRes into Resolve.

## Risks, plainly

* **The look depends on craft.** A VRoid model with default shading looks like a game avatar, not a feature film. What
  lifts it is the shading (two shadow tones, face normals bent towards a clean shadow shape), the light rigs, the camera,
  and later the finish pass. Expect several iterations on the shader and lights for the first scene.
* **The acting is only as good as the actor.** Capture gives exactly the performance it is given. For the hero shots, you
  or someone you cast acts them. The procedural beats are for the rest.
* **Kneeling is approximate** until body capture: arms down, thighs forward, shins folded.
* **Synthetic voices are not actors.** Kokoro is clear and warm but has a narrow emotional range; it will not cry or
  break on a word. The quiet lines suit it. For the lines that carry the film (Sayo's "So we made it better", Tsumugi's
  "No. It's finished."), an engine that takes directions (Qwen3-TTS) or a cast actor will be better, and both plug in
  without changing anything else.
* **Lip sync reads English from its spelling.** Anime's five mouth shapes forgive a lot, but an irregular word (one,
  iron) can get the wrong vowel shape. The timing and the closures come from the voice, so they hold. The sync check
  measures timing, not shapes, so watch one dubbed close-up per chapter yourself. Japanese is exact when its kana
  reading (`ja_kana`) is.
* **The checks are rules, not taste.** The continuity supervisor, the arc and the culture pack flag and fill; they do
  not decide. A deliberate break is accepted with its reason, and `arc.json` and `culture.json` are drafts until you
  approve them.
* **Characters made from code are simple.** They have mitten hands without fingers, clothes without folds, and hair
  in clumps. They act, and read as anime characters, but a modelled character (VRoid) or the phase-3 finish pass will
  look richer. They do not yet hold props: in 1-04 the mallet swings in front of Sayo while her arms hang.
* **Licences checked:**
  * Blender's output is yours.
  * The VRM add-on is MIT/GPL.
  * Models you make in VRoid Studio may be used commercially (pixiv's VRoid Studio guidelines; check the licence of any
    preset or third-party item).
  * MediaPipe is Apache 2.0. Live Link Face is a free app; the CSV it records stays on your phone until you share it.
  * SAM 3D Body's licence allows commercial use.
  * Audio2Face-3D is under the NVIDIA Open Model License.
  * Wan is Apache 2.0.
  * Kokoro-82M and its voices are Apache 2.0; its Japanese reader (misaki, pyopenjtalk, UniDic) is BSD-licensed.
  * The sample VRM used to test the importer (Seed-san, VRM Public License) is not in the repository.

## How it fits the rest

* Reference stills and keyframes, from Colab, Kaggle or the Mac, become design work: character sheets for building the
  VRoid models, colour keys for the light rigs, and storyboards.
* GPU backends remain for the GPU-only extras of phases 2 and 3.
* `assemble` cuts the chapter from CG renders when `cgi.use_in_cut` is on, falling back shot by shot to takes, keyframes
  and cards.
* Gates are unchanged. You approve acting sheets (`"status": "approved"`), the arc and the culture pack (the same
  `status` field in `arc.json` and `culture.json`), the board and the animatic.

## Sources

* AniMatrix: https://arxiv.org/abs/2605.03652
* Wan-Animate: https://arxiv.org/abs/2509.14055
* Wan-Animate-2: https://huggingface.co/Wan-AI/Wan2.2-Animate-2-14B
* Diffutoon-2: https://arxiv.org/abs/2611.30945
* TurboDiffusion: https://arxiv.org/abs/2512.16093
* HoloCine: https://arxiv.org/abs/2510.20822
* AnimaMimic: https://arxiv.org/abs/2512.14133
* SAM 3D Body: https://github.com/facebookresearch/sam-3d
* Audio2Face-3D: https://arxiv.org/abs/2508.16401
* VRoid Studio guidelines: https://vroid.com/en/studio/guidelines
* VRM Add-on for Blender: https://github.com/saturday06/VRM-Addon-for-Blender
* MediaPipe Face Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
* Live Link Face: https://apps.apple.com/us/app/-/id1495370836
* Blender 5.3: https://digitalproduction.com/2026/11/11/blender-5-3-splat-happens-and-everything-else-gets-better/
* de Jong and Wempe, syllable nuclei (2009): https://doi.org/10.3758/BRM.41.2.385
* ITU-R BT.1359, relative timing of sound and vision for broadcasting: https://www.itu.int/rec/R-REC-BT.1359
* Russell, a circumplex model of affect (1980): https://doi.org/10.1037/h0077714
* Reagan et al., the emotional arcs of stories (2016): https://doi.org/10.1140/epjds/s13688-016-0093-1
* Ekman and Friesen, the repertoire of nonverbal behavior (1969): https://doi.org/10.1515/semi.1969.1.1.49
* Matsumoto, display rules across cultures (1990): https://doi.org/10.1007/BF00995569
* Matsumoto et al., mapping expressive differences around the world (2008): https://doi.org/10.1177/0022022107311854
* Arijon, *Grammar of the Film Language* (1976), and Bordwell and Thompson, *Film Art*: books, on continuity editing
* Local video models and licences, Nov 2026: https://vdf.ai/blog/best-local-video-generation-models/
