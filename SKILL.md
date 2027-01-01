---
name: eye-blink
description: "Give a 3D human face a natural eye blink, with ready code and two methods. Method A is the game blink: eyelid shapes, a second skin map for the shut lids, and timing for Blender and Unreal. Method B is the realistic close-up: a new eye with cornea and iris, a pupil that reacts to light as the eye opens, window light and a rendered film. Both start with research on real photos and with guide lines that are corrected until the model meets them. Use it whenever the eyelids of a 3D character have to close or look wrong when they do: blink, wink, eyelid, eyes don't close, eyeball pokes through the lid, swollen shut lid, eyeBlink shape keys or morph targets, sleeping face, dead stare. Also for a realistic eye, iris, cornea, pupil reaction or pupil dilation in Blender, and for asking why a blink looks fake. Not for brows and mouth shapes, flat 2D eyes or animals."
---

# Eye blink

The upper lid rolls down over the eyeball and lands low, on the slanted top of the lower lid. The lower lid only slides about a millimetre toward the nose. Almost nothing else moves.

The scripts calculate that from the open face. Your part is to research the look, draw the guide lines, name the pieces of the scene, read the checks and look at the pictures. [good-blink.jpg](references/good-blink.jpg) shows a right one: open, half and shut, from the front and both sides.

## Choose the method

| | A: game blink | B: realistic close-up |
|---|---|---|
| For | games, avatars, anything in real time | rendered stills and films |
| Eye | the one the face already has | a new one: wet white, clear cornea, real iris |
| Pupil | does not change | opens in the dark, shrinks with a delay when light comes in |
| Result | shape keys, shut-lid map, timing formula | all of A, plus the eye, the light and a film |
| Cost | about two minutes of computing | the same, plus the render |
| Steps | 1 to 8 below | [realistic.md](references/realistic.md), which uses steps 1 to 6 below |

If the request does not say, take A. Take B when somebody asks for realism, a close-up or a pupil.

## Always first: research, then lines

Do these two for both methods, every time. They are where the real faults were found; the numbers of the checker came later.

**Research.** Look at real photos before touching the mesh: an open eye, a gently shut eye from the front, and a shut eye from the side. Note what you see and link the source. Only look: other people's photos do not belong in the project. Then look at the character's own concept art. If it shows no shut eyes, an image tool can redraw the concept with shut lids in the same framing. That is a help for comparing, not proof. In the photos we studied, a gently shut eye has:

- a soft hollow between brow and eyeball, deepest beside the nose, and only then the round of the ball
- a closing line that is nearly level, sagging by 3 to 15 % of its width
- an outer corner about 2 mm lower than on the open eye
- upper lashes that hang down in a fan
- a soft passage from the lid to the side of the nose, no upright edge

**Lines.** Draw these on the reference: border of the upper lid, border of the lower lid, both corners, fold, and the edge of the iris. Lay them over the model and measure:

```bash
"$PY" "$S/guide_lines.py" head.npz reference.png lines.json look.png
```

`head.npz` comes from steps 1 and 2. `"$PY" "$S/guide_lines.py" -h` explains `lines.json`. It ends with `ALL LINES MEET`, or with `NOT YET` and the lines that are off. Open `look.png`, correct the model (or a line you drew wrong), and run it again. **Go on until it says `ALL LINES MEET`**, and only then make the blink. If a line cannot be met, for example because the face is final, say which one and by how many millimetres.

When the lids are shut, do the same by eye: put the render beside the photo and the concept in the same crop, from the front and from about 60° to the side. Trace the closing line, the hollow and the lashes on both. Correct, render, compare, until nothing on the list above is wrong.

What comes out:

- Four shapes: `eyeBlinkRight`, `eyeBlinkLeft`, and a `...Half` for each. With `c` = 0 open to 1 shut, `position = open + c*Blink + 4c(1-c)*BlinkHalf`. "Right" is the character's own right eye.
- A second skin map for the shut lids.
- A copy of the Blender scene with two sliders, and ten seconds of natural blinking if wanted.
- The timing as a formula for any engine.

## Before you start

1. **Finish the open eye first**: shape, lashes, skin map. A blink belongs to exactly one mesh. After any change to the face, run the steps again (two minutes). The first check refuses a blink that was made for an older version.
2. **Look at the eyeball.** It should be round and sit right behind the lids. Step 2 prints its size and warns if it is not round. An eyeball inherited from an older version was egg-shaped by 2.2 mm, and hours of work on the lids around it were lost.
3. **Set four names.** In Git Bash, again in every call, or keep all commands in one small script:

```bash
S="$HOME/.claude/skills/eye-blink/scripts"
BL="/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
F="--factory-startup --disable-autoexec --python-exit-code 1"
PY="python"
```

   `PY` is a Python with numpy, scipy, OpenCV and numba. Blender's own has no scipy, so the calculation runs outside. If `"$PY" -c "import numpy, scipy, cv2, numba"` fails, make a new one with the tested versions. That downloads about 130 MB, so ask first:

```bash
uv venv --python 3.12 env
uv pip install --python env numpy==2.2.6 scipy==1.15.3 opencv-python-headless==4.12.0.88 numba==0.61.2
PY="$PWD/env/Scripts/python.exe"
```

4. **Run the self-test** if this skill has not run on this computer yet, if a script was changed, or if you are not sure. It builds two eyes from formulas, sends them through every tool in the right order, writes only into its own folder, and ends with `SELF-TEST PASSED` after two to five minutes, longer if the graphics card is busy:

```bash
"$PY" "$S/selftest.py" "$BL" selftest
```

## Method A: the steps

Work in an empty folder of the project, not in the skill. The scene itself is only read; every result gets a new name.

**1. Read the open face.** The first call lists the scene, the second writes the file.

```bash
"$BL" -b head.blend $F -P "$S/dump_head.py"
"$BL" -b head.blend $F -P "$S/dump_head.py" -- head.npz --skin Face --eye Eye Iris --lash Lash --brow Brow --image "Face Color" skin.png
```

The list shows for every material how many faces it has, where it lies and which images it uses. `--skin` is the material the eyelids are made of; neck, scalp and body can stay out if they have their own. The eyes are the two round pieces behind the lids, the lashes a thin band right in front of them. Hair, body and clothes are not needed. `--image` saves the colour image of the skin for step 5; leave it out if you have that file, or if the skin is one plain colour.

A name is an object, a material or `object/material`, and `*` stands for any letters (`"*Eye_L"`). Iris and cornea belong to `--eye`: a forgotten cornea will stick through the shut lid. A tear line with a material of its own goes to `--wet`. If the face does not look toward -Y, the script says which `--front` to add.

**2. Find the lid lines, and look at them.**

```bash
"$PY" "$S/head.py" head.npz lines.png
```

Open `lines.png`. Red has to run on the border of the upper lid, green on the lower one, both into the pink corners. Blue has to follow the fold and stay above both corners. Everything later stands on these lines. If one is wrong, draw it yourself: 5 or more points in pixels of `lines.png`, from corner to corner, and only the wrong lines.

```json
{"Right up": [[142, 270], [200, 220], [320, 195], [440, 222], [505, 272]], "Left crease": [[790, 215], [860, 160], [975, 138], [1090, 165], [1150, 210]]}
```

```bash
"$PY" "$S/head.py" head.npz lines.png trace.json
```

If it prints `COARSE`, the edges at the lids are longer than 1.2 mm and the shut lid would get folds. Split them, then start again at step 1 with the new scene:

```bash
"$BL" -b head.blend $F -P "$S/finer_lids.py" -- head.npz head_finer.blend
```

**3. Calculate the blink.**

```bash
"$PY" "$S/make_blink.py" head.npz blink.npz
```

**4. Check it, and look at it.**

```bash
"$PY" "$S/check.py" head.npz blink.npz sheet.png
```

It ends with `ALL PASSED` and exit code 0, or names what did not pass. Then open `sheet.png`: both eyes from the front, 45° and 80°, at 0, 25, 50, 75 and 100 %. Look for one clean line, a lid as round as the ball behind it, quiet corners, and lashes that hang. Look at the side views for the hollow under the brow: if the shut lid fills it and looks swollen, set `HOLLOW` at the top of `make_blink.py` to 1.5 or 2 (mm) and do steps 3 and 4 again.

**5. Make the second skin map.** Skip this if the skin is one plain colour. The fold is a squeezed dark line while the eye is open and spread-out skin when it is shut, so one map cannot suit both. `skin.png` is the finished open map.

```bash
"$PY" "$S/lid_paint.py" head.npz blink.npz skin.png skin_shut.png
"$PY" "$S/check.py" head.npz blink.npz sheet_skin.png --skin skin.png --shut skin_shut.png
```

Open `sheet_skin.png` too. The shut lid takes 80 % of its colour from the skin around it. For lids with make-up put a `0` at the end of the first command, so that the make-up stays when they shut. The check of the lid colour then fails, and that is right.

**6. Put it into a copy of the scene.** `Face` is the skin material.

```bash
"$BL" -b head.blend $F -P "$S/apply_blink.py" -- head.npz blink.npz head_blink.blend --shut Face skin_shut.png --play 10
```

**7. Look at the real skin, then at the motion.** Step 6 prints the pictures at which the blinks begin. For one that begins at picture 17:

```bash
"$BL" -b head_blink.blend $F -P "$S/shoot.py" -- head.npz real.png
"$BL" -b head_blink.blend $F -P "$S/shoot.py" -- head.npz film.png --film 16 30
```

- `real.png`: the shut lid looks like the skin around it. Same colour, no pale or grey patch, no brown blot, a soft fold, one thin line at the lashes. If the colour is off, do step 5 again with a `1` at the end, then step 6.
- `film.png`: both eyes go down together within two or three pictures, stay shut for about two and open over five or more. No eyeball comes through on the way.
- If the form is wrong, go back to `lines.png` first.

**8. Into the game.** Read [unreal.md](references/unreal.md). It has the shading step, the export and import settings, and the C++ that drives the lids.

Show the person who asked `real.png`, or let them open `head_blink.blend` and press the space bar. What counts is whether it looks like a person closing an eye, not the check list.

## If a check fails

Find the cause before touching a limit. Once the closing line failed on a new face by .1 mm, and the limit was right: the code took a direction from half a millimetre of border. If you do widen one for a special face, say so and show the picture that justifies it.

| Fails | Look here first |
|---|---|
| file was made for this face | The face changed. Run step 3 again. |
| no eyeball in sight | `lines.png` at that corner. A piece of the eye missing in `--eye`. |
| no hole, no skin inside out | Edges too long (step 2), or skin that is not joined around the eye. |
| lid stays in front of the eyeball | The `...Half` shape is missing or not driven. An eyeball that is not round. |
| closing line, lower lid | A jagged red or green line: trace it. |
| one round dome without folds | Very deep-set eyes give a flatter lid. Judge by the picture. |
| no crushed fold | The blue line runs down into a corner: trace it higher. Or edges too long. |
| lashes | Lashes and brows under one name, or lashes joined to the skin. |
| shut lid has the colour of the skin around it | Step 5 with a `1` at the end. Lids with make-up differ on purpose. |
| colour edge or dark line on the shut lid | A shut map painted for another blink: run step 5 again. |

The painter refuses a map that cuts the lids into scraps. Then the lids need new map coordinates in one piece, or the open map stays and the painted fold remains visible on the shut lid.

**Numbers do not see everything.** A crushed fold once passed every check but one, a hard paint edge passed all of them, so did a grey patch on both shut lids until somebody new looked at the picture, and a dark mark on the lid only showed in the running game. That is why steps 2, 4 and 7 end with looking.

## Timing

`t` is the time in seconds since the blink began, `k` counts the blinks:

```text
t <= .13 :  s = clamp(t/.08, 0, 1);  c = s*s*(3 - 2s)          shuts in 80 ms, stays shut 50 ms
t >  .13 :  u = 35*(t - .13);        c = (1 + u)*exp(-u)       opens softly, 97 % after 284 ms
blink k begins at  3.5k + 1.6*frac(sin(12.9898k)*43758.5453)   17 a minute, gaps of 2 to 5 s
```

`"$PY" "$S/timing.py" 30 60` prints the picture-by-picture values. The hold matters: without it a blink at 30 pictures a second can miss the shut moment, and the eye never quite closes. Real blinks take 76 ms down and 58 ms shut (Kwon 2013).

## What it cannot do

- Tried on three faces only: two characters and the one from formulas. The first character passes everything. The second needed `finer_lids.py`, passes 18 of 20 checks, and keeps a painted fold line on the shut lid.
- Finer mesh is not always better: 1.2 mm edges were right, 1.0 and .8 mm brought crushed skin at one outer corner.
- The closing line is made from the lower lid of the open eye. It can come out more bent than in photos, and the outer corner sinks less than the 2 mm seen there. `make_blink.py` has no setting for that yet: say so, or correct the shut shape by hand.
- Lids do not follow the gaze. A squint or a smile needs its own shapes.
- Upper and lower lashes cross when shut. Views from above and below are not measured.
- Run only with Blender 5.2 on Windows. The versions in the recipe for a new Python are tested, the download itself is not.
- The blink these scripts were made from ran in Unreal. What the general scripts make has not been imported there yet.

## Read more

- [realistic.md](references/realistic.md): method B, step by step.
- [how-we-got-here.md](references/how-we-got-here.md): what failed on the way, how the calculation works, the numbers and the sources. Read it before changing `make_blink.py`.
- [unreal.md](references/unreal.md): the way into the game.
