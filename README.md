# Eye blink for 3D characters

A skill for Claude Code, and for anyone with Blender and Python. It gives a 3D human face a natural blink, calculated from the open face.

![Bad, good and realistic blink from the front](references/three-versions.jpg)

*The same character three times, rendered in Blender: a blink bent over from an older face, the one these scripts are based on, and the realistic close-up. The [film](references/three-versions.mp4) shows them in motion, from the front and from the side.*

## Two methods

**A. Game blink.** Shape keys for both eyes, a half-way shape that rolls the lid over the eyeball, a second skin map for the shut lids, and the timing as a formula. Made for real time; there is a guide for Unreal.

**B. Realistic close-up.** All of A, plus a new eye with a clear cornea and a fibrous iris, a pupil that answers to light with the delay of a real one, window light, and a rendered film.

Both begin the same way: study real photos, draw guide lines on the reference, and correct the model until a script says that every line meets. Then check the shut eye from the side as well.

## Install

```bash
git clone https://github.com/dark13b/eye-blink ~/.claude/skills/eye-blink
```

Then ask Claude Code for what you need, for example "make this character blink" or "give her a realistic eye with a pupil that reacts to light". Without Claude, follow [SKILL.md](SKILL.md) by hand; every step is one command.

You need Blender 5.2, `ffmpeg` for films, and a Python with numpy, scipy, OpenCV and numba. Tested on Windows 11 only.

## Try it without a face of your own

```bash
python scripts/selftest.py "<path to blender>" selftest
```

It builds two eyes from formulas, runs both methods on them, and ends with `SELF-TEST PASSED`. It also checks that bad blinks and wrong lines are refused.

![The eye from formulas with method B](references/demo-realistic.jpg)

*What method B makes from the formula eye: wide pupil, narrow pupil, shut from the front and from the side.*

## What is in here

| | |
|---|---|
| [SKILL.md](SKILL.md) | start here: choosing a method, research, guide lines, method A |
| [references/realistic.md](references/realistic.md) | method B step by step, and the sources of the pupil model |
| [references/how-we-got-here.md](references/how-we-got-here.md) | what failed on the way, and how the calculation works |
| [references/unreal.md](references/unreal.md) | from Blender into Unreal |
| `scripts/` | the tools; each one explains itself at the top of its file |

## Honest limits

- Tried on two characters and the formula eye. The second character passed 18 of 20 checks.
- The realistic film of our character has hand work that the scripts do not make: tear line, pore map, strand lashes, and the final shape of the shut lid.
- The general scripts' output has not been imported into Unreal yet. The blink they were made from runs there.
- The character herself is not included, only renders of her.

Made by Hasan ([@darkzayni](https://x.com/darkzayni)) for the game BATTI. The code was written by Claude Code under his direction.

## Licence

[MIT](LICENSE) for the code and the text. The pictures and the film of the character (`three-versions.*`, `good-blink.jpg`) are shown as examples only and are not part of it.
