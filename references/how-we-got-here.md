# How we got here

The record behind the scripts: what failed, what fixed it, how the calculation works, the numbers and the sources. Read it before changing `make_blink.py`, so the same dead ends are not walked twice.

1. [The blink that was rejected](#1-the-blink-that-was-rejected)
2. [What was changed about the way of working](#2-what-was-changed-about-the-way-of-working)
3. [Faults on the way, and what each one was](#3-faults-on-the-way-and-what-each-one-was)
4. [How the calculation works](#4-how-the-calculation-works)
5. [Numbers](#5-numbers)
6. [From one face to any face](#6-from-one-face-to-any-face)
7. [Sources, and what is our own](#7-sources-and-what-is-our-own)
8. [Still not perfect](#8-still-not-perfect)

## 1. The blink that was rejected

30 December 2026, the character Iman of the game BATTI. Hasan, who directs the project, saw the shut eyes and wrote (translated): "Is this really how an eye closes, when a person blinks?" Then he asked for one agent that studies how eyes blink and applies it.

Measured afterwards, worst first:

1. The line where the lids meet was wavy: 4 and 5 bends instead of one.
2. The lid was crumpled, with a second fold over 95 % of its width.
3. A hard grey-beige patch in the skin colour (steps of 25 and 46 out of 255).
4. The lid was flat. Nothing showed that a ball lies behind it.
5. A gap in the outer third: 55 and 48 mm² of eyeball in sight.
6. A ragged lash line, the outer lashes still pointing up.
7. The lower lid was pushed up by 1.1 to 2.6 mm, and brow, nose and cheek moved too, by up to 1.7 mm.

It failed 19 of the 22 checks that were written later.

How it had been made: the closed lids of an older version of the face were bent onto the new eye, in two attempts. That cannot work well, because the new eye has another opening, and lids that met before no longer meet.

## 2. What was changed about the way of working

- **First find out how an eye closes, then calculate that.** The upper lid does nearly all the travel. The lower lid slides toward the nose and hardly rises. The lids meet low. The eyeball steps back a little. Sources in part 7.
- **The blink is calculated from the open face**, not copied, not sculpted. So it can be made again in seconds when the face changes. The face changed three times that day.
- **The checker was written together with the calculation.** Every fault that the eye found became a number with a limit. The rejected blink has to fail, otherwise the checker is worth nothing.
- **Look anyway.** Four faults passed all numbers and were seen only in a picture, one of them only in the running game.
- One agent, one task, the inputs named. From 08:46 to 13:05, about four and a quarter hours, most of it on the shape.

## 3. Faults on the way, and what each one was

| What was seen | Cause | What fixed it |
|---|---|---|
| The eyeball cuts through the lid halfway, by up to 1.03 mm | A shape key moves points in a straight line, a lid moves on an arc | A second shape for the middle, zero at both ends: `4c(1-c)` |
| The lid edge turned the wrong way | A search for "inside of the lid" leaked through the drawn lid line | The lid borders are rows of real mesh points, so the skin is cut into two sides |
| Notch at the outer corner, jagged fold | The fold was unrolled point by point | One smooth curve on the shut lid, and a second skin map |
| Broken brown band on the shut lid | The skin in the fold is squeezed when open and spread out when shut; one map cannot suit both | A map for the shut lid, faded in by `c` |
| Painted lash line opens into a dark blot (2.2 and 1.6 mm) | Same cause | The shut map gets a thin lash line of its own |
| Black spot on the back of the head | The painter also reached other pieces of the map | It only touches the upper lids, and a check looks for it |
| After a tiny touch-up of the corner the closing line lies 1.13 mm off the lower lid (limit 1.0) | The direction was read from the last half millimetre of the border, and that had turned by 49° | Read it over about 4 mm. The limit stayed |
| Outer lashes point up again on a newer face | Fixed angles for the shut lashes | Every lash turns relative to how it stands open |
| Hours of odd lid shapes | An inherited eyeball was egg-shaped by up to 2.2 mm | Compare the ball with a sphere before anything else |
| Work lost, three times | The open face was still being changed | Finish the eye first. The first check compares the blink file with a fresh calculation |
| Small dark mark on the shut lid, only in the game | Unreal weights triangles differently when it shades a moved shape | Step 1 of [unreal.md](unreal.md) |
| Both shut lids looked like a grey patch, and every check passed | The narrow strip of an open lid was painted paler and greyer than the skin around it. On the shut lid it becomes a large area | The lid takes 80 % of its colour from the skin around it, and a check compares the two: distance 12 and 9 on the shut map made with these scripts until then, 9 and 6 on the one in the game, 3 and 1 now, limit 8 |
| The shading step for Unreal stopped on Iman | Blender's `normals_split_custom_set()` loses the direction of needle-thin hair tips: 56 corners in the brows | The directions are stored as plain vectors (`custom_normal`) |

Three checks were changed after they failed on the new face: the closing line may lie up to 1.5 mm off in the outer fifth, because the open lid climbs at 72° there; the rise of the lower lid is measured from 4 mm to 80 % of the width; and a measure for "fine waves" was dropped, because it could not tell the rejected blink from the good one. The checks for a second fold and for the roundness replaced it.

## 4. How the calculation works

`make_blink.py`, for each eye:

1. **A frame for the eye.** Origin at the inner corner, one axis along the line between the corners, one forward, one up. Sizes are scaled to an adult eye 29 mm wide, so the numbers at the top of the file hold for any scene unit.
2. **Lid borders as rows of mesh points.** Shortest ways along the mesh that stay close to the found lines. They split the skin into the outer side and the inside of the lids.
3. **Lower lid.** It slides toward the nose, 1.2 mm in the middle, and rises by .25 mm. The closing line lies on its slanted top as one clean curve, never steeper than 45° at the outer corner.
4. **Closed skin.** Between that line and the skin that stays still, the smoothest possible surface is solved, pushed out by eyeball plus lid thickness (1.45 mm). An open lid that stands farther from the ball keeps its own distance.
5. **Lid skin.** The upper border is put on the line, its edge is rounded, the skin behind it is spread evenly. Triangles that would fold by more than 90° are ironed out, together with their direct neighbours.
6. **Inside.** Inner side, wet strip and eyeball (.8 mm) step back so that nothing of them shows.
7. **Halfway.** Every point keeps its distance on the arc round the ball. The difference to the straight way is the `...Half` shape.
8. **Lashes.** Each keeps its form. The lower ones ride on their skin. The upper ones sit on the edge, turn down with it, fan out to the side, and are lifted by a few degrees until nothing touches.

`lid_paint.py` repaints the lid and the skin that was hidden in the fold. The lid keeps a fifth of its own colour and takes the rest from the clean skin around it. The fine grain is made again, with a soft fold and a thin line at the lash roots. The material fades between the maps in linear light.

## 5. Numbers

Iman, right and left eye:

| | Rejected | In the game copy (R14) | Made again with this skill | Limit |
|---|---|---|---|---|
| Eyeball in sight when shut, picture points in five views | up to 5370 / 2852 | 0 / 0 | 0 / 0 | 0 |
| Bends in the closing line | 4 / 5 | 1 / 1 | 1 / 1 | 1 |
| Rise of the lower lid, mm | 2.46 / 2.60 | .49 / .68 | .65 / .90 | 1 |
| Second fold, share of the lid | 95 / 95 % | 21 / 21 % | 16 / 16 % | 35 % |
| Roundness in front of a flat sheet, mm | 0 / 0 | .9 / 1.2 | .9 / 1.1 | .8 at least |
| Lashes change their form by, mm | 1.68 / 1.29 | .015 / .019 | .012 / .013 | .05 |
| Hardest colour step on the shut lid, of 255 | 25 / 46 | 6 / 7 | 9 / 9 | 16 |
| Colour of the shut lid, distance to the skin around it | not measured | 9 / 6 | 3 / 1 | 8 |
| Brow, nose, cheek move by, mm | 1.7 / 1.5 | 0 / 0 | 0 / 0 | 0 |

Height of the lid borders above the line between the corners, right eye, mm:

| | inner corner | inner third | middle | outer third | outer corner |
|---|---|---|---|---|---|
| Upper, open | +0.6 | +6.2 | +6.3 | +5.3 | +0.7 |
| Upper, half | +0.3 | +1.4 | +0.8 | +0.3 | -0.5 |
| Upper, shut | -0.1 | -3.4 | -4.4 | -4.8 | -1.3 |
| Lower, open | -0.4 | -2.9 | -4.1 | -4.6 | -0.5 |
| Lower, shut | -0.1 | -3.0 | -4.0 | -4.3 | -0.9 |
| Upper, shut, rejected | +0.8 | -0.4 | -1.5 | -2.8 | -0.5 |

The last row is the rejected blink on the face it was made for. Its lids met 1.3 to 3.4 mm above the border of the lower lid.

Timing. The game's old blink was a triangle, 91 ms down and 91 ms up, exactly every 3.47 s. In the worst case it reached 82 % at 30 pictures a second, so the eye never quite closed. The new one takes 80 ms, stays shut for 50 ms, is 97 % open again after 284 ms, and comes after 2 to 5 s.

## 6. From one face to any face

31 December 2026. The first scripts knew Iman's points. Making them general took an evening, and each new face found something:

- **Finding the lid lines alone** took about eleven versions. On the second character the inner half of one eye was lost, because his eyeball lies level with the lids (24.9 mm found, 28.9 mm real).
- **A fold line that ran down into the corners** crushed the real fold to 170°. All checks but one passed, the clay picture showed it. Now the real fold is followed, and there is a check for it.
- **Deep-set eyes** became flat with a fixed lid thickness. The lid now keeps its own distance.
- **Eyeballs that are not round.** His are 32 mm wide and 23 mm high. That was measured only at the very end. It may be why the lid over it stays flat, which was not tested. Step 2 now prints the size and warns.
- **Coarse mesh.** His lids had edges of 2.2 mm, against 1.0 on Iman: zigzag and folds of 122 to 179°. `finer_lids.py` splits them to 1.2 mm. Finer was worse at one corner: 136° at 1.0 mm and 178° at .8 mm.
- **Ironing only the crushed points** made the fold wander on: still 160° after 400 rounds. With their direct neighbours it settled (85 and 91°). With two rings of neighbours it got worse again (138°).
- **A skin map that cuts the lids into 61 and 54 scraps** gave black scraps after repainting. The painter now refuses such a map.
- **A shut map belongs to one blink.** With another blink's map the colour checks fail.
- **The eye made from formulas** needs nobody's data, so it can travel with the skill. It found two more things: a lid edge that goes straight back like a shelf leaves a slit at the corners through which the eyeball shows from the side (up to 146 picture points; 0 with a slanted edge), and the painter drew a short dark line down beside the outer corner.

1 January 2027: an agent that knew nothing of all this got only the skill and Iman without a blink. The blink stood at the first try. The agent also found what nobody here saw any more, the grey patch and the shading step that stopped, and said which steps were unclear. The guide was corrected after that.

Results: the first character passes everything with no hand work: every command of the guide in 106 s, pictures included. The second passes 18 of 20: the right lid bulges .5 mm (limit .8), the left closing line lies up to 1.05 mm below the border (limit 1.0). The limits were not widened. Four bad blinks are refused: the one that was rejected by eye, and three made bad on purpose (stops at 90 %, without the half-way shapes, with a crushed fold).

## 7. Sources, and what is our own

Read in full:

- [Kwon 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4043155): the timing. 76 ms closing, 58 ms shut, 97 % open again after 299 ms.
- [Frontiers review 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10466800): the lower lid slides toward the nose, closing takes 50 to 130 ms, about 15 blinks a minute.
- [Kim, PNAS 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12358864/): blinks without intention often stop before 100 %.
- [Kirchner 2022, MRI](https://www.biorxiv.org/content/10.1101/2022.05.11.491482.full.pdf): the eyeball steps back .79 mm.

Only the summary read: [DeAngelis 2019](https://pubmed.ncbi.nlm.nih.gov/30844914/); [Bentivoglio 1997](https://pubmed.ncbi.nlm.nih.gov/9399231/), 17 blinks a minute at rest; [PMC3045069](https://pmc.ncbi.nlm.nih.gov/articles/PMC3045069/), the lower lid can even drop by 1 to 2 mm.

Weak: a [study guide for morticians](https://open-exam-prep.com/study-guides/funeral-service/restorative-art/major-feature-reconstruction), the closing line sits low; a [Polycount thread](https://polycount.com/discussion/comment/2559194), a correcting shape for halfway.

The sources disagree on how far the eyeball steps back (.79 mm against 1 to 2 mm in older work) and on the closing time.

**Our own choice, no source:** all heights, the lash angles, 1.45 mm of lid thickness, the soft fold on the shut lid, the spread of the pauses between blinks. The sources give 3 to 5 mm of slide for the lower lid. Here it is about 1 mm, because more smears the corner. Nothing was found on what the fold does while closing.

## 8. Still not perfect

- On Iman, only in close-ups: a flat facet of up to .15 mm in the upper edge, a small knot at the inner corner, a short dark spot at the outer corner.
- The version of Iman in the game copy (R14) still has the greyer shut lids. The painter here corrects them, but her map in the game has not been made again.
- Upper and lower lashes cross when shut. Halfway, when the upper ones point at the camera, their row looks ragged.
- Not measured: views from above and below, lids that follow the gaze.
- Seen on 1 January 2027 when the shut eye was turned to the side: the blink above fills the hollow under the brow by up to half a millimetre, its closing line bends more than in photos, and its upper lashes do not hang enough. The realistic version has all three corrected. `make_blink.py` got `HOLLOW` for the first one, the other two are still open there.
