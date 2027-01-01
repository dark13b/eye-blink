# Method B: the realistic close-up

A new eyeball with a clear cornea and an iris behind it, a pupil that answers to light, and a film in which the eyes open from the dark. Blender only, rendered with Cycles. Set the four names and run the self-test as in [SKILL.md](../SKILL.md), and do the research and the guide lines there first.

## The steps

**1. Read the face and find its lines.** Steps 1 and 2 of SKILL.md, but call the file `head0.npz`. The lid lines belong to the lids, so they are kept when the eyeball is replaced.

**2. Meet the reference.** Run `guide_lines.py` with `head0.npz` until it says `ALL LINES MEET`. It also prints where the eyes of the reference look, as `--look OUT DOWN`.

**3. Paint the eye.** Iris fibres, bumps and the wet white are made from formulas, nothing is downloaded. `--iris` is the average colour of the iris in your reference, red green blue from 0 to 255. Open `maps/look.jpg`.

```bash
"$PY" "$S/eye_maps.py" maps --iris 92 58 30
```

**4. Put the new eyes into a copy of the scene, and read it again.** Every eye becomes `RealEye_<side>` and `RealIris_<side>`. The blink has to be made for this eye, not for the old one.

```bash
"$BL" -b head.blend $F -P "$S/real_eye.py" -- head0.npz maps head_real.blend --look 2 4
"$BL" -b head_real.blend $F -P "$S/dump_head.py" -- head.npz --skin Face --lash Lash --brow Brow --eye "RealEye_*"
"$PY" "$S/head.py" head.npz lines.png head0.npz
```

If the script says the old eyeball lies far beside the new one, the old one was not round. Look at the corners in the first render.

**5. Make the blink.** Steps 3 to 6 of SKILL.md with `head.npz` and `head_real.blend`. The iris follows its eyeball by itself.

**6. Look at stills before any film.** Each one is `view,shut,pupil`: the view is `front` or `side`, shut goes from 0 to 1, the pupil is in mm.

```bash
"$BL" -b head_blink.blend $F -P "$S/real_film.py" -- head.npz stills --skin Face front,0,5.2 front,0,2.9 front,1,5 side,.5,5 side,1,5
```

Put them beside your photos and the concept and go through this list. Correct and render again until nothing is left:

- Open: the window shows in both corneas at the same place, the white is not pure white, the iris is darker at its edge and under the upper lid.
- Shut, front: closing line nearly level, lashes hang, no blotches on the lid.
- Shut, side: a hollow under the brow, then the round of the ball. If it looks swollen, raise `HOLLOW` in `make_blink.py`.
- Half shut, side: no eyeball through the lid, no gap between lid and ball.

**7. Render the film**, from the front and from the side.

```bash
"$BL" -b head_blink.blend $F -P "$S/real_film.py" -- head.npz film_front --skin Face --film front
"$BL" -b head_blink.blend $F -P "$S/real_film.py" -- head.npz film_side --skin Face --film side
ffmpeg -framerate 30 -i film_front/f%04d.png -crf 12 -pix_fmt yuv420p film_front.mp4
```

198 pictures, 6.6 seconds, and it loops. Our own face took about 4 seconds a picture at 1152 pixels wide on an RTX 4070 laptop card. Pictures that exist are skipped, so a stopped film goes on where it was. After any change to the scene take a new folder.

`--save lit.blend` writes the lit scene, for going on by hand.

## The pupil

`pupil.py` works out how wide the pupil is from the light that reaches the eye. `python pupil.py` checks it against the published numbers.

- Size, delay and speed follow Pamplona, Oliveira and Baranoski 2009. The pupil waits about .2 s, shrinks fast and widens three times slower.
- A shut lid lets through about .3 % of the green light, so the eye opens with a wide pupil and it shrinks afterwards.
- An ordinary blink narrows the pupil by about .2 mm, most after .9 s (Yoo 2021).
- The pupil lives in real time. Where the film runs ten times slower, so does the pupil.

Two values are ours: the muscle is slowed down (900 instead of 600) and starts softly within .1 s. With the published values it looked like a jump.

## What we learned on our character

- **Khronos PBR Neutral**, no look, exposure 0. AgX turned bright skin pale and pink.
- **Paint matched on the open eye goes blotchy on the shut lid.** Render the shut eye with flat light, level the spots of 1 to 5 mm against their surroundings, and give that correction only to the shut map. Do it again after every change of the shape: an old correction left a bright upright streak beside the nose.
- **A correction has to run out softly past the corners.** Otherwise a line shows at the nose and the temple.
- **The front view hides the worst fault.** The area under the brow was swollen on the shut lid, and nobody saw it until the eye was turned to the side.
- **The blink can leave an upright edge where the lid meets the side of the nose.** It shows only from the side. Smoothing that area took it away, but the smoothing has to stop below the brow: one try that reached it left a small bump there.
- **Check against photos and the concept, not against your last version.** That is how the bent closing line, the lashes that did not hang and a sharp edge beside the nose were found, after every number had passed.

## Done by hand, not in the scripts

The film of our character has more than these scripts make: a tear line, a painted map of pores and fine folds, tiny skin hairs, strand brows and lashes, and a shut lid whose closing line and lashes were set by hand. The scripts give a good start, not that finished face.

## Limits

- Run on the eye from formulas (self-test) and, as the earlier hand-made version, on one character.
- The eyes look straight ahead or slightly out and down. Strong glances need lids that follow.
- The brightness of the window stays the same during the film. Only the lids change the light.
- No sound. Not for real time: for a game take method A.

## Sources

- [Pamplona, Oliveira, Baranoski 2009](https://www.npsg.uwaterloo.ca/resources/docs/a106-pamplona.pdf): the pupil model
- [Yoo et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8683032): the pupil after a blink
- [Bierman, Figueiro, Rea 2011](https://spiedigitallibrary.org/journals/journal-of-biomedical-optics/volume-16/issue-06/067011/Measuring-and-predicting-eyelid-spectral-transmittance/10.1117/1.3593151.full): light through a shut lid
- [Ando, Kripke 1996](https://search.isc.ac/Inventory/10/499638.htm): the same, lower values
- [Superior sulcus measured from the side](https://link.springer.com/article/10.1007/s40123-022-00615-7): the hollow under the brow
