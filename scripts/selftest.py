"""selftest.py : builds two eyes from formulas and runs every tool of this skill on them. Needs Blender and two to five minutes.

    python selftest.py <blender program> <new folder>

First the guide lines, then method A (game blink), then method B (realistic eye with a pupil).
It also shows all commands in their right order. The checker has to pass the finished blink and has to refuse the same blink without its half-way shapes and with grey lids.
"""
import json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np

if len(sys.argv) < 3: sys.exit(__doc__)
tools, out, start = Path(__file__).resolve().parent, Path(sys.argv[2]).resolve(), time.time(); out.mkdir(parents=True, exist_ok=True)


def run(cmd, want=0, show=4):
    print('\n>', *cmd, flush=True); r = subprocess.run(cmd, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf8', errors='replace')
    lines = [x for x in r.stdout.splitlines() if x.strip() and not x.startswith(('Info', 'Blender ', 'Read ', 'Saved')) and 'WARNING Path' not in x]; print('\n'.join(lines[-show:] if r.returncode == want else lines))
    if r.returncode != want: sys.exit(f'\nSELF-TEST FAILED: ended with {r.returncode}, expected {want}')
    return lines


blender = lambda script, *args, scene=(): run([sys.argv[1], '-b', *scene, '--factory-startup', '--python-exit-code', '1', '-P', str(tools/script), '--', *args]); python = lambda script, *args, **k: run([sys.executable, str(tools/script), *args], **k)
parts = '--skin', 'Demo_Skin', '--eye', 'Demo_Eye', 'Demo_Iris', '--lash', 'Demo_Lash', '--image', 'Demo_Skin', 'skin.png'
python('timing.py', '60', show=1)
blender('demo_face.py', 'demo.blend', 'demo_skin.png')
blender('dump_head.py', 'head.npz', *parts, scene=['demo.blend'])
python('head.py', 'head.npz', 'lines.png')

# ---- guide lines: the model's own lines have to pass, a moved line and a missing one have to be refused
import head as hd
H = hd.Head(str(out/'head.npz')); cv2.imwrite(str(out/'ref.png'), hd.clay(H, H.V, 0, (-70, 70, -30, 30), .1)[0]); lines = {}
for s in hd.SIDES:
    for l in hd.LINES: p = H.on(H.V, s, l)[:, [0, 2]]; lines[f'{s} {l}'] = [[(x+70)/.1, (30-z)/.1] for x, z in p[np.linspace(0, len(p)-1, 13).astype(int)]]
    c = np.mean(H.corners(s), 0); lines[f'{s} iris'] = [[(c[0]+70+5.9*np.cos(t))/.1, (30-c[2]-5.9*np.sin(t))/.1] for t in np.arange(0, 6, .7)]
(out/'ref.json').write_text(json.dumps(lines)); lines['Right up'][6][1] -= 25; del lines['Left iris']; (out/'ref_bad.json').write_text(json.dumps(lines))
python('guide_lines.py', 'head.npz', 'ref.png', 'ref.json', 'guide.png', show=1)
said = python('guide_lines.py', 'head.npz', 'ref.png', 'ref_bad.json', 'guide_bad.png', want=1, show=1)[-1]
if 'Right up is off' not in said or 'Left iris' not in said: sys.exit('\nSELF-TEST FAILED: guide_lines.py let a wrong line pass')

# ---- method A
python('make_blink.py', 'head.npz', 'blink.npz')
python('lid_paint.py', 'head.npz', 'blink.npz', 'skin.png', 'skin_shut.png')
python('check.py', 'head.npz', 'blink.npz', 'sheet.png', '--skin', 'skin.png', '--shut', 'skin_shut.png', show=13)
blender('apply_blink.py', 'head.npz', 'blink.npz', 'demo_blink.blend', '--shut', 'Demo_Skin', 'skin_shut.png', '--play', '10', scene=['demo.blend'])
blender('shoot.py', 'head.npz', 'real.png', scene=['demo_blink.blend'])
blender('shoot.py', 'head.npz', 'film.png', '--film', '17', '19', scene=['demo_blink.blend'])
blender('for_unreal.py', 'head.npz', 'demo_unreal.blend', scene=['demo_blink.blend'])
blender('finer_lids.py', 'head.npz', 'demo_finer.blend', '0.8', scene=['demo.blend'])
bad = dict(np.load(out/'blink.npz')); bad.update({k: 0*bad[k] for k in bad if k.endswith('Half')}); np.savez(out/'bad.npz', **bad)
skin, shut = (cv2.imread(str(out/x)).astype(int) for x in ('skin.png', 'skin_shut.png')); lids = cv2.dilate((np.abs(skin-shut).max(-1) > 2).astype('u1'), np.ones((5, 5), 'u1')) > 0; shut[lids] = shut[lids].mean(-1, keepdims=True); cv2.imwrite(str(out/'grey.png'), shut)
said = python('check.py', 'head.npz', 'bad.npz', '--skin', 'skin.png', '--shut', 'grey.png', want=1, show=13)
for fault in ('file was made for this face', 'shut lid has the colour of the skin around it'):
    if not any(x.startswith('FAIL') and fault in x for x in said): sys.exit(f'\nSELF-TEST FAILED: the checker let a bad blink pass at "{fault}"')

# ---- method B: the same face gets a realistic eye, and its blink is made again round that
real = '--skin', 'Demo_Skin', '--lash', 'Demo_Lash', '--eye', 'RealEye_*'
python('pupil.py', show=1)
python('eye_maps.py', 'maps', show=1)
blender('real_eye.py', 'head.npz', 'maps', 'real.blend', scene=['demo.blend'])
blender('dump_head.py', 'real.npz', *real, scene=['real.blend'])
python('head.py', 'real.npz', 'real_lines.png', 'head.npz')
python('make_blink.py', 'real.npz', 'real_blink.npz')
python('lid_paint.py', 'real.npz', 'real_blink.npz', 'skin.png', 'real_shut.png')
python('check.py', 'real.npz', 'real_blink.npz', 'real_sheet.png', '--skin', 'skin.png', '--shut', 'real_shut.png', show=2)
blender('apply_blink.py', 'real.npz', 'real_blink.npz', 'real_blink.blend', '--shut', 'Demo_Skin', 'real_shut.png', scene=['real.blend'])
blender('real_film.py', 'real.npz', 'real_film', '--skin', 'Demo_Skin', '--percent', '25', '--samples', '32', 'front,0,5.2', 'front,0,2.9', 'side,1,5', scene=['real_blink.blend'])
wide, narrow = (cv2.imread(str(out/'real_film'/f'front_0_{d}.png')).max(-1) < 25 for d in ('5.2', '2.9')); wide, narrow = (x[:, :x.shape[1]//2] for x in (wide, narrow))      # dark points of one eye: pupil, lashes, corner
print('dark points with a wide and a narrow pupil:', wide.sum(), narrow.sum())
if (wide & ~narrow).sum() < 30: sys.exit('\nSELF-TEST FAILED: the pupil does not change its size')
print(f'\nSELF-TEST PASSED in {time.time()-start:.0f} s. Look at guide.png, sheet.png, real.png, film.png and the folder real_film in {out}')
