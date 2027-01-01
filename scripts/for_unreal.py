"""for_unreal.py (runs inside Blender): prepares the shading of the lids for Unreal, in a copy of the scene. Nothing moves. Do it last, right before the export.

    blender -b <head_blink.blend> --factory-startup --python-exit-code 1 -P for_unreal.py -- <head.npz> <head_unreal.blend>

Unreal works out the shading of a moved shape by itself: shut direction = your open one + (its own shut one - its own open one), and in its own ones every triangle counts the same.
In the squeezed fold of an open lid Blender's directions differ from those by many degrees, and the difference stays on the shut lid as a small dark mark.
So the open lids get directions that are built Unreal's way. Export settings: references/unreal.md
"""
import sys
from pathlib import Path
import bpy, numpy as np

src, new = (Path(p).resolve() for p in sys.argv[sys.argv.index('--')+1:][:2]); H = np.load(src); done = 0
if new == Path(bpy.data.filepath): sys.exit('give the result a new name')
unit = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)


def read(data, name, n, width=3, kind='f4'): a = np.empty(n*width, kind); data.foreach_get(name, a); return a.reshape(-1, width).astype('f8' if kind == 'f4' else 'i8')


skin = np.zeros(len(H['co']), bool); skin[H['f'][H['m'] == 0]] = True
for i, name in enumerate(H['objects']):
    o = bpy.data.objects[str(name)]; me = o.data; keys = [k for k in (me.shape_keys.key_blocks if me.shape_keys else ()) if k.name.startswith('eyeBlink')]
    if not keys: continue
    n = len(me.vertices); M = np.array(o.matrix_world)[:3, :3]; P = read(me.shape_keys.key_blocks[0].data, 'co', n); lid = np.zeros(n, bool); face = np.zeros(n, bool); face[H['vi'][(H['ob'] == i) & skin]] = True
    for k in keys: lid |= np.linalg.norm((read(k.data, 'co', n)-P)@M.T, axis=1) > .01*float(H['unit'])      # every point that moves more than a hundredth of a millimetre
    me.calc_loop_triangles(); t = read(me.loop_triangles, 'vertices', len(me.loop_triangles), kind='i4'); t = t[face[t].all(1)]; g = np.unique(np.round(P@M.T/(.001*float(H['unit']))).astype('i8'), axis=0, return_inverse=True)[1].ravel()
    total = np.zeros((g.max()+1, 3)); c = unit(np.cross(P[t[:, 1]]-P[t[:, 0]], P[t[:, 2]]-P[t[:, 0]]))
    for j in range(3): np.add.at(total, g[t[:, j]], c)
    corner = read(me.corner_normals, 'vector', len(me.loops)); at = read(me.loops, 'vertex_index', len(me.loops), 1, 'i4')[:, 0]; k = (lid & face)[at] & (np.linalg.norm(total[g[at]], axis=1) > 1e-6); want = corner.copy(); want[k] = unit(total[g[at[k]]])
    if not k.any(): continue
    angle = lambda a, b: np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(1), -1, 1))); turned = angle(want[k], corner[k])
    if 'custom_normal' in me.attributes: me.attributes.remove(me.attributes['custom_normal'])
    me.attributes.new('custom_normal', 'FLOAT_VECTOR', 'CORNER').data.foreach_set('vector', want.astype('f4').ravel()); me.update()      # plain directions; normals_split_custom_set() loses those of needle-thin hair tips
    off = angle(read(me.corner_normals, 'vector', len(me.loops)), want)
    print(f'"{o.name}": shading of {int((lid & face).sum())} lid points set, turned by {np.median(turned):.1f} degrees in the middle, {turned.max():.0f} at most; read back {off.max():.2f} degrees off'); done += 1
    if off.max() > 1: sys.exit(f'Blender did not keep {int((off > 1).sum())} of {len(off)} directions, the worst at point {at[off.argmax()]}: nothing was saved')
if not done: sys.exit('no eyeBlink shapes in this scene: run apply_blink.py first')
bpy.ops.wm.save_as_mainfile(filepath=str(new), copy=True); print('saved', new)
