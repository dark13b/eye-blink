"""dump_head.py (runs inside Blender): writes the open face of a scene as head.npz. The scene is only read, never saved.

    blender -b <head.blend> --factory-startup -P dump_head.py                          lists all meshes with their materials
    blender -b <head.blend> --factory-startup -P dump_head.py -- <head.npz> --skin NAME.. --eye NAME.. [--wet NAME..] [--lash NAME..] [--brow NAME..] [--image NAME skin.png] [--front=+X]

NAME   an object, a material, or object/material; * stands for any letters ("*Eye_L"). Every object with a named part goes into the file, its other materials as "rest".
--skin face skin with both lids      --eye  eyeballs (also iris, cornea)      --wet  tear line, corner piece (also found by itself when it is part of --eye)
--lash lashes (hairs or strips)      --brow brow hairs, they stay still       --front  where the face looks, -Y if not given
--image  also writes an image of the scene to a file: the colour map of the skin, for lid_paint.py
Read are the points of the basis shape, in the rest pose of the rig, with the transform of the object.
"""
import argparse
import sys
from fnmatch import fnmatchcase
from pathlib import Path
import bpy, numpy as np

PARTS = 'skin', 'eye', 'wet', 'lash', 'brow'; REST = len(PARTS)
meshes = [o for o in bpy.data.objects if o.type == 'MESH' and len(o.data.polygons)]
slots = lambda o: [s.material.name if s.material else '' for s in o.material_slots] or ['']


def show():
    print('\nMESHES: points, object; below each its materials with their faces and where they lie in the scene (x, y, z from .. to)')
    for o in sorted(meshes, key=lambda o: -len(o.data.vertices)):
        print(f'{len(o.data.vertices):8d}  "{o.name}"', '| shape keys: '+', '.join(k.name for k in o.data.shape_keys.key_blocks[1:]) if o.data.shape_keys else '')
        n = len(o.data.polygons); mid, k = np.empty(3*n, 'f4'), np.empty(n, 'i4'); o.data.polygons.foreach_get('center', mid); o.data.polygons.foreach_get('material_index', k); M = np.array(o.matrix_world); mid = mid.reshape(-1, 3)@M[:3, :3].T+M[:3, 3]
        for i, m in enumerate(slots(o)):
            if not (k == i).any(): continue
            where = [f'{c} {lo:.3g} .. {hi:.3g}' for c, lo, hi in zip('xyz', mid[k == i].min(0), mid[k == i].max(0))]
            tree = o.material_slots[i].material.node_tree if m else None
            images = [f'image "{t.image.name}"' for t in (tree.nodes if tree else ()) if t.type == 'TEX_IMAGE' and t.image]
            print(f'{(k == i).sum():16d}  "{m}"', *where, *images, sep='  ')


argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if not argv: show(); print(__doc__); sys.exit(0)
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('out')
for p in PARTS: a.add_argument('--'+p, nargs='+', default=[], required=p in PARTS[:2])
a.add_argument('--front', default='-Y', choices=['+X', '-X', '+Y', '-Y']); a.add_argument('--image', nargs=2, metavar=('NAME', 'FILE'))
a = a.parse_args(argv)


def part_of(o, m):
    """Object/material beats material beats object."""
    for name in (f'{o.name}/{m}', m, o.name):
        for i, p in enumerate(PARTS):
            if name and any(fnmatchcase(name, x) for x in getattr(a, p)): return i
    return REST


known = {n for o in meshes for m in slots(o) for n in (o.name, m, f'{o.name}/{m}')}; wrong = [n for p in PARTS for n in getattr(a, p) if not any(fnmatchcase(k, n) for k in known)]
if a.image and a.image[0] not in bpy.data.images: wrong.append(a.image[0])
if wrong: show(); sys.exit(f'\nnot in this scene: {wrong}')
for r in bpy.data.objects:
    if r.type == 'ARMATURE': r.data.pose_position = 'REST'
bpy.context.view_layer.update()

front = {'-Y': 0., '+X': -np.pi/2, '+Y': np.pi, '-X': np.pi/2}[a.front]; turn = np.array([[np.cos(front), -np.sin(front), 0], [np.sin(front), np.cos(front), 0], [0, 0, 1]])
co, f, m, uv, ob, vi, names, mats = [], [], [], [], [], [], [], []; n = 0
for o in meshes:
    kinds = [part_of(o, x) for x in slots(o)]
    if min(kinds) == REST: continue
    d = o.data; num = len(d.vertices); bad = [x.name for x in o.modifiers if x.type in ('MIRROR', 'ARRAY', 'REMESH', 'NODES')]
    if bad: print(f'WARNING "{o.name}": the modifiers {bad} build points that are not in the mesh. Apply them first, the blink moves only real points.')
    p = np.empty(3*num); (d.shape_keys.reference_key.data if d.shape_keys else d.vertices).foreach_get('co', p); M = np.array(o.matrix_world); d.calc_loop_triangles(); t = len(d.loop_triangles)
    v, l, k = np.empty(3*t, 'i4'), np.empty(3*t, 'i4'), np.empty(t, 'i4'); d.loop_triangles.foreach_get('vertices', v); d.loop_triangles.foreach_get('loops', l); d.loop_triangles.foreach_get('material_index', k)
    w = np.zeros(2*len(d.loops), 'f4')
    if d.uv_layers.active: d.uv_layers.active.uv.foreach_get('vector', w)
    v = v.reshape(-1, 3); l = l.reshape(-1, 3)
    if np.linalg.det(M[:3, :3]) < 0: v, l = v[:, ::-1], l[:, ::-1]                      # a mirrored object: keep the outside outside
    co.append((p.reshape(-1, 3)@M[:3, :3].T+M[:3, 3])@turn.T); f.append(v+n); m.append(np.array(kinds)[np.minimum(k, len(kinds)-1)]); uv.append(w.reshape(-1, 2)[l]); ob.append(np.full(num, len(names))); vi.append(np.arange(num)); names.append(o.name); mats.append(M); n += num
co, f, m, uv = map(np.concatenate, (co, f, m, uv)); eye = co[np.unique(f[m == 1])]; skin = co[np.unique(f[m == 0])]
if not len(eye) or not len(skin): sys.exit('no triangles with the skin or with the eyes')
size = np.ptp(eye[:, 2]); head = skin[np.abs(skin[:, 2]-eye[:, 2].mean()) < 1.5*size]; look = (eye.min(0)+eye.max(0))/2-(head.min(0)+head.max(0))/2; look = turn.T@look; ax = int(np.abs(look[:2]).argmax()); is_front = ('+' if look[ax] > 0 else '-')+'XY'[ax]
if is_front != a.front: sys.exit(f'the eyes sit on the {is_front} side of the head, so the face seems to look there: run it again with --front={is_front}')
np.savez(a.out, co=co, f=f.astype('i4'), m=m.astype('u1'), uv=uv, objects=np.array(names), ob=np.concatenate(ob).astype('i4'), vi=np.concatenate(vi).astype('i4'), mat=np.array(mats), turn=turn, blend=bpy.data.filepath)
print(f'\n{a.out}: {len(co)} points, {len(f)} triangles;', ', '.join(f'{p} {int((m == i).sum())}' for i, p in enumerate((*PARTS, 'rest'))), '; objects:', ', '.join(names))
if a.image: bpy.data.images[a.image[0]].save(filepath=str(Path(a.image[1]).resolve())); print(a.image[1]+f': the image "{a.image[0]}"')
