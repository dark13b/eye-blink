"""apply_blink.py (runs inside Blender): puts a finished blink into a copy of the scene it was made for.

    blender -b <head.blend> --factory-startup --python-exit-code 1 -P apply_blink.py -- <head.npz> <blink.npz> <new.blend> [--shut MATERIAL skin_shut.png] [--play 10]

Every mesh that moves gets the shapes eyeBlinkRight, eyeBlinkLeft and their two ...Half. Only two sliders are to be used, eyeBlinkRight and eyeBlinkLeft on the face skin, 0 = open, 1 = shut; all others follow them.
--shut   fades the skin colour of that material to the map of the shut lids (from lid_paint.py) while each eye closes
--play   writes that many seconds of natural blinks into the timeline (timing.py)
The result is saved under the new name. The old scene stays as it is.
"""
import argparse
import sys
from pathlib import Path
import bpy, mathutils, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from timing import half, lids

FULL = 'eyeBlinkRight', 'eyeBlinkLeft'; ALL = tuple(k+end for k in FULL for end in ('', 'Half'))
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for name in ('head', 'blink', 'new'): a.add_argument(name)
a.add_argument('--shut', nargs=2, metavar=('MATERIAL', 'PNG')); a.add_argument('--play', type=float, default=0.)
a = a.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['-h'])
if Path(a.new).resolve() == Path(bpy.data.filepath).resolve(): sys.exit('give the new scene another name, the old one is not to be overwritten')
H, B = np.load(a.head), np.load(a.blink); co, ob, turn = H['co'], H['ob'], H['turn']; size = np.ptp(co, axis=0).max()
if len(B[ALL[0]]) != len(co): sys.exit(f'{a.blink} was made for another face: it has {len(B[ALL[0]])} points, {a.head} has {len(co)}. Run make_blink.py again.')


def read(points):
    p = np.empty(3*len(points)); points.foreach_get('co', p); return p.reshape(-1, 3)


def follow(target, prop, slider, rule):
    """A value that is worked out from one of the two sliders."""
    target.driver_remove(prop); d = target.driver_add(prop).driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 'c'; t = v.targets[0]; t.id_type = 'KEY'; t.id = face.data.shape_keys; t.data_path = f'key_blocks["{slider}"].value'; d.expression = rule


def follow_at(o, i, slider, rule):
    """The same for one direction of an object's place."""
    o.driver_remove('delta_location', i); d = o.driver_add('delta_location', i).driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 'c'; t = v.targets[0]; t.id_type = 'KEY'; t.id = face.data.shape_keys; t.data_path = f'key_blocks["{slider}"].value'; d.expression = rule


# ---- the four shapes on every mesh that moves
skin = np.bincount(ob[np.unique(H['f'][H['m'] == 0])], minlength=len(H['objects'])); done = {}
for i in np.argsort(-skin, kind='stable'):                                              # the mesh with the face skin comes first, the sliders live on it
    o = bpy.data.objects.get(str(H['objects'][i])); mine = ob == i; M = H['mat'][i]
    if o is None: sys.exit(f'there is no object "{H["objects"][i]}" in this scene')
    d = o.data; base = read(d.shape_keys.reference_key.data if d.shape_keys else d.vertices); there = (base@M[:3, :3].T+M[:3, 3])@turn.T
    if len(there) != mine.sum() or np.abs(there-co[mine]).max() > 1e-4*size: sys.exit(f'"{o.name}" is not the mesh this blink was made for. Run dump_head.py and make_blink.py again.')
    move = {k: B[k][mine]@turn@np.linalg.inv(M[:3, :3]).T for k in ALL}
    if max(np.abs(B[k][mine]).max() for k in ALL) < 1e-6*size: continue
    if not d.shape_keys: o.shape_key_add(name='Basis', from_mix=False)
    if not done: face = o
    for k in ALL:
        key = d.shape_keys.key_blocks.get(k) or o.shape_key_add(name=k, from_mix=False); key.relative_key = d.shape_keys.reference_key; key.slider_min, key.slider_max, key.mute = 0, 1, False
        key.data.foreach_set('co', (base+move[k]).astype('f4').ravel())
        if k.endswith('Half'): follow(key, 'value', k[:-4], '4*c*(1-c)')
        elif o is not face: follow(key, 'value', k, 'c')
    d.update_tag(); done[o] = base, move; print(f'"{o.name}": {int((np.abs(move[FULL[0]]).max(1) > 0).sum())} points move with the right eye, {int((np.abs(move[FULL[1]]).max(1) > 0).sum())} with the left')
for s in ('Right', 'Left'):                                                              # the iris of real_eye.py is no part of the calculation: it steps back with its eyeball
    eye, iris = (bpy.data.objects.get(f'Real{x}_{s}') for x in ('Eye', 'Iris'))
    if eye in done and iris:
        way = eye.matrix_world.to_3x3()@mathutils.Vector(done[eye][1]['eyeBlink'+s].mean(0))
        for i in range(3): follow_at(iris, i, 'eyeBlink'+s, f'{way[i]:.9g}*c')
        print(f'"{iris.name}" follows "{eye.name}"')
old = [k.name for k in face.data.shape_keys.key_blocks if 'blink' in k.name.lower() and k.name not in ALL]
if old: print('older blink shapes are still there, do not use them together with the new ones:', *old)

# ---- skin colour: the open map fades to the shut one, each eye for itself
keys = face.data.shape_keys
if a.shut:
    mat = bpy.data.materials.get(a.shut[0])
    if mat is None or not mat.node_tree: sys.exit(f'there is no material "{a.shut[0]}" with nodes')
    nt = mat.node_tree; todo = [nt.get_output_node('ALL').inputs['Surface']]; tex = None
    while todo and tex is None:                                                         # walk back from the output to the first image that gives a colour
        s = todo.pop(0); up = [l.from_node for l in s.links]; tex = next((n for n in up if n.type == 'TEX_IMAGE'), None); todo += [x for n in up for x in n.inputs if (x.name == 'Base Color' if n.type == 'BSDF_PRINCIPLED' else x.type in ('SHADER', 'RGBA'))]
    if tex is None: sys.exit(f'no image gives "{mat.name}" its colour')
    uv = [H['uv'][(H['m'] == 0)[:, None] & (np.abs(B[k]).max(1) > .05*np.abs(B[k]).max())[H['f']]] for k in FULL]; mid = [np.median(u, 0) for u in uv]; ax = int(np.abs(mid[0]-mid[1]).argmax()); cut = (mid[0][ax]+mid[1][ax])/2; low = int(mid[1][ax] < mid[0][ax])
    apart = all(np.mean((u[:, ax] < cut) == (j == low)) > .99 for j, u in enumerate(uv))      # otherwise the lids lie mixed on the map and both have to fade together
    image = bpy.data.images.load(str(Path(a.shut[1]).resolve())); image.name = tex.image.name+' shut'; image.colorspace_settings.name = tex.image.colorspace_settings.name; image.pack()

    def node(kind, label, x, y, **more):
        n = nt.nodes.new(kind); n.label = label; n.location = tex.location.x+x, tex.location.y+y
        for k, v in more.items(): setattr(n, k, v)
        return n
    link = nt.links.new; put = lambda n, kind, j: [s for s in n.inputs if s.type == kind and s.enabled][j]; out = lambda n: next(s for s in n.outputs if s.enabled)
    shut = node('ShaderNodeTexImage', 'Skin with shut lids', 0, 320, image=image, interpolation=tex.interpolation, extension=tex.extension)
    for l in tex.inputs['Vector'].links: link(l.from_socket, shut.inputs['Vector'])
    eyes = [node('ShaderNodeValue', k, -420, 440-100*j) for j, k in enumerate(FULL)]; mix = node('ShaderNodeMix', 'Open to shut', 320, 160, data_type='RGBA'); goes = [l.to_socket for l in tex.outputs['Color'].links]
    for n, k in zip(eyes, FULL): follow(n.outputs[0], 'default_value', k, 'c')
    if apart:
        where = node('ShaderNodeUVMap', 'Where on the map', -600, 620, uv_map=face.data.uv_layers.active.name); part = node('ShaderNodeSeparateXYZ', 'Across or up', -420, 620); side = node('ShaderNodeMath', 'Which eye', -240, 620, operation='GREATER_THAN'); side.inputs[1].default_value = cut
        pick = node('ShaderNodeMix', 'Closing of this eye', 0, 620, data_type='FLOAT'); link(where.outputs[0], part.inputs[0]); link(part.outputs[ax], side.inputs[0]); link(side.outputs[0], pick.inputs[0]); link(eyes[low].outputs[0], put(pick, 'VALUE', 1)); link(eyes[1-low].outputs[0], put(pick, 'VALUE', 2))
        print(f'the {("right", "left")[low]} eye lies on the {("left", "lower")[ax]} part of the map, each eye fades for itself')
    else:
        pick = node('ShaderNodeMath', 'The eye that is more shut', 0, 620, operation='MAXIMUM'); link(eyes[0].outputs[0], pick.inputs[0]); link(eyes[1].outputs[0], pick.inputs[1]); print('both lids lie mixed on the map, so they fade together: fine for a blink, not for a wink')
    link(out(pick), put(mix, 'VALUE', 0)); link(tex.outputs['Color'], put(mix, 'RGBA', 0)); link(shut.outputs['Color'], put(mix, 'RGBA', 1))
    for s in goes: link(out(mix), s)
    print(f'"{mat.name}": "{tex.image.name}" fades to "{image.name}"')

# ---- proof: what Blender shows is the open face + c * shape + 4c(1-c) * half-way shape
quiet = [(d, 'mute', True) for o in done if o.animation_data for d in o.animation_data.drivers if d.data_path.startswith('modifiers')]      # bones, masks and other shapes keep still meanwhile
quiet += [(m, 'show_viewport', False) for o in done for m in o.modifiers]+[(k, 'mute', True) for o in done for k in o.data.shape_keys.key_blocks[1:] if k.name not in ALL]
before = [getattr(x, name) for x, name, _ in quiet]
for x, name, value in quiet: setattr(x, name, value)
moving = keys.animation_data; kept = moving and (moving.action, moving.action_slot)
if kept and kept[0]: moving.action = None
worst = 0.
for c in (0., .25, .5, .75, 1.):
    for k in FULL: keys.key_blocks[k].value = c
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    for o, (base, move) in done.items(): worst = max(worst, np.abs(read(o.evaluated_get(dg).data.vertices)-base-sum(c*move[k]+half(c)*move[k+'Half'] for k in FULL)).max()/np.ptp(base))
for k in FULL: keys.key_blocks[k].value = 0
if kept and kept[0]: moving.action, moving.action_slot = kept
for (x, name, _), value in zip(quiet, before): setattr(x, name, value)
print(f'shapes and sliders checked at 0, 25, 50, 75, 100 %: largest error {worst*100:.5f} % of the size of the mesh'); assert worst < 1e-4, 'Blender does not show the blink that was made'

# ---- blinks in the timeline
if a.play:
    scene = bpy.context.scene; fps = scene.render.fps/scene.render.fps_base; first = scene.frame_start; number = int(a.play*fps)+1; c = np.array([lids(i/fps-.5) for i in range(number)]); c[c < .002] = 0; need = np.convolve(c > 0, [1, 1, 1], 'same') > 0; need[[0, -1]] = True
    for k in FULL:
        path = f'key_blocks["{k}"].value'
        bags = [b for l in keys.animation_data.action.layers for s in l.strips for b in s.channelbags] if keys.animation_data and keys.animation_data.action else []
        for b in bags:
            for f in [f for f in b.fcurves if f.data_path == path]: b.fcurves.remove(f)
        for i in np.flatnonzero(need): keys.key_blocks[k].value = c[i]; keys.key_blocks[k].keyframe_insert('value', frame=first+int(i))
        for f in [f for l in keys.animation_data.action.layers for s in l.strips for b in s.channelbags for f in b.fcurves if f.data_path == path]:
            for p in f.keyframe_points: p.interpolation = 'LINEAR'
    scene.frame_end = max(scene.frame_end, first+number-1); scene.frame_set(first); print(f'{number} pictures at {fps:g} a second, blinks begin at pictures', *(first+i for i in range(1, number) if c[i] > 0 and c[i-1] == 0))

bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.new).resolve()), copy=True); print('saved', a.new)
