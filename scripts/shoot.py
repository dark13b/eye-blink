"""shoot.py (runs inside Blender): one picture with the real skin of both eyes, open to shut, from the front and from both sides. The scene is only read.

    blender -b <new.blend> --factory-startup --python-exit-code 1 -P shoot.py -- <head.npz> <sheet.png> [closures, default 0 0.5 1]
    blender -b <new.blend> --factory-startup --python-exit-code 1 -P shoot.py -- <head.npz> <film.png> --film <first> <last>

--film  the motion itself: every picture of the timeline from first to last, from the front, read from left to right.

Uses the lights of the scene, or a soft one of its own if there are none.
"""
import sys
from pathlib import Path
import bpy, mathutils, numpy as np

argv = sys.argv[sys.argv.index('--')+1:]; H = np.load(argv[0]); sheet = Path(argv[1]).resolve(); film = '--film' in argv; stages = [float(x) for x in argv[2:] if x != '--film'] or [0., .5, 1.]
sc = bpy.context.scene; eye = H['co'][np.unique(H['f'][H['m'] == 1])]; low, high = eye.min(0), eye.max(0); wide = 1.15*(high[0]-low[0]); middle = (low+high)/2; W, HI = 640, 300
face = next(o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and 'eyeBlinkRight' in o.data.shape_keys.key_blocks and not (o.data.shape_keys.animation_data and any('"eyeBlinkRight"' in d.data_path for d in o.data.shape_keys.animation_data.drivers)))
if film and len(stages) != 2: sys.exit('--film needs the first and the last picture')
if face.data.shape_keys.animation_data and not film: face.data.shape_keys.animation_data.action = None
for r in bpy.data.objects:
    if r.type == 'ARMATURE': r.data.pose_position = 'REST'
    if r.type == 'MESH' and r.data.shape_keys:
        for k in r.data.shape_keys.key_blocks[1:]: k.mute = not k.name.startswith('eyeBlink')      # the blink alone, on a face at rest
if not any(o.type == 'LIGHT' and not o.hide_render for o in sc.objects):
    l = bpy.data.objects.new('soft', bpy.data.lights.new('soft', 'AREA')); l.data.size = 4*wide; l.data.energy = 200*wide**2; sc.collection.objects.link(l); at = middle+[1.5*wide, -4*wide, 3*wide]; l.location = at@H['turn']; l.rotation_euler = mathutils.Vector((middle-at)@H['turn']).to_track_quat('-Z', 'Y').to_euler()
cam = bpy.data.objects.new('eyes', bpy.data.cameras.new('eyes')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.ortho_scale = wide; cam.data.clip_start, cam.data.clip_end = .001*wide, 100*wide
sc.render.engine = 'CYCLES'; sc.cycles.samples = 16; sc.cycles.use_denoising = True; sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, HI, 100; sc.render.use_compositing = sc.render.use_sequencer = False; sc.render.image_settings.file_format = 'PNG'; rows = []


def shot(yaw, name):
    a = np.radians(yaw); away = np.array([np.sin(a), -np.cos(a), 0.])*5*wide; cam.location = (middle+away)@H['turn']; cam.rotation_euler = mathutils.Vector(-away@H['turn']).to_track_quat('-Z', 'Y').to_euler()
    one = sheet.with_name(f'{sheet.stem}_{name}.png'); sc.render.filepath = str(one); bpy.ops.render.render(write_still=True); i = bpy.data.images.load(str(one)); p = np.empty(4*W*HI, 'f4'); i.pixels.foreach_get(p); one.unlink(); return p.reshape(HI, W, 4)


keys = face.data.shape_keys.key_blocks
if film:
    for f in range(int(stages[0]), int(stages[1])+1): sc.frame_set(f); rows.append(shot(0, f)); print(f'picture {f}: right eye {keys["eyeBlinkRight"].value*100:.0f} % shut, left eye {keys["eyeBlinkLeft"].value*100:.0f} %')
    rows += [np.ones_like(rows[0])]*(-len(rows) % 3); rows = [np.concatenate(rows[i:i+3], 1) for i in range(0, len(rows), 3)]
else:
    for c in stages:
        for k in ('eyeBlinkRight', 'eyeBlinkLeft'): keys[k].value = c
        rows.append(np.concatenate([shot(yaw, f'{c*100:03.0f}_{yaw:+d}') for yaw in (0, 45, -45)], 1))
all_ = np.concatenate(rows[::-1], 0); o = bpy.data.images.new('sheet', all_.shape[1], all_.shape[0]); o.pixels.foreach_set(all_.ravel()); o.filepath_raw = str(sheet); o.file_format = 'PNG'; o.save(); print('sheet', sheet)
