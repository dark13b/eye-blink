"""real_film.py (runs inside Blender): lights the two eyes like a close-up at a window and renders them, blink and pupil together.

    blender -b <blink.blend> --factory-startup --python-exit-code 1 -P real_film.py -- <head.npz> <folder> [--skin MATERIAL] [--percent 50] [--samples 64] still [still ...]
    blender -b <blink.blend> --factory-startup --python-exit-code 1 -P real_film.py -- <head.npz> <folder> [--skin MATERIAL] --film front|side [--frames FIRST LAST]

still     view,shut,pupil   for example front,0,5.2  front,1,5  side,1,5  side,.5,5    (shut 0 to 1; pupil in mm as it looks through the cornea)
--film    198 pictures at 30 a second, named f0000.png on: a slow opening out of the dark, two blinks at real speed, a slow closing. It loops.
--skin    gives this material light that scatters under the skin, and a fine grain
--save    writes the lit scene to this new file, to go on by hand

Needs a scene that went through real_eye.py and apply_blink.py. The scene is only read. Pictures that already exist in the folder are kept, so a film can go on where it stopped.
"""
import argparse, math, sys, time
from pathlib import Path
import bpy, mathutils, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import pupil

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('head'); a.add_argument('folder'); a.add_argument('still', nargs='*'); a.add_argument('--skin'); a.add_argument('--percent', type=int, default=50); a.add_argument('--samples', type=int, default=64); a.add_argument('--film', choices=('front', 'side')); a.add_argument('--frames', nargs=2, type=int); a.add_argument('--save')
a = a.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['-h']); H = np.load(a.head); unit, turn = float(H['unit']), np.array(H['turn']); sc = bpy.context.scene; out = Path(a.folder).resolve(); out.mkdir(parents=True, exist_ok=True)
ctrl = bpy.data.objects.get('EYE_LIGHT') or sys.exit('there is no EYE_LIGHT in this scene: run real_eye.py first')
has = [o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and 'eyeBlinkRight' in o.data.shape_keys.key_blocks]; face = next((o for o in has if not any('"eyeBlinkRight"].value' in d.data_path for d in (o.data.shape_keys.animation_data.drivers if o.data.shape_keys.animation_data else ()))), None) or sys.exit('there is no blink in this scene: run apply_blink.py first')
keys = face.data.shape_keys.key_blocks; eye = H['co'][np.unique(H['f'][H['m'] == 1])]; half = (eye[:, 0].min()+eye[:, 0].max())/2; ball = [eye[(eye[:, 0] > half) == s] for s in (False, True)]; C = [(b.min(0)+b.max(0))/2 for b in ball]; mid = (C[0]+C[1])/2
if face.data.shape_keys.animation_data: face.data.shape_keys.animation_data.action = None
world = lambda p: mathutils.Vector(np.asarray(p, 'f8')@turn)                      # from the frame of the head (x toward her left, -y to the front, z up) into the scene
M = 1000*unit                                                                     # one metre


def aim(o, at, to): o.location = world(at); o.rotation_euler = (world(to)-world(at)).to_track_quat('-Z', 'Y').to_euler()


# ---- light: a window with panes, so that its picture on the cornea looks like one, and three soft ones that leave no reflection
for o in sc.objects:
    if o.type == 'LIGHT': o.hide_render = True
def lamp(name, at, to, watt, colour, size, glossy=True):
    l = bpy.data.lights.new(name, 'AREA'); l.shape = 'RECTANGLE' if len(size) == 2 else 'DISK'; l.size = size[0]*M
    if len(size) == 2: l.size_y = size[1]*M
    l.energy, l.color = watt*M*M, colour; o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); aim(o, at, to); o.visible_glossy = o.visible_transmission = glossy; return o
az, el = np.radians([-27, 22]); d = np.array([np.sin(az)*np.cos(el), -np.cos(az)*np.cos(el), np.sin(el)]); side = np.array([-d[1], d[0], 0])/np.hypot(d[0], d[1]); up = np.cross(d, side); up *= np.sign(up[2])
for i in range(2):
    for j, (f, tint) in enumerate(((.42, (.86, .90, .86)), (.92, (.95, .98, 1.)), (1.3, (.88, .96, 1.)))):      # ground, house, sky
        at = mid+M*(.75*d+((i+.5)/2-.5)*.40*side+((j+.5)/3-.5)*.50*up); lamp(f'Window{i}{j}', at, at-d*M, 8.5/6*f*(1.1, .82)[i], tint, (.165, .132))
for n, at, size, watt in (('Front', (.10, -.95, .12), .9, 2.5), ('Low', (0., -.8, -.45), .7, 4.5), ('Fill', (.66, -.58, -.02), .7, 3.)): lamp(n, mid+M*np.array(at), mid, watt, (1., .95, .89), (size,), False)
sc.world = bpy.data.worlds.new('Room'); sc.world.use_nodes = True; next(n for n in sc.world.node_tree.nodes if n.type == 'BACKGROUND').inputs[0].default_value = (.045, .042, .04, 1)

# ---- skin: light scatters in it, and a fine grain that stays on its place while the lid slides
if a.skin:
    mat = bpy.data.materials.get(a.skin) or sys.exit(f'there is no material "{a.skin}"'); nt = mat.node_tree; p = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    for o in (o for o in bpy.data.objects if o.type == 'MESH' and mat.name in o.data.materials):
        co = np.empty(3*len(o.data.vertices), 'f4'); (o.data.shape_keys.reference_key.data if o.data.shape_keys else o.data.vertices).foreach_get('co', co); at = o.data.attributes.get('rest') or o.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); at.data.foreach_set('vector', co*np.repeat([np.mean(o.matrix_world.to_scale())/unit], len(co)).astype('f4'))      # mm
    p.subsurface_method = 'RANDOM_WALK'
    for k, v in (('Subsurface Weight', 1.), ('Subsurface Radius', (1., .35, .2)), ('Subsurface Scale', 1.1*unit), ('Roughness', .45)): p.inputs[k].default_value = v
    rest = nt.nodes.new('ShaderNodeAttribute'); rest.attribute_name = 'rest'; old = p.inputs['Normal'].links[0].from_socket if p.inputs['Normal'].links else None
    for scale, depth in ((1.6, .05), (4.5, .03)):
        t = nt.nodes.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = scale; t.inputs['Detail'].default_value = 3.; b = nt.nodes.new('ShaderNodeBump'); b.inputs['Strength'].default_value = .6; b.inputs['Distance'].default_value = depth*unit
        nt.links.new(rest.outputs['Vector'], t.inputs['Vector']); nt.links.new(t.outputs[0], b.inputs['Height']); old and nt.links.new(old, b.inputs['Normal']); old = b.outputs[0]
    nt.links.new(old, p.inputs['Normal'])

# ---- camera and render
cam = bpy.data.objects.new('CloseUp', bpy.data.cameras.new('CloseUp')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.clip_start, cam.data.clip_end = .01*M, 50*M
def view(name):
    yaw, wide, at = (0., 131., mid+[0, 0, 4*unit]) if name == 'front' else (np.radians(62), 74., C[1]+[0, 0, 3*unit]); q = np.array([np.sin(yaw), -np.cos(yaw), 0.]); cam.data.ortho_scale = wide*unit; aim(cam, at+.34*M*q, at)
r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = 1920, 960, a.percent, 30; r.use_compositing = r.use_sequencer = False; r.image_settings.file_format = 'PNG'; r.use_persistent_data = True
c = sc.cycles; c.samples, c.use_denoising, c.max_bounces, c.transparent_max_bounces, c.sample_clamp_indirect, c.caustics_refractive, c.caustics_reflective = a.samples, True, 10, 12, 4., False, False
sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = 'Khronos PBR Neutral', 'None', 0.      # keeps the colour of bright skin; AgX makes it pale and pink
card = bpy.context.preferences.addons['cycles'].preferences
for kind in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
    try: card.compute_device_type = kind
    except TypeError: continue
    card.get_devices(); use = [x for x in card.devices if x.type == kind]
    if use:
        for x in card.devices: x.use = x.type == kind
        c.device = 'GPU'; break
view(a.film or 'front')
if a.save: bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.save).resolve()), copy=True)


def shoot(path):
    t = time.time(); part = path.with_suffix('.part.png'); r.filepath = str(part); bpy.ops.render.render(write_still=True); part.replace(path); print('PICTURE', path.name, f'{time.time()-t:.1f} s', flush=True)


r.use_motion_blur = False
for s in a.still:
    v, shut, wide = s.split(','); view(v)
    for k in ('eyeBlinkRight', 'eyeBlinkLeft'): keys[k].value = float(shut)
    ctrl['pupil'] = float(wide); ctrl.update_tag(); shoot(out/f'{s.replace(",", "_")}.png')
if a.film:
    SUB = 4; n = round(pupil.LENGTH*30); shut, wide = pupil.plan(np.arange(n*SUB+1)/(30*SUB)); bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'; view(a.film)
    for i in range(n*SUB+1):
        for k in ('eyeBlinkRight', 'eyeBlinkLeft'): keys[k].value = shut[i]; keys[k].keyframe_insert('value', frame=1+i/SUB)
        ctrl['pupil'] = float(wide[i]); ctrl.keyframe_insert('["pupil"]', frame=1+i/SUB)
    r.use_motion_blur, r.motion_blur_shutter = True, .5
    for i in range(a.frames[0] if a.frames else 0, (a.frames[1] if a.frames else n-1)+1):
        if not (out/f'f{i:04d}.png').exists(): c.seed = i; sc.frame_set(1+i); shoot(out/f'f{i:04d}.png')
    print('film done:', f'ffmpeg -framerate 30 -i "{out}/f%04d.png" -crf 12 -pix_fmt yuv420p film.mp4')
