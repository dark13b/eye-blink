"""real_eye.py (runs inside Blender): takes the old eyeballs out of a copy of the scene and builds realistic ones in their place.

    blender -b <head.blend> --factory-startup --python-exit-code 1 -P real_eye.py -- <head.npz> <maps folder> <new.blend> [--look OUT DOWN]

head.npz  of dump_head.py, after head.py has found the lid lines in it        maps folder  from eye_maps.py
--look    where the eyes look, degrees outward and down (default 2 4). guide_lines.py prints the numbers of your reference.

Every eye becomes two objects. RealEye_Right is one skin: wet white, and a clear cornea that bulges 1.3 mm out of it. RealIris_Right lies behind it, with the shape
key "wide" for the pupil. Both hang on EYE_LIGHT, which has the property "pupil": how wide the pupil LOOKS through the cornea, in mm.
Do this BEFORE the blink is made: the shut lids have to roll over the new, rounder eye. Go on with dump_head.py --eye "RealEye_*".
"""
import argparse
import sys
from pathlib import Path
import bpy, bmesh, numpy as np
from mathutils import Matrix

LIMBUS, CORNEA, RIM = 6.05, 7.9, 6.3             # radius of the clear part, roundness of the cornea, radius of the iris behind it, mm
NARROW, WIDE, GAIN = 1., 4.4, 1.13               # half width of the real hole in the two shapes of the iris, mm; the cornea shows it larger (measured in renders)
MAP = 32.                                        # mm across eye_white.png
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for n in ('head', 'maps', 'new'): a.add_argument(n)
a.add_argument('--look', nargs=2, type=float, default=(2., 4.), metavar=('OUT', 'DOWN')); a = a.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['-h'])
if Path(a.new).resolve() == Path(bpy.data.filepath).resolve(): sys.exit('give the new scene another name, the old one is not to be overwritten')
H = np.load(a.head); unit = float(H['unit']) if 'unit' in H.files else sys.exit('run head.py on this file first'); out, down = np.radians(a.look); maps = Path(a.maps).resolve(); sc = bpy.context.scene
link = lambda o: (sc.collection.objects.link(o), o)[1]; turn = np.array(H['turn']); eye = np.unique(H['f'][H['m'] == 1]); co = H['co']; mid = (co[eye, 0].min()+co[eye, 0].max())/2
ctrl = link(bpy.data.objects.new('EYE_LIGHT', None)); ctrl['pupil'] = 3.


def drive(owner, path, expr):
    d = owner.driver_add(path).driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 'p'; v.targets[0].id = ctrl; v.targets[0].data_path = '["pupil"]'; d.expression = expr


def mesh(name, V, F, M, mats, uv=None, keys=()):
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); [me.materials.append(m) for m in mats]; o = link(bpy.data.objects.new(name, me)); o.matrix_world = M
    if uv is not None: me.uv_layers.new(name='polar').data.foreach_set('uv', np.asarray(uv, 'f4')[[l.vertex_index for l in me.loops]].ravel())
    if keys: o.shape_key_add(name='Basis')
    for n, K in keys: o.shape_key_add(name=n).data.foreach_set('co', K.astype('f4').ravel())
    return o


class Mat:
    """Small helper to write materials as code."""
    def __init__(s, name): s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.out = s.t.nodes.new('ShaderNodeOutputMaterial')
    def put(s, q, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, q)
        else: q.default_value = v
    def n(s, kind, i={}, **kw):
        x = s.t.nodes.new('ShaderNode'+kind); [setattr(x, k, v) for k, v in kw.items()]; [s.put(x.inputs[k], v) for k, v in i.items()]; return x
    def math(s, op, a, b=0.): return s.n('Math', {0: a, 1: b}, operation=op).outputs[0]
    def step(s, x, a, b, y0=0., y1=1.): return s.n('MapRange', {'Value': x, 'From Min': a, 'From Max': b, 'To Min': y0, 'To Max': y1}, interpolation_type='SMOOTHSTEP').outputs[0]
    def tex(s, file, uv, data=False, ext='EXTEND'):
        im = bpy.data.images.get(file)
        if im is None: im = bpy.data.images.load(str(maps/file)); im.pack()
        im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; return s.n('TexImage', {0: uv}, image=im, extension=ext, interpolation='Cubic').outputs[0]
    def done(s, x): s.t.links.new(x, s.out.inputs[0]); return s.m


def eye_material(gaze, side):
    """Outside a wet white, inside clear glass, and between them a soft, slightly uneven border. Shadow and bounce rays pass the cornea, otherwise the iris would be black."""
    m = Mat('RealEye_'+side); p = m.n('TexCoord', object=gaze).outputs['Object']; q = m.n('SeparateXYZ', {0: p}).outputs; r = m.math('SQRT', m.math('ADD', m.math('MULTIPLY', q[0], q[0]), m.math('MULTIPLY', q[2], q[2])))
    r = m.math('ADD', r, m.math('MULTIPLY', m.math('SUBTRACT', m.n('TexNoise', {'Vector': p, 'Scale': .42}).outputs[0], .5), .5)); clear = m.math('MULTIPLY', m.step(r, 5.7, 6.55, 1., 0.), m.math('LESS_THAN', q[1], 0.))
    uv = m.n('CombineXYZ', {k: m.math('ADD', m.math('MULTIPLY', q[o], 1/MAP), .5) for k, o in ((0, 0), (1, 2))}).outputs[0]; bump = m.n('Bump', {'Strength': .35, 'Distance': .06*unit, 'Height': m.n('TexNoise', {'Vector': p, 'Scale': .9, 'Detail': 3.}).outputs[0]}).outputs[0]
    white = m.n('BsdfPrincipled', {'Base Color': m.tex('eye_white.png', uv), 'Roughness': .4, 'IOR': 1.38, 'Subsurface Weight': 1., 'Subsurface Radius': (1., .55, .38), 'Subsurface Scale': .4*unit, 'Coat Weight': 1., 'Coat Roughness': .06, 'Coat IOR': 1.34, 'Coat Normal': bump}).outputs[0]
    white = m.n('MixShader', {0: m.n('NewGeometry').outputs['Backfacing'], 1: white, 2: m.n('BsdfDiffuse', {'Color': (.012, .007, .005, 1)}).outputs[0]}).outputs[0]; ray = m.n('LightPath').outputs
    glass = m.n('MixShader', {0: m.math('MAXIMUM', ray['Is Shadow Ray'], ray['Is Diffuse Ray']), 1: m.n('BsdfGlass', {'Color': (1, 1, 1, 1), 'Roughness': 0., 'IOR': 1.336}).outputs[0], 2: m.n('BsdfTransparent').outputs[0]}).outputs[0]; return m.done(m.n('MixShader', {0: clear, 1: white, 2: glass}).outputs[0])


def iris_material(gaze, side):
    """The cornea gathers the light from above on the lower part of the iris: brighter there, darker at the top."""
    m = Mat('RealIris_'+side); uv = m.n('UVMap', uv_map='polar').outputs[0]; q = m.n('SeparateXYZ', {0: m.n('TexCoord', object=gaze).outputs['Object']}).outputs; gain = m.math('ADD', 1., m.step(m.math('MULTIPLY', q[2], -1.), -3.5, 5.5, -.5, .6))
    c = m.n('HueSaturation', {'Hue': .5, 'Saturation': 1., 'Value': gain, 'Color': m.tex('iris.png', uv, ext='REPEAT')}).outputs[0]; nor = m.n('Bump', {'Strength': 1., 'Distance': .2*unit, 'Height': m.tex('iris_bump.png', uv, True, 'REPEAT')}).outputs[0]
    return m.done(m.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .5, 'IOR': 1.08, 'Subsurface Weight': .2, 'Subsurface Radius': (1., .5, .25), 'Subsurface Scale': .2*unit, 'Normal': nor}).outputs[0])


dark = Mat('RealDark'); dark = dark.done(dark.n('BsdfPrincipled', {'Base Color': (.002, .002, .002, 1), 'Roughness': 1., 'Specular IOR Level': 0.}).outputs[0])
grid = lambda n, k: (lambda i, j: np.stack([i*k+j, i*k+j+1, (i+1)*k+j+1, (i+1)*k+j], -1).reshape(-1, 4))(*np.meshgrid(np.arange(n-1), np.arange(k-1), indexing='ij'))
for side, s in (('Right', -1), ('Left', 1)):
    P = co[eye[s*(co[eye, 0]-mid) > 0]]/unit; front = P[P[:, 1] < np.median(P[:, 1])] if len(P) > 400 else P      # the ball that fits the front of the old eye best, cornea and all
    q = np.linalg.lstsq(np.c_[2*front, np.ones(len(front))], (front*front).sum(1), rcond=None)[0]; C = q[:3]; d = np.linalg.norm(front-C, axis=1); R = float(np.median(d))
    if not 9 < R < 17: sys.exit(f'{side}: the old eyeball would be {2*R:.0f} mm wide (adult: 24). Is --eye right, and head.py run on this file?')
    print(f'{side} eye: ball {2*R:.1f} mm wide, the old one lies up to {np.abs(d-R).max():.2f} mm beside it')
    X = np.array([np.cos(out), s*np.sin(out), 0.]); A = np.array([s*np.sin(out)*np.cos(down), -np.cos(out)*np.cos(down), -np.sin(down)]); Z = np.cross(A, X)      # its frame: across, looking direction, up
    M = np.eye(4); M[:3, :3] = turn.T@np.stack([s*X, -A, Z], 1)*unit; M[:3, 3] = turn.T@(C*unit); gaze = link(bpy.data.objects.new('RealGaze_'+side, None)); gaze.matrix_world = Matrix(M); gaze.empty_display_size = 5.      # its x runs toward the temple in both eyes, so the white can be mirrored
    N = np.eye(4); N[:3, :3] = turn.T@np.stack([X, -A, Z], 1)*unit; N[:3, 3] = M[:3, 3]; N = Matrix(N)

    # one surface: a ball and a rounder cornea that flow into each other
    th = np.linspace(0, np.pi, 161); ph = np.linspace(0, 2*np.pi, 161); c0 = np.sqrt(R*R-LIMBUS**2)-np.sqrt(CORNEA**2-LIMBUS**2); q = CORNEA**2-c0*c0*np.sin(th)**2; rc = np.where((q > 0) & (th < np.pi/2), c0*np.cos(th)+np.sqrt(np.maximum(q, 0)), 0); r = R+.5*(rc-R+np.sqrt((rc-R)**2+.05))
    V = (r[:, None, None]*np.stack([np.sin(th)[:, None]*np.cos(ph[:-1]), -np.cos(th)[:, None]*np.ones(160), np.sin(th)[:, None]*np.sin(ph[:-1])], -1)).reshape(-1, 3); f = grid(len(th), 161); i, j = f//161, f % 161 % 160; f = (i*160+j)[:, ::-1]
    V[:160] = V[:160].mean(0); V[-160:] = V[-160:].mean(0); mesh('RealEye_'+side, V, [list(dict.fromkeys(x if 160 <= min(x) and max(x) < len(V)-160 else [0 if y < 160 else len(V)-160 if y >= len(V)-160 else y for y in x])) for x in f.tolist()], N, [eye_material(gaze, side)])

    # iris: polar sheet, two widths of the hole, the frill round the pupil and its back wall; a dark disc behind
    n, k = 120, 256; rho = np.linspace(0, 1, n); an = np.linspace(0, 2*np.pi, k+1); seat = np.sqrt(R*R-RIM**2)-.22

    def ring(hole):
        r = hole+rho*(RIM-hole); y = seat+.55*(1-rho)**1.3-.12*np.exp(-rho*(RIM-hole)/.1); r, y = np.r_[hole+.1, r], np.r_[y[0]-.45, y]; return np.stack([r[:, None]*np.cos(an), -y[:, None]*np.ones(k+1), r[:, None]*np.sin(an)], -1).reshape(-1, 3)
    disc = np.c_[7.2*np.cos(an[:-1:4]), np.full(k//4, 1.2-seat), 7.2*np.sin(an[:-1:4])]; F = grid(n+1, k+1).tolist(); rr = np.clip(1-np.r_[0, rho], .002, .998); uv = np.stack(np.broadcast_arrays(an[None]/(2*np.pi), rr[:, None]), -1).reshape(-1, 2)
    base = ring(NARROW); o = mesh('RealIris_'+side, np.r_[base, disc], F+[(len(base)+np.arange(k//4)).tolist()], N, [iris_material(gaze, side), dark], np.r_[uv, 0*disc[:, :2]], [('wide', np.r_[ring(WIDE), disc])]); o.data.polygons[-1].material_index = 1; drive(o.data.shape_keys.key_blocks['wide'], 'value', f'(p/2/{GAIN}-{NARROW})/{WIDE-NARROW}')

# ---- the old eyes: only their own points go, a face in the same mesh stays as it is
for i, name in enumerate(H['objects']):
    o = bpy.data.objects[str(name)]; on = H['ob'] == i; kind = np.zeros(len(co), bool); kind[eye] = True; rest = np.zeros(len(co), bool); rest[np.unique(H['f'][H['m'] != 1])] = True; gone = set(H['vi'][on & kind & ~rest].tolist())
    if not gone: continue
    if len(gone) == len(o.data.vertices): bpy.data.objects.remove(o); continue
    b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[j] for j in gone], context='VERTS'); b.to_mesh(o.data); b.free()
bpy.context.view_layer.update(); bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.new).resolve()), copy=True); print('saved', a.new, '| next: dump_head.py with --eye "RealEye_*"')
