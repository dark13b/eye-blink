"""demo_face.py (runs inside Blender): builds two eyes from formulas, to try the whole skill without a real face.

    blender -b --factory-startup --python-exit-code 1 -P demo_face.py -- <demo.blend> <demo_skin.png>

Then go through the steps of SKILL.md with --skin Demo_Skin --eye Demo_Eye Demo_Iris --lash Demo_Lash. Every check has to pass: if one fails here, the computer or a change to the scripts is at fault and not a face.
Millimetres in here, metres in the scene. The face looks toward -y.
"""
import sys
from pathlib import Path
import bpy, numpy as np

new, png = (str(Path(p).resolve()) for p in sys.argv[sys.argv.index('--')+1:][:2])
BALL, LID, AT, HALF, UP, LOW, FOLD, MAP = 12.5, 14.7, 31., 14.5, 6.3, 4.2, 4.6, 180      # radius of the eyeball and of the lid in front of it, middle of the eye, half its width, height of both borders, way from the border to the fold, mm on the whole skin map
unit = lambda a: a/np.linalg.norm(a, axis=-1, keepdims=True)


def ss(x, a, b): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def bow(r, x):
    """Depth of a ball of radius r at the distance x from its middle, going on straight where it would turn back."""
    e = .92*r; return -np.sqrt(r*r-np.minimum(x, e)**2)+np.maximum(x-e, 0)*e/np.sqrt(r*r-e*e)


# ---- the opening: upper border from the inner to the outer corner, lower border back
lid = lambda x, h: h*np.maximum(1-(x/HALF)**2, 0)**1.25; x = np.linspace(-HALF, HALF, 2001); arc = lambda h: np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(lid(x, h))))]; even = lambda h, n: np.interp(np.linspace(0, 1, n), arc(h)/arc(h)[-1], x)
xu, xl = even(UP, 49), even(-LOW, 45)[::-1][1:-1]; loop = np.r_[np.c_[xu, lid(xu, UP)], np.c_[xl, lid(xl, -LOW)]]; N = len(loop); rim = np.hypot(*loop.T); way = loop/rim[:, None]
room = lambda way, rim: np.where(way[..., 0] < 0, np.minimum(AT/np.maximum(-way[..., 0], 1e-6), 55), 55)-rim            # from the border to the middle of the face or 55 mm away


def skin(way, rim, d):
    """Outer skin at the distance d from the border: across, depth, up."""
    s = room(way, rim); r = rim+s*np.tanh(d/s)/np.tanh(100/s); p = way*r[..., None]; face = -6+(p[..., 0]+AT)**2/220; y = -1.5*np.log(np.exp(-face/1.5)+np.exp(-bow(LID, r)/1.5))
    return np.stack([p[..., 0], y+.9*np.exp(-((d-FOLD)/.6)**2)*ss(way[..., 1], .1, .5), p[..., 1]], -1)


rows = [skin(way, rim, d) for d in (0, .4, .8, 1.2, 1.6, 2, 2.5, 3, 3.5, 4, 4.3, 4.6, 4.9, 5.2, 5.7, 6.3, 7, 8, 9.3, 11, 13, 16, 20, 25, 32, 42, 58, 100)][::-1]; outer = len(rows)
for back, slant in (.3, .15), (.9, .45), (1.8, .7): h = np.abs(loop[:, 1]); rows.append(rows[outer-1]+np.c_[0*h, 0*h+back, -np.sign(loop[:, 1])*slant*ss(h, 0, 3)])      # slanted edge of the lid
for more in (.6, 1.5, 3, 5, 7): r = rim+more; rows.append(np.c_[way[:, 0]*r, np.maximum(bow(BALL+.35, r), rows[outer+2][:, 1]+.1*more), way[:, 1]*r])      # inner side, along the eyeball
P = np.concatenate(rows); i = np.arange(len(P)).reshape(-1, N); j = np.roll(i, -1, 1); quads = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4); part = np.zeros(len(quads), int)
uv = np.c_[.5+(P[:, 0]+AT)/MAP, .55+P[:, 2]/MAP]; ring = np.arange(len(P))//N-outer+1; k = ring > 0; uv[k] = [.5+AT/MAP, .55]+(np.tile(loop, (len(rows), 1))*(1-.11*ring)[:, None])[k]/MAP      # edge and inner side of the lids lie inside the opening

# ---- eyeball and lashes
a, b = np.meshgrid(np.linspace(0, np.pi, 33), np.linspace(0, 2*np.pi, 48, endpoint=False), indexing='ij'); ball = BALL*np.stack([np.sin(a)*np.cos(b), -np.cos(a), np.sin(a)*np.sin(b)], -1).reshape(-1, 3); i = np.arange(len(ball)).reshape(33, 48); j = np.roll(i, -1, 1)
balls = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4); iris = 1+(np.arange(len(balls)) < 5*48)
hairs, tubes = [], []
for number, h, length, start, end in ((34, UP, 7., -15, 50), (22, -LOW, 4., -35, -50)):
    for s in np.linspace(.06, .96, number):
        x0 = np.interp(s, np.linspace(0, 1, 49), even(h, 49)); q = np.array([[x0, lid(x0, h)]]); r = np.hypot(*q.T); root = skin(q/r[:, None], r, np.array([.15]))[0]; side = np.radians(70*(s-.45)); e = np.radians(np.linspace(start, end, 7))
        d = np.stack([np.cos(e)*np.sin(side), -np.cos(e)*np.cos(side), np.sin(e)], 1); c = root+np.r_[[[0, 0, 0]], np.cumsum(d[:-1]*length*(.7+.3*np.sin(np.pi*s))/6, 0)]; u = unit(np.cross(d, [0, 0, 1.])); v = np.cross(u, d)
        w = np.radians([0, 120, 240]); ring = c[:, None]+(np.cos(w)[:, None]*u[:, None]+np.sin(w)[:, None]*v[:, None])*np.linspace(.07, .01, 7)[:, None, None]; n = 21*len(hairs); hairs.append(ring.reshape(-1, 3)); i = n+np.arange(21).reshape(7, 3); j = np.roll(i, -1, 1); tubes.append(np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4))
hairs, tubes = np.concatenate(hairs), np.concatenate(tubes)

# ---- both halves in one mesh
V = np.concatenate([P, ball, hairs])+[AT, 0, 0]; Q = np.concatenate([quads, balls+len(P), tubes+len(P)+len(ball)]); part = np.r_[part, iris, np.full(len(tubes), 3)]; uv = np.r_[uv, np.zeros((len(V)-len(uv), 2))]
V = np.r_[V, V*[-1, 1, 1]]; uv = np.r_[uv, np.c_[1-uv[:, 0], uv[:, 1]]]; Q = np.r_[Q, Q[:, ::-1]+len(V)//2]; part = np.r_[part, part]
me = bpy.data.meshes.new('Demo_Head'); me.from_pydata((V*.001).tolist(), [], Q.tolist()); me.update(); me.uv_layers.new(name='Demo').data.foreach_set('uv', uv[Q].astype('f4').ravel()); me.polygons.foreach_set('material_index', part.astype('i4')); me.polygons.foreach_set('use_smooth', np.ones(len(Q), bool))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
head = bpy.data.objects.new('Demo_Head', me); bpy.context.scene.collection.objects.link(head)

# ---- skin map: a dark line in the fold and one at the lash roots, as on a real face
size = 1536; X, Y = np.meshgrid((np.arange(size)+.5)/size, (np.arange(size)+.5)/size); p = np.stack([np.abs(X-.5)*MAP-AT, (Y-.55)*MAP], -1); r = np.maximum(np.hypot(p[..., 0], p[..., 1]), 1e-6); w = p/r[..., None]
o = np.argsort(np.arctan2(way[:, 1], way[:, 0])); rm = np.interp(np.arctan2(w[..., 1], w[..., 0]), np.arctan2(way[:, 1], way[:, 0])[o], rim[o], period=2*np.pi); s = room(w, rm); d = s*np.arctanh(np.clip((r-rm)/s*np.tanh(100/s), 0, .9999))
top = ss(w[..., 1], .1, .5); noise = np.random.default_rng(1).normal(size=(size, size)); shade = 1-.4*top*np.exp(-((d-FOLD)/.35)**2)-(.25+.35*top)*np.exp(-(d/.5)**2)*(r > rm-1)+.012*noise
im = bpy.data.images.new('Demo_Skin', size, size); im.pixels.foreach_set(np.clip(np.concatenate([shade[..., None]*[.78, .57, .47], np.ones((size, size, 1))], -1), 0, 1).astype('f4').ravel()); im.filepath_raw = png; im.file_format = 'PNG'; im.save(); im.pack()
for name, colour in (('Demo_Skin', None), ('Demo_Eye', (.8, .78, .75, 1)), ('Demo_Iris', (.10, .05, .02, 1)), ('Demo_Lash', (.02, .015, .01, 1))):
    m = bpy.data.materials.new(name); shader = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); shader.inputs['Roughness'].default_value = .5 if name == 'Demo_Skin' else .2; me.materials.append(m)
    if colour: shader.inputs['Base Color'].default_value = colour
    else: t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = im; m.node_tree.links.new(t.outputs['Color'], shader.inputs['Base Color'])
bpy.ops.wm.save_as_mainfile(filepath=new); print('saved', new, len(V), 'points')
