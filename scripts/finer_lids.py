"""finer_lids.py (runs inside Blender): splits the long edges of the skin around both eyes, for a face that is too coarse to blink. Saves a new scene.

    blender -b <head.blend> --factory-startup --python-exit-code 1 -P finer_lids.py -- <head.npz> <finer.blend> [longest edge in mm, default 1.2]

head.npz must have been through head.py. The face keeps its shape, colours, weights and other shape keys, the lids only get more points.
Finer than the default was not better on the face it was tried on: 1.2 gave no crushed skin, 1.0 and .8 did, at the outer corner.
Afterwards start again with the new scene: dump_head.py, head.py, make_blink.py ...
"""
import sys
from pathlib import Path
import bmesh, bpy, numpy as np

argv = sys.argv[sys.argv.index('--')+1:]; H = np.load(argv[0]); new = Path(argv[1]).resolve(); longest = (float(argv[2]) if len(argv) > 2 else 1.2)*float(H['unit'])
if new == Path(bpy.data.filepath).resolve(): sys.exit('give the new scene another name')
skin = np.zeros(len(H['co']), bool); skin[np.unique(H['f'][H['m'] == 0])] = True; near = np.min([np.linalg.norm(H['co']-e, axis=1) for e in H['eyes']], 0) < 20*float(H["unit"])
for i, name in enumerate(H['objects']):
    mine = np.flatnonzero((H['ob'] == i) & skin & near)
    if not len(mine): continue
    d = bpy.data.objects[str(name)].data; M = H['mat'][i][:3, :3]; only_triangles = all(p.loop_total == 3 for p in d.polygons); bm = bmesh.new(); bm.from_mesh(d); before = len(bm.verts); mark = bm.verts.layers.int.new('lids'); bm.verts.ensure_lookup_table()
    for v in H['vi'][mine]: bm.verts[v][mark] = 1
    for _ in range(8):
        cut = [e for e in bm.edges if e.verts[0][mark] and e.verts[1][mark] and np.linalg.norm(M@(e.verts[0].co-e.verts[1].co)) > longest]
        if not cut: break
        for g in bmesh.ops.subdivide_edges(bm, edges=cut, cuts=1, use_grid_fill=True, use_single_edge=True)['geom_inner']:
            if isinstance(g, bmesh.types.BMVert): g[mark] = 1
        if only_triangles: bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.verts.layers.int.remove(mark); after = len(bm.verts); bm.to_mesh(d); bm.free(); d.update(); print(f'"{name}": {before} points became {after}')
    if d.has_custom_normals: print('this mesh carries its own shading directions: look at the open lids, and clear or remake them if they show marks')
bpy.ops.wm.save_as_mainfile(filepath=str(new), copy=True); print('saved', new)
