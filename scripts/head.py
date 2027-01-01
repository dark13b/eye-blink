"""head.py : the head as every tool of this skill sees it, and the small picture maker they share.

    python head.py <head.npz> <lines.png>                  finds the lid lines on the open face and draws them. Look at the picture before going on.
    python head.py <head.npz> <lines.png> <trace.json>     puts your own lines in place of wrong ones, keeps them in head.npz and draws again.
        {"Right up": [[x, y], [x, y], ...], "Left low": [...]}      pixels of the last <lines.png>, from corner to corner, 5 points or more;
        up = border of the upper lid, low = border of the lower lid, crease = fold above the upper lid
    python head.py <head.npz> <lines.png> <other head.npz> takes the lines of the same face from another file: they belong to the lids and stay when the eyeball is replaced.

Inside the tools: millimetres, +z up, the face looks toward -y, x = 0 half way between the eyes.
"Right" is HER right eye, on the left of the picture (x < 0). Sizes are those of an adult eye, 29 mm from corner to corner;
a head of another size (centimetres, a doll, a giant) is measured by its eyes and scaled to that, so the same numbers fit.
"""
import json, sys
import numpy as np, cv2
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter, gaussian_filter1d
try:
    from numba import njit
except ImportError:
    print('numba is missing: everything still works, the pictures take minutes instead of seconds')
    njit = lambda f: f

SKIN, EYE, WET, LASH, BROW, REST = range(6)      # part of the head a triangle belongs to
SIDES = 'Right', 'Left'
KEY = {s: 'eyeBlink' + s for s in SIDES}
ADULT = 29.                                      # mm between the corners of an adult eye
LINES = 'up', 'low', 'crease'

unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def ss(x, a, b):
    """0 below a, 1 above b, a soft step between."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def comps(f, n):
    """Number of the connected piece every point belongs to."""
    i, j = np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]]
    return connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]


# ---------------------------------------------------------------- pictures
@njit
def fill(P, F, w, h):
    """Nearest triangle per pixel. P = (column, row, depth) of every point. Returns depth, triangle, weights of its 2nd and 3rd point."""
    Z = np.full((h, w), 1e9, np.float32); I = np.full((h, w), -1, np.int32); B = np.zeros((h, w, 2), np.float32)
    for t in range(len(F)):
        a, b, c = P[F[t, 0]], P[F[t, 1]], P[F[t, 2]]
        ax, ay, bx, by, cx, cy = a[0]-.5, a[1]-.5, b[0]-.5, b[1]-.5, c[0]-.5, c[1]-.5
        d = (bx-ax)*(cy-ay) - (cx-ax)*(by-ay)
        if abs(d) < 1e-12: continue
        x0, x1 = max(0, int(np.ceil(min(ax, bx, cx)))), min(w-1, int(np.floor(max(ax, bx, cx))))
        y0, y1 = max(0, int(np.ceil(min(ay, by, cy)))), min(h-1, int(np.floor(max(ay, by, cy))))
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                u = ((x-ax)*(cy-ay) - (cx-ax)*(y-ay)) / d; v = ((bx-ax)*(y-ay) - (x-ax)*(by-ay)) / d
                if u < -1e-9 or v < -1e-9 or u+v > 1+1e-9: continue
                z = a[2] + u*(b[2]-a[2]) + v*(c[2]-a[2])
                if z < Z[y, x]: Z[y, x] = z; I[y, x] = t; B[y, x, 0] = u; B[y, x, 1] = v
    return Z, I, B


def turn(P, yaw):
    """What a camera sees that walked `yaw` degrees around the head toward her left: across, depth, up."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.stack([P[:, 0]*c + P[:, 1]*s, P[:, 1]*c - P[:, 0]*s, P[:, 2]], 1)


def back(yaw, *v):
    """A direction given as that camera sees it (across, depth, up; toward the camera is -depth), in the frame of the head."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); return unit(np.array([v[0]*c-v[1]*s, v[0]*s+v[1]*c, v[2]]))


def picture(P, f, yaw, box, px):
    """Parallel view of the triangles f. box = x0, x1, z0, z1 in mm of that view, px = mm per pixel. Returns depth, triangle (index into f), weights, points in pixels."""
    q = turn(P, yaw); q = np.stack([(q[:, 0]-box[0])/px, (box[3]-q[:, 2])/px, q[:, 1]], 1)
    w, h = int(round((box[1]-box[0])/px)), int(round((box[3]-box[2])/px)); t = q[f]
    k = np.nonzero((t[..., 0].max(1) > 0) & (t[..., 0].min(1) < w) & (t[..., 1].max(1) > 0) & (t[..., 1].min(1) < h))[0]
    Z, I, B = fill(q, f[k], w, h)
    return Z, np.where(I >= 0, k[np.maximum(I, 0)] if len(k) else -1, -1), B, q


def blend(I, B, f, val):
    """Values of the points, spread over the pixels of a picture. 0 where the picture is empty."""
    w = np.stack([1-B.sum(-1), B[..., 0], B[..., 1]], -1); r = (val[f[np.maximum(I, 0)]]*w[..., None]).sum(-2); r[I < 0] = 0
    return r


def normals(P, f, g):
    """Smooth shading directions. g = one number per point, equal for doubled seam points."""
    n = np.cross(P[f[:, 1]]-P[f[:, 0]], P[f[:, 2]]-P[f[:, 0]]); a = np.zeros((g.max()+1, 3))
    for i in range(3): np.add.at(a, g[f[:, i]], n)
    return unit(a)[g]


def clay(H, P, yaw, box, px, light=(-.45, -.8, .35), parts=(SKIN, EYE, WET, LASH)):
    """Grey picture of the shape alone (eye tinted, lashes dark), no colour map."""
    f, m = H.f[np.isin(H.m, parts)], H.m[np.isin(H.m, parts)]; Z, I, B, q = picture(P, f, yaw, box, px); t = m[np.maximum(I, 0)]
    v = 255*((unit(blend(I, B, f, normals(P, f, H.g)))@back(yaw, *light))*.5+.5)**1.2
    c = np.where((t == LASH)[..., None], [30, 26, 24], np.where(np.isin(t, (EYE, WET))[..., None], v[..., None]*[1., .75, .55], v[..., None]))
    return np.where((I >= 0)[..., None], c, 190.).clip(0, 255).astype('u1').copy(), q


# ---------------------------------------------------------------- the head
class Head:
    """head.npz of dump_head.py: co (points), f (triangles), m (part of every triangle), uv (map, optional).
    Optional: <side>_<line>_T and _W, lid lines given by hand as triangle numbers and weights; base, points used to join seams; mid, x between the eyes."""
    trouble = ''

    def __init__(self, path, co=None, strict=True):
        z = np.load(path); self.f, self.m = z['f'].astype('i8'), z['m'].astype('i8'); self.uv = z['uv'] if 'uv' in z.files else None
        self.raw = raw = (z['co'] if co is None else co).astype('f8'); e = np.unique(self.f[self.m == EYE])
        if not len(e): sys.exit('no eyeball in head.npz: name it with --eye in dump_head.py')
        if not (self.m == SKIN).any(): sys.exit('no skin in head.npz: name it with --skin in dump_head.py')
        self.mid = float(z['mid']) if 'mid' in z.files else (raw[e, 0].min()+raw[e, 0].max())/2
        d = [np.ptp(raw[e[s*(raw[e, 0]-self.mid) > 0], 2]) for s in (-1, 1)]
        self.set_unit(max(d)/25., z)                     # first guess: an eyeball is about 25 mm tall
        self.T = {(s, l): (z[f'{s}_{l}_T'], z[f'{s}_{l}_W']) for s in SIDES for l in LINES if f'{s}_{l}_T' in z.files}
        for s in SIDES:
            if all((s, l) in self.T for l in LINES): continue
            try: self.T = {**find_lines(self, s), **self.T}      # a line given by hand goes before a found one
            except LookupError as e: self.trouble = f'{s} eye: {e.args[0]}'
        if self.trouble and strict: sys.exit(self.trouble+'\nTrace the lid lines by hand, see head.py')
        if self.trouble: return
        u = np.mean([self.width(s) for s in SIDES])*self.unit/ADULT
        self.set_unit(.001 if abs(u/.001-1) < .15 else u, z)      # a head in metres with eyes of normal size keeps its true millimetres

    def set_unit(self, u, z):
        """u = scene units per millimetre of this skill."""
        self.unit = u; self.V = (self.raw-[self.mid, 0, 0])/u; b = (z['base'].astype('f8')-[self.mid, 0, 0])/u if 'base' in z.files else self.V
        self.join(b)

    def join(self, base):       # doubled points of a seam act as one point g
        self.g = np.unique(np.round(base*1e3).astype('i8'), axis=0, return_inverse=True)[1].ravel(); self.n = self.g.max()+1; self.count = np.bincount(self.g)

    def one(self, a):
        """Values per point -> per joined point."""
        return np.stack([np.bincount(self.g, a[:, i], self.n)/self.count for i in range(a.shape[1])], 1)

    def on(self, P, side, line):
        """A lid line on the head in any pose: her right eye from the outer to the inner corner, her left eye from the inner to the outer one."""
        T, W = self.T[side, line]; return (P[self.f[T]]*W[..., None]).sum(1)

    def corners(self, side, P=None):
        """Inner and outer corner."""
        P = self.V if P is None else P; u, l = (self.on(P, side, x)[::-1 if side == 'Right' else 1] for x in ('up', 'low')); return (u[0]+l[0])/2, (u[-1]+l[-1])/2

    def frame(self, side):
        """Window of lines.png for one eye: x0, x1, z0, z1."""
        e = self.V[np.unique(self.f[self.m == EYE])]; e = e[(e[:, 0] > 0) == (side == 'Left')]; x, _, z = (e.min(0)+e.max(0))/2; return x-26, x+26, z-16, z+22

    def width(self, side): a, b = self.corners(side); return np.linalg.norm((b-a)[:2])

    def balls(self):
        """Joined points that are eyeball (also iris, cornea) and those that are only a wet strip or corner piece lying on it."""
        e = self.f[np.isin(self.m, (EYE, WET))]; lab = comps(self.g[e], self.n); W = self.one(self.V); ball, wet = np.zeros(self.n, bool), np.zeros(self.n, bool)
        given = np.zeros(self.n, bool); given[self.g[self.f[self.m == WET]]] = True; pts = np.unique(self.g[e]); box = {}
        for c in np.unique(lab[pts]): v = pts[lab[pts] == c]; box[c] = v, (W[v].min(0)+W[v].max(0))/2, np.ptp(W[v], axis=0)
        for v, mid, size in box.values():
            _, m1, big = max((b for b in box.values() if b[1][0]*mid[0] > 0), key=lambda b: b[2][2])
            own = np.hypot(*(mid-m1)[[0, 2]]) < .3*big[2] and size[0] < 1.6*size[2]      # sits in the middle of the eyeball and is as tall as it is wide
            (ball if own and not given[v].any() else wet)[v] = True
        return ball, wet


class Fine:
    """The same surface with smaller triangles around the eyes, for the solver alone: it cannot work with edges over 1.6 mm. Only midpoints are added, so nothing changes its shape. For a good shut lid the mesh itself should be finer (finer_lids.py)."""

    def __init__(self, H, limit=1.6):
        self.H, self.steps = H, []; f, m, P = H.f, H.m, H.V; mids = [np.mean(H.corners(s), 0) for s in SIDES]
        for _ in range(3):
            c = P[f].mean(1); d = np.min([np.linalg.norm(c-x, axis=1) for x in mids], 0); t = f[(m == SKIN) & (d < 15)]
            if len(t) and np.median(np.linalg.norm(P[t]-P[t[:, [1, 2, 0]]], axis=-1)) <= limit: break
            k = (m == SKIN) & (d < 45); t = f[k]; e = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); e, i = np.unique(e, axis=0, return_inverse=True)
            x, y, z = (len(P)+i.reshape(-1, 3)).T; a, b, c = t.T
            f = np.r_[f[~k], np.stack([a, x, z, b, y, x, c, z, y, x, y, z], 1).reshape(-1, 3)]; m = np.r_[m[~k], np.full(4*len(t), SKIN)]; self.steps.append(e); P = self.add(P, e)
        self.f, self.m, self.V = f, m, P; self.n0 = len(H.V)
        if self.steps: Head.join(self, P)
        else: self.g, self.n, self.count = H.g, H.n, H.count
        self.lines = {k: H.on(H.V, *k) for k in H.T}; self.one = lambda a: Head.one(self, a); self.balls = lambda: Head.balls(self)

    add = staticmethod(lambda P, e: np.r_[P, (P[e[:, 0]]+P[e[:, 1]])/2])

    def real(self, e):
        """Which edges (pairs of joined points) lie on an edge of the mesh as it came: only its own points are moved in the end."""
        rep = np.zeros(self.n, int); rep[self.g] = np.arange(len(self.g)); own = sp.csr_matrix((np.ones(self.n0, bool), (np.arange(self.n0), self.H.g)), shape=(self.n0, self.H.n))
        for x in self.steps: own = sp.vstack([own, own[x[:, 0]]+own[x[:, 1]]]).tocsr()
        a, b = own[rep[e[:, 0]]], own[rep[e[:, 1]]]; return np.asarray((a+b).astype(int).getnnz(1)).ravel() <= 2

    def spread(self, P):
        """The head in another pose, on the finer triangles."""
        for e in self.steps: P = self.add(P, e)
        return P


# ---------------------------------------------------------------- lid lines
def find_lines(H, side, px=.05, step=.35):
    """Lid borders as the front view shows them, one place per column.
    In the middle: the first skin above and below the visible eye. From there to the corners the opening is followed column by column: it is the visible eye and all skin that lies
    deeper than the lids, and the lids are only looked for within a millimetre of their last place, so that no other fold is taken for them. No eye in sight and less than 0.8 mm deep: the lids meet;
    beyond the visible eye the corner is where the opening is narrowest.
    Fold: the dent above the upper border, followed like a valley on a map from outside the outer corner to the inner one. It stays above both corners: where it ends too low, the real fold gets crushed."""
    sg = -1 if side == 'Right' else 1; P = H.V; k = np.isin(H.m, (SKIN, EYE, WET)); f, m, ids = H.f[k], H.m[k], np.nonzero(k)[0]; mm = lambda x: int(round(x/px))
    e = np.unique(H.f[H.m == EYE]); e = P[e[sg*P[e, 0] > 0]]; box = e[:, 0].min()-8, e[:, 0].max()+8, e[:, 2].min()-8, e[:, 2].max()+14
    Z, I, B, _ = picture(P, f, 0, box, px); part = np.where(I >= 0, m[np.maximum(I, 0)], -1); skin = part == SKIN; seen = np.isin(part, (EYE, WET)).astype('u1')
    seen = cv2.morphologyEx(seen, cv2.MORPH_OPEN, np.ones((5, 5), 'u1')); n, lab, st, _ = cv2.connectedComponentsWithStats(seen)
    if n < 2: raise LookupError('no open eye in sight from the front. Is the face turned toward -y, is the eye open, are --skin and --eye right?')
    seen = lab == 1+st[1:, cv2.CC_STAT_AREA].argmax(); cols = np.nonzero(seen.any(0))[0]; c0 = cols[len(cols)//2]; r = np.nonzero(seen[:, c0])[0]
    top, low = {c0: np.nonzero(skin[:r[0], c0])[0][-1]}, {c0: r[-1]+np.nonzero(skin[r[-1]:, c0])[0][0]}; deep = np.where(I >= 0, Z, Z[I >= 0].max()); lid = np.where(skin, Z, np.inf)
    for way in (-1, 1):
        c, a, b = c0, top[c0], low[c0]
        while 0 < c+way < Z.shape[1]-1:
            c += way; r0, d, z = a-mm(1), deep[a-mm(1):b+mm(1)+1, c], lid[a-mm(1):b+mm(1)+1, c]; v = mm(1)+d[mm(1):-mm(1)].argmax(); pit = d[v]-max(z[:v+1].min(), z[v:].min())
            e = np.nonzero(seen[:, c])[0]; wall = z < d[v]-pit/2
            if pit >= .8: a, b = r0+v-wall[:v+1][::-1].argmax(), r0+v+wall[v:].argmax()
            elif len(e): a, b = e[0]-1, e[-1]+1      # an eyeball that lies level with the lids: its visible part is the opening
            else: break
            top[c], low[c] = a, min(e[-1]+1, b) if len(e) else b
        past = [x for x in top if (x-c0)*way > 0 and not seen[:, x].any()]      # beyond the visible eye the opening narrows up to the corner; if it widens again, that is a fold running on over the temple
        if past:
            end = min(past, key=lambda x: low[x]-top[x])
            for x in past:
                if (x-end)*way > 0: del top[x], low[x]
    a, b = min(top), max(top); xs = np.unique(np.linspace(a, b, max(int((b-a)*px/step), 16)).astype(int)); every = np.arange(a, b+1)
    clean = lambda d: gaussian_filter1d(median_filter(np.interp(every, sorted(d), [d[c] for c in sorted(d)]), mm(1.2), mode='nearest'), mm(.25), mode='nearest')[xs-a]; tops, lows = clean(top), clean(low)
    w = np.minimum(np.minimum(xs-a, b-xs)*px/1.5, 1); mid = (tops+lows)/2; tops, lows = mid+(tops-mid)*w, mid+(lows-mid)*w      # both borders run into the corners
    wide = (mm(5), mm(1))[::-sg]; cs = np.arange(max(a-wide[0], 2), min(b+wide[1], Z.shape[1]-2), mm(step)); base = np.interp(cs, xs, tops).astype(int); reach = np.arange(mm(2.5), mm(9)); g = np.where(skin, Z, np.nan); dent = np.zeros((len(cs), len(reach)))
    for i, (c, r) in enumerate(zip(cs, base)):      # how sharply the profile above the border bends inward at every height
        z = g[np.maximum(r-np.arange(mm(10)), 0), c]
        if np.isfinite(z).any(): z = cv2.GaussianBlur(np.where(np.isfinite(z), z, np.nanmax(z))[None], (0, 0), .4/px)[0]; dent[i] = 2*z[reach]-z[reach+12]-z[reach-12]
    typical = np.median(dent.max(1)); cost = .003*np.abs(reach*px-4.5)-(np.clip(dent/typical, 0, 1) if typical > .02 else 0); way = np.arange(-5, 6); step_cost = .04*np.abs(way); best, came = cost[0], []
    for row in cost[1:]:                            # cheapest way through all columns (no fold at all: 4.5 mm above the border)
        p = np.pad(best, 5, constant_values=1e9); q = np.stack([p[5+s:len(p)-5+s] for s in way])+step_cost[:, None]; came.append(way[q.argmin(0)]); best = q.min(0)+row
    h = [best.argmin()]
    for s in came[::-1]: h.append(h[-1]+s[h[-1]])
    fold = base-reach[np.array(h[::-1])]; out = {}
    for l, want, at in (('up', tops, xs), ('low', lows, xs), ('crease', fold, cs)):
        spot = []
        for y, c in zip(want.astype(int), at):      # nearest skin in this column
            r0 = max(y-mm(1), 0); q = np.nonzero(skin[r0:y+mm(1), c])[0]
            if len(q): spot.append((r0+q[np.abs(r0+q-y).argmin()], c))
        if len(spot) < 8: raise LookupError(f'the line "{l}" was found in only {len(spot)} places')
        r, c = np.array(spot).T; w = B[r, c]; out[side, l] = ids[I[r, c]], np.stack([1-w.sum(1), w[:, 0], w[:, 1]], 1)
    return out


PX = .08        # mm per pixel of lines.png


def draw_lines(H, out):
    rows = []
    for s in SIDES:
        box = H.frame(s); im, _ = clay(H, H.V, 0, box, PX, parts=(SKIN, EYE, WET)); name = s+' eye'
        for l, c in zip(LINES, ((40, 40, 230), (40, 190, 40), (230, 140, 30))):
            if (s, l) in H.T: p = H.on(H.V, s, l); cv2.polylines(im, [np.round(np.stack([(p[:, 0]-box[0])/PX, (box[3]-p[:, 2])/PX], 1)*16).astype('i4')], False, c, 2, cv2.LINE_AA, 4)
        if (s, 'up') in H.T:
            for p in H.corners(s): cv2.circle(im, (int((p[0]-box[0])/PX), int((box[3]-p[2])/PX)), 6, (200, 0, 200), 2, cv2.LINE_AA)
            name += f' {H.width(s):.1f} mm'
        cv2.putText(im, name, (10, 24), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); rows.append(im)
    if not cv2.imwrite(out, np.concatenate(rows, 1)): sys.exit(f'cannot write {out}')


def trace(H, path, lines):
    """Lines drawn by hand on lines.png -> triangles and weights in head.npz."""
    z = dict(np.load(path)); f, ids = H.f[H.m == SKIN], np.nonzero(H.m == SKIN)[0]
    for name, p in lines.items():
        side, _, line = name.partition(' ')
        if side not in SIDES or line not in LINES or len(p) < 5: sys.exit(f'"{name}": wanted is "Right" or "Left", then "up", "low" or "crease", and 5 points or more')
        box = H.frame(side); p = np.array(sorted(p), 'f8'); p[:, 0] -= round((box[1]-box[0])/PX)*(side == 'Left'); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; t = np.linspace(0, d[-1], max(int(d[-1]*PX/.35), 16)); p = np.stack([np.interp(t, d, p[:, i]) for i in (0, 1)], 1)
        _, I, B, _ = picture(H.V, f, 0, box, PX); yy, xx = np.nonzero(I >= 0); hit = [np.hypot(xx-x, yy-y).argmin() for x, y in p]; r, c = yy[hit], xx[hit]; w = B[r, c]      # nearest skin to every place
        off = np.hypot(c-p[:, 0], r-p[:, 1]).max()*PX
        if off > 3: sys.exit(f'"{name}": a point lies {off:.0f} mm beside the skin; are these pixels of the last lines.png?')
        z[f'{side}_{line}_T'], z[f'{side}_{line}_W'] = ids[I[r, c]], np.stack([1-w.sum(1), w[:, 0], w[:, 1]], 1); print('traced', name)
    np.savez(path, **z)


def carry(H, path, other):
    """The lines of the same skin in another file, where its triangles have other numbers."""
    O = Head(other); mid = lambda h: h.raw[h.f].mean(1); z = dict(np.load(path)); skin = np.nonzero(H.m == SKIN)[0]; new, old = mid(H), mid(O)
    for (side, line), (T, W) in O.T.items():
        d, k = cKDTree(new[skin]).query(old[T]); k = skin[k]
        if d.max() > .01*O.unit: sys.exit(f'{side} {line}: the skin in the two files is not the same, {d.max()/O.unit:.2f} mm apart')
        w = np.array([[wi[np.linalg.norm(O.raw[O.f[t]]-x, axis=1).argmin()] for x in H.raw[H.f[j]]] for t, j, wi in zip(T, k, W)]); z[f'{side}_{line}_T'], z[f'{side}_{line}_W'] = k, w
    np.savez(path, **z); print('lid lines taken from', other)


if __name__ == '__main__':
    if len(sys.argv) < 3: sys.exit(__doc__)
    H = Head(sys.argv[1], strict=False)
    if len(sys.argv) > 3: carry(H, sys.argv[1], sys.argv[3]) if sys.argv[3].endswith('.npz') else trace(H, sys.argv[1], json.load(open(sys.argv[3], encoding='utf8'))); H = Head(sys.argv[1], strict=False)
    draw_lines(H, sys.argv[2])
    if H.trouble: sys.exit(f'{H.trouble}\nTrace the missing lines by hand on {sys.argv[2]}, see the top of head.py')
    np.savez(sys.argv[1], **{**np.load(sys.argv[1]), 'unit': H.unit, 'eyes': np.array([np.mean(H.corners(s), 0) for s in SIDES])*H.unit+[H.mid, 0, 0]})      # for finer_lids.py
    ball, wet = H.balls(); lash = H.f[H.m == LASH]; t = H.f[H.m == SKIN]; near = [np.linalg.norm(H.V[t].mean(1)-np.mean(H.corners(s), 0), axis=1) < 15 for s in SIDES]; edge = np.median(np.linalg.norm(H.V[t]-H.V[t[:, [1, 2, 0]]], axis=-1)[near[0] | near[1]])
    print('one millimetre here =', f'{H.unit:.4g}', 'units of the scene; eye width', ', '.join(f'{s} {H.width(s):.1f} mm' for s in SIDES))
    print('eyeball points', int(ball.sum()), '| wet strip points', int(wet.sum()), '| lash points', len(np.unique(lash)), '| brow points', len(np.unique(H.f[H.m == BROW])), f'| edges at the lids {edge:.1f} mm')
    for s in SIDES:
        W = H.one(H.V); w, y, h = np.ptp(W[ball & (np.sign(W[:, 0]) == np.sign(H.corners(s)[0][0]))], axis=0); print(f'{s} eyeball: {w:.1f} mm wide, {y:.1f} deep, {h:.1f} high', '| NOT ROUND: the lids have to roll over it. Make it round first.' if max(w/h, h/w) > 1.15 else '')
    if edge > 1.2: print('COARSE: with edges this long the shut lid gets folds. Run finer_lids.py first, then start again with the new scene.')
    print('upper border red, lower border green, fold blue, corners pink:', sys.argv[2])
