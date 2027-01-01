"""make_blink.py : a natural blink for the open face it is given.

    python make_blink.py <head.npz> <blink.npz>

Writes, for every point of head.npz and in the units of the scene:
    eyeBlinkRight, eyeBlinkLeft            the way from open to shut
    eyeBlinkRightHalf, eyeBlinkLeftHalf    keeps the lid on the round of the eyeball on that way
    position(c) = open + c*eyeBlink + 4*c*(1-c)*eyeBlinkHalf          c = 0 open ... 1 shut
Run it again whenever the open face changes.

Idea: the upper lid does the travel and rolls over the eyeball, the lower lid only slides toward the nose.
    1 the borders of the lids become rows of real mesh points
    2 the closing line lies on the slanted top of the lower lid, as one clean bow
    3 a smooth closed skin is stretched between that line and the skin that stays still, over the eyeball
    4 the row of the upper border is put on the line, the lid skin is spread evenly behind it
    5 inner side, wet strip and eyeball step back, so that nothing of them shows
    6 half way, every point stays on its arc round the eyeball
    7 every lash keeps its shape: the lower ones ride on their skin, the upper ones turn down with the edge
"""
import sys
from types import SimpleNamespace
from head import *
from scipy.interpolate import splprep, splev
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# ---- what may be tuned. Millimetres of an adult eye, degrees, or shares of the lid from the inner corner (0) to the outer one (1).
RISE, NASAL, OUTER, INNER = .25, 1.2, .9, .15   # lower lid: up; toward the nose in its middle, at the outer corner, at the inner corner
ALONG = .12         # the direction of that slide is read over this share of the border to each side: the last half millimetre at a corner turns by 50 degrees at the smallest touch-up
BACK = .8           # the eyeball steps back (0.79 measured by MRI, Kirchner 2022)
THICK = 1.45        # skin of the shut lid in front of the eyeball; an open lid that stands farther off keeps its own distance
STIFF = .06         # the plate inside the lid is stiff: it follows the eyeball averaged over about 14 degrees, not each small bump
STEEP = 1.          # steepest end of the closing line at the outer corner (1 = 45 degrees)
OVER = .1           # the upper edge overlaps the lower lid by this much, so no gap opens between two mesh points
CRUSH = 90.         # skin that is folded by more than this many degrees on the way down is ironed out
HOLLOW = 0.         # the shut skin between brow bone and eyeball sinks in by up to this much. Look at the side view: a real shut lid keeps a soft valley there. 1.5 to 2 if it looks swollen
EDGE, TUCK = .5, .2                             # rounding of the upper edge; how far the open lid border turns under when the lid rolls down
LASH_AT = .1, .4, .65, .95                      # places along the lid where the next two lines hold
LASH_RISE = -30, -31, -29, -8                   # shut upper lashes from root to tip: degrees above level
LASH_SIDE = -38, -14, 22, 62                    # ... degrees sideways, + is away from the nose
LASH_DOWN, LASH_TOP = 6, -4                     # a closing lid never lifts a lash: the row ends this many degrees lower than it stands open, and no lash higher than -4
BOX, GRID = (-14., 46., -18., 24.), .25         # window around one eye (across, up) and its grid step


# ---------------------------------------------------------------- small tools
def curve(P, n=161, tol=.10, ends=None):
    """Smooth line through noisy samples, n evenly spaced points."""
    w = np.ones(len(P))
    if ends is not None: P = np.r_[ends[:1], P, ends[1:]]; w = np.r_[60, w, 60]
    k = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > .05] & (np.linalg.norm(P-P[-1], axis=1) > .05); k[-1] = True; P, w = P[k], w[k]
    q = np.array(splev(np.linspace(0, 1, 1500), splprep(P.T, w=w/tol, s=len(P))[0])).T; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, d[-1], n), d, q[:, i]) for i in range(q.shape[1])], 1)


def nearest(line, P):
    """Nearest place on a line: share of its length, foot point, distance."""
    a, b = line[:-1], line[1:]; d = b-a; t = np.clip(((P[:, None]-a)*d).sum(-1)/np.maximum((d*d).sum(-1), 1e-12), 0, 1)
    f = a+t[..., None]*d; r = np.linalg.norm(P[:, None]-f, axis=-1); i = r.argmin(1); j = np.arange(len(P)); return (i+t[j, i])/len(a), f[j, i], r[j, i]


at = lambda A, s: np.stack([np.interp(s, np.linspace(0, 1, len(A)), A[:, i]) for i in range(A.shape[1])], 1)           # value of a line at a share of its length
fill_holes = lambda M: M[tuple(distance_transform_edt(~np.isfinite(M), return_distances=False, return_indices=True))]


def around(f, v, u, s):
    """Directions v at the shares f of the lid, summed around every share u. The window widens where a coarse mesh has no points."""
    out = np.zeros((len(u), 3))
    for s in (s, 2*s, 4*s, 25*s): k = np.exp(-((f-u[:, None])/s)**2/2); todo = ~out.any(1) & (k.sum(1) > .01); out[todo] = (k@v)[todo]
    return unit(out)


def heightmap(P, f):
    """How far the triangles f stand out, seen from the front of the eye. P = across, front, up."""
    x0, x1, y0, y1 = BOX; Z, I, _ = fill(np.c_[(P[:, 0]-x0)/GRID+.5, (P[:, 2]-y0)/GRID+.5, -P[:, 1]], f, int((x1-x0)/GRID)+1, int((y1-y0)/GRID)+1)
    return np.where(I >= 0, -Z, np.nan).astype('f8')


def look(M, p, q):
    """Height map at the places (p across, q up)."""
    if not len(p): return np.zeros(0)
    x, y = (((v-o)/GRID).astype('f4').reshape(-1, 1) for v, o in ((p, BOX[0]), (q, BOX[2]))); return cv2.remap(M.astype('f4'), x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel().astype('f8')


def frames(line, out):
    """Directions along the lid, out of the lid, across it, for every point of the line."""
    t = unit(np.gradient(line, axis=0)); n = unit(out-(out*t).sum(1, keepdims=True)*t); return np.stack([t, n, np.cross(t, n)], 2)


def laplace(P, f, n):
    """Cotangent Laplace matrix: solving it spreads skin evenly, whatever its mesh looks like."""
    a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]; area = np.maximum(np.linalg.norm(np.cross(b-a, c-a), axis=1), 1e-6); I, J, V = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = P[f[:, i]]-P[f[:, k]], P[f[:, j]]-P[f[:, k]]; c = np.clip((u*v).sum(1)/area, .02, 8); I += [f[:, i], f[:, j]]; J += [f[:, j], f[:, i]]; V += [c, c]
    A = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr(); return sp.diags(np.asarray(A.sum(1)).ravel())-A


def stretch(H, free, line, ball, may, hug):
    """The smoothest height map: fixed where not free, passing the closing line, pushed out wherever the eyeball would cut in (may), held against it where hug > 0."""
    ny, nx = H.shape; n = ny*nx; use = np.isfinite(H) | free; ix = np.arange(n).reshape(ny, nx); rows = []; u, f = use.ravel(), free.ravel()
    for dy, dx in ((0, 1), (1, 0)):             # bending along each axis
        a, b, d = ix[dy:ny-dy or None, dx:nx-dx or None], ix[:ny-2*dy, :nx-2*dx], ix[2*dy:, 2*dx:]; k = u[a] & u[b] & u[d] & (f[a] | f[b] | f[d]); a, b, d = a[k], b[k], d[k]; m = len(a)
        rows.append(sp.csr_matrix((np.r_[np.full(m, -2.), np.ones(2*m)], (np.tile(np.arange(m), 3), np.r_[a, b, d])), shape=(m, n)))
    a, b, c, d = ix[:-1, :-1].ravel(), ix[:-1, 1:].ravel(), ix[1:, :-1].ravel(), ix[1:, 1:].ravel(); k = u[a] & u[b] & u[c] & u[d] & (f[a] | f[b] | f[c] | f[d]); a, b, c, d = a[k], b[k], c[k], d[k]; m = len(a)
    rows.append(sp.csr_matrix((np.r_[np.ones(2*m), -np.ones(2*m)]*2**.5, (np.tile(np.arange(m), 4), np.r_[a, d, b, c])), shape=(m, n))); D = sp.vstack(rows).tocsr()        # twist
    px, py = (line[:, 0]-BOX[0])/GRID, (line[:, 2]-BOX[2])/GRID; i, j = np.floor(px).astype(int), np.floor(py).astype(int); tx, ty = px-i, py-j; m = len(px)
    B = sp.csr_matrix((np.r_[(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty], (np.tile(np.arange(m), 4), np.r_[ix[j, i], ix[j, i+1], ix[j+1, i], ix[j+1, i+1]])), shape=(m, n))    # the line, read off the grid
    A = (D.T@D+B.T@B*3.).tocsr(); F = np.nonzero(f)[0]; X = np.nonzero(~f & np.isfinite(H).ravel())[0]; h = H.ravel().copy(); rhs = (B.T@(line[:, 1]*3.))[F]-A[F][:, X]@h[X]; A = A[F][:, F]
    b = ball.ravel()[F]; ok = np.isfinite(b); b = np.where(ok, b, 0); hug = hug.ravel()[F]*ok; may = may.ravel()[F] & ok; push = np.zeros(len(F), bool)
    for _ in range(25):                         # contact with the eyeball: solve, see where it cuts in, push there, solve again
        k = hug+push*.5; h[F] = spsolve((A+sp.diags(k)).tocsc(), rhs+k*b); new = may & (h[F] < np.where(push, b, b-.01))
        if (new != push).sum() < 3: break
        push = new
    return h.reshape(ny, nx)


def prepare(F):
    """Everything both eyes share. Doubled points of a seam count as one joined point."""
    g, n = F.g, F.n; j = g[F.f[F.m == SKIN]]; j = j[(j[:, 0] != j[:, 1]) & (j[:, 1] != j[:, 2]) & (j[:, 2] != j[:, 0])]; skin = np.zeros(n, bool); skin[j] = True
    ball, wet = F.balls(); lash = F.f[F.m == LASH]; edges = np.unique(np.sort(np.r_[j[:, [0, 1]], j[:, [1, 2]], j[:, [2, 0]]], 1), axis=0)
    return SimpleNamespace(F=F, W=F.one(F.V), n=n, skin=skin, fs=j, edges=edges, real=F.real(edges), fe=g[F.f[np.isin(F.m, (EYE, WET))]],
                           ball=ball, wet=wet, lash=np.unique(lash), lash_id=comps(lash, len(F.V)) if len(lash) else np.zeros(len(F.V), int), brow=np.unique(g[F.f[F.m == BROW]]))


# ---------------------------------------------------------------- one eye
class Eye:
    """w, X, M = open, shut and half-way place of every joined point in the frame of this eye: across (inner corner 0, toward the outer one), front, up."""

    def __init__(self, G, side):
        self.G, self.side = G, side; up, low, fold = (G.F.lines[side, l][::-1 if side == 'Right' else 1] for l in LINES)      # from the inner to the outer corner
        self.I = (up[0]+low[0])/2; O = (up[-1]+low[-1])/2; e1 = unit((O-self.I)*[1, 1, 0]); e2 = np.cross(e1, [0, 0, 1.]); e2 *= np.sign(-e2[1]); self.R = np.stack([e1, e2, [0, 0, 1.]])
        self.w = self.loc(G.W); self.O = self.loc(O[None])[0]; ends = self.ends = np.stack([0*self.O, self.O]); self.U, self.L, self.C = curve(self.loc(up), ends=ends), curve(self.loc(low), ends=ends), curve(self.loc(fold), tol=.25)
        self.u = np.linspace(0, 1, len(self.U)); self.bell = np.sin(np.pi*self.u); self.mine = np.sign(G.W[:, 0]) == np.sign(self.I[0]); self.fade = ss(np.minimum(self.u, 1-self.u), 0, .08)
        self.ball, self.wet = np.nonzero(G.ball & self.mine)[0], np.nonzero(G.wet & self.mine)[0]; self.centre = self.w[self.ball].mean(0)
        P = self.w[self.ball]; s = np.linalg.lstsq(np.c_[2*P, np.ones(len(P))], (P*P).sum(1), rcond=None)[0]; r = np.sqrt(s[3]+s[:3]@s[:3])
        if np.linalg.norm(s[:3]-self.centre) > .3*r: self.centre = s[:3]                                                       # only the front of the eyeball was modelled: take the middle of the ball it belongs to
        self.borders(); self.closing_line(); self.closed_skin(); self.edge_turn(); self.shut_skin(); self.iron(); self.inside(); self.half_way(); self.lashes()

    loc = lambda self, P: (P-self.I)@self.R.T

    # ---- 1
    def chain(self, line, a, b):
        """Mesh points that follow a line from point a to point b."""
        G, w = self.G, self.w; d = np.full(G.n, 99.); d[self.a] = nearest(line, w[self.a])[2]
        for reach in (1.8, 2.7, 4., 6.):
            k = (d[G.edges] < reach).all(1); e = G.edges[k]; c = np.linalg.norm(w[e[:, 0]]-w[e[:, 1]], axis=1)*(.01+(d[e]**2).mean(1)+4*~G.real[k])
            back = dijkstra(sp.coo_matrix((c, (e[:, 0], e[:, 1])), shape=(G.n, G.n)).tocsr(), directed=False, indices=a, return_predecessors=True)[1]
            if back[b] >= 0: break
        else: sys.exit(f'{self.side}: the skin around the eye is not one connected mesh along the lid border; join its doubled points first')
        q = [b]
        while q[-1] != a: q.append(back[q[-1]])
        return np.array(q[::-1])

    def borders(self):
        G, w, u, U, L = self.G, self.w, self.u, self.U, self.L
        a = self.a = np.nonzero(G.skin & self.mine & (w[:, 0] > -13) & (w[:, 0] < 45) & (w[:, 2] > -17) & (w[:, 2] < 23) & (w[:, 1] > -22))[0]; wa = w[a]      # skin around this eye
        f0, foot, d = nearest(U, wa); n = unit(np.gradient(U[:, [0, 2]], axis=0)); n = np.stack([-n[:, 1], 0*u+1, n[:, 0]], 1); k = (d > .3) & (d < 1.6) & (((wa-foot)*at(n, f0)).sum(1) > 0)
        away = around(f0[k], wa[k]-foot[k], u, .04); tuck = U+away*(TUCK*ss(np.minimum(u, 1-u), 0, .06))[:, None]           # the row that becomes the edge starts a touch above the open border
        ca, cb = (a[np.linalg.norm(wa-x, axis=1).argmin()] for x in (U[0], U[-1])); self.pU, self.pL = self.chain(tuck, ca, cb), self.chain(L, ca, cb); loop = self.loop = np.r_[self.pU, self.pL]
        cut = np.isin(G.edges, loop); e = G.edges[~cut.any(1)]; lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(G.n, G.n)), directed=False)[1]       # without the two rows the skin falls apart ...
        touch = np.unique(lab[np.setdiff1d(G.edges[cut.any(1)], loop)]); size = np.bincount(lab[G.skin], minlength=lab.max()+1); self.out = lab == touch[size[touch].argmax()]; self.out[loop] = True   # ... the big part is the outer side, the rest is the inner side of the lids
        fr = np.maximum.accumulate(nearest(U, w[self.pU])[0]); fr[0], fr[-1] = 0, 1; self.fr = fr       # share of the lid of every point of the upper row
        f0, _, self.dU = nearest(w[self.pU], wa); self.fU = np.interp(f0*(len(fr)-1), np.arange(len(fr)), fr); self.fL, self.footL, self.dL = nearest(L, wa)

    # ---- 2
    def closing_line(self):
        w, u, L, U, bell = self.w, self.u, self.L, self.U, self.bell; wa, o, fL, foot = w[self.a], self.out[self.a], self.fL, self.footL
        slide = np.interp(u, [0, .25, .5, .75, 1], [INNER, .8*NASAL, NASAL, 1.05*NASAL, OUTER]); dl = -unit(at(L, np.minimum(u+ALONG, 1))-at(L, np.maximum(u-ALONG, 0)))*slide[:, None]; dl[:, 2] += RISE*bell**.8-.25*ss(u, .85, 1)
        front = (wa-foot)@[0, .89, .45]; k = o & (self.dL < 3) & (wa[:, 2] < foot[:, 2]+.1); q, top = [], []            # slanted top of the lower lid: from its back edge to its front edge
        for x in np.arange(.07, .95, .02):
            j = np.nonzero(k & (np.abs(fL-x) < .025))[0]
            if len(j): j = j[front[j].argmax()]; q.append(x); top.append(wa[j]-foot[j])
        bevel = np.stack([np.polyval(np.polyfit(q, np.array(top)[:, i], 3), u) for i in range(3)], 1) if len(q) > 8 else np.zeros((len(u), 3)); bevel[:, 0] = 0; bevel *= (ss(u, 0, .12)*ss(1-u, 0, .12))[:, None]; T0 = L+dl+.5*bevel
        b0, b1 = u*(1-u), u*u*(1-u); B = np.stack([b0, b1], 1); E = T0[-1]-T0[0]; ln = T0[0]+E*u[:, None]; c = np.linalg.lstsq(B, T0-ln, rcond=None)[0]; limit = E[2]-STEEP*(E[0]-c[:, 0].sum())
        if c[:, 2].sum() < limit: c[0, 2] = (b0-b1)@(T0[:, 2]-ln[:, 2]-limit*b1)/((b0-b1)@(b0-b1)); c[1, 2] = limit-c[0, 2]      # never steeper than STEEP at the outer corner, however the open lid drops there
        T1 = ln+B@c; self.dl = dl+(T1-T0); T0 = self.T0 = curve(T1, tol=.02)                                                    # one clean bow; the lower lid gives way by the small rest
        p = .5*T0[:, 0]+.5*(U[:, 0]*T0[-1, 0]/U[-1, 0]-.5*bell); p = np.maximum.accumulate(np.clip(p, .25*u*T0[-1, 0], T0[-1, 0])); self.T = np.stack([np.interp(p, T0[:, 0], T0[:, i]) for i in range(3)], 1)       # T(share) = where that place of the upper border lands
        self.X = w.copy(); self.X[self.a] += self.give(wa)*(1-ss(self.dL, .6, 11.))[:, None]                                    # skin that is not upper lid goes with the lower lid, down to nothing after 11 mm

    line = lambda self, p: np.interp(p, self.T0[:, 0], self.T0[:, 2])           # height of the closing line

    def give(self, P):
        """Movement of the lower border near a place: an average, so it stays smooth where the open border has a corner."""
        k = 1/(((P[:, None]-self.L)**2).sum(-1)+.05)**2; return k@self.dl/k.sum(1, keepdims=True)

    # ---- 3
    def radius(self, d, s=.015):
        """Size of the eyeball in any direction, averaged over about 7 degrees."""
        b = self.w[self.ball]-self.centre; k = np.exp((d@unit(b).T-1)/s); return k@np.linalg.norm(b, axis=1)/k.sum(1)

    def beside(self, p, line):
        """Lower limit of the upper lid beside the corners: just above the small fold that runs on from the outer corner, then down into smooth skin."""
        d = p-line[-1, 0]; return np.interp(p, [-14., 0], [2.5, 0.])*(p < 0)+np.where(d > 0, line[-1, 2]+.75*np.minimum(d, 2.2)-.6*np.maximum(d-2.2, 0), 0)

    def closed_skin(self):
        G, w, u, T0, T = self.G, self.w, self.u, self.T0, self.T; br = G.brow[self.mine[G.brow]]; pb = np.arange(-14, 46.1, 1)
        qb = np.array([np.percentile(w[br[np.abs(w[br, 0]-x) < 1.5], 2], 1) if (np.abs(w[br, 0]-x) < 1.5).sum() > 5 else 99 for x in pb]); qb = np.convolve(np.pad(np.minimum(qb, 30), 2, mode='edge'), np.ones(5)/5, 'valid')
        self.brow = lambda p: np.interp(p, pb, qb)-.5                           # brow hairs stay still: the free skin ends below them
        yy, xx = np.mgrid[BOX[2]:BOX[3]+1e-6:GRID, BOX[0]:BOX[1]+1e-6:GRID]; im = np.zeros(xx.shape, 'u1'); cv2.fillPoly(im, [np.round((np.r_[self.C[:, [0, 2]], T0[::-1][:, [0, 2]]]-[BOX[0], BOX[2]])/GRID).astype('i4')], 1)
        self.far = cv2.distanceTransform(1-im, cv2.DIST_L2, 5)*GRID             # distance from the lid between closing line and fold
        end = T0[-1, 0]; inside = (xx > 0) & (xx < end); base = np.where((xx >= 0) & (xx <= end), self.line(xx), self.beside(xx, T0)); free = (yy > base) & (yy < self.brow(xx)) & (self.far < 4.2)
        fv = G.fs[self.out[G.fs].all(1) & self.mine[G.fs].all(1)]; fv = self.fv = fv[(np.abs(w[fv, 0]-15) < 34).all(1) & (np.abs(w[fv, 2]-3) < 24).all(1)]; H = heightmap(self.X, fv); H[(yy < base) & inside] = np.nan; H[free] = np.nan
        plate = free | ((yy > base-1.6) & (yy <= base) & (xx > .6) & (xx < end-.6)); c = self.centre; d = unit(w[self.ball]-c); lid = w.copy(); lid[self.ball] = c+d*(self.radius(d, STIFF)+THICK)[:, None]-[0, BACK, 0]
        ball = heightmap(lid, G.fe[np.isin(G.fe, self.ball).all(1)]); above = yy-base
        off = lambda P: np.linalg.norm(P-c, axis=1)-self.radius(P-c, STIFF)-THICK; more = max(np.median(off(self.U[48:113])), 0); low = np.interp(xx, T[:, 0], np.clip(off(T+[0, EDGE, 0]), 0, more))
        ball += low+(more*ss(xx, 0, .35*end)*(1-ss(xx, .65*end, end))-low)*ss(above, 0, 6)       # a lid that stands off its eyeball keeps that distance in the middle, down to the closing line
        hug = .05*ss(above, 2., 4.5)*(1-ss(above, 6.5, 11.))*ss(xx, 3.5, 8)*(1-ss(xx, end-7, end-2.5))
        self.S = fill_holes(stretch(H, plate, T+np.array([0, EDGE, 0])*self.fade[:, None], ball, above > .4, hug)); self.S = self.hollow(self.S, ball, xx, yy, end); self.sf = lambda p, q: look(self.S, p, q)

    def hollow(self, S, ball, xx, yy, end):
        """The valley under the brow: deepest 8 mm above the middle of the eyeball, nothing at the corners, and never into the ball."""
        v = yy-self.centre[2]-8.; sink = HOLLOW*np.exp(-(v/np.where(v < 0, 3.2, 3.4))**2)*ss(xx, .1*end, .35*end)*(1-ss(xx, .8*end, 1.2*end))*ss(self.brow(xx)-yy, 0, 2)*ss(4.2-self.far, 0, 2)
        return np.where(np.isfinite(ball), np.maximum(S-sink, np.minimum(S, ball)), S-sink)

    # ---- 4
    def edge_turn(self):
        """How the lid turns on its way: frame of the border open and shut, smoothed along the lid."""
        G, w, u, U, L, T = self.G, self.w, self.u, self.U, self.L, self.T; fs = G.fs; wa = w[self.a]; n = len(u); gq, gp = np.gradient(self.S, GRID)
        mid = np.interp(wa[:, 0], U[:, 0], (U[:, 2]+np.interp(U[:, 0], L[:, 0], L[:, 2]))/2); self.upper = wa[:, 2] > np.where((wa[:, 0] >= 0) & (wa[:, 0] <= self.O[0]), mid, self.beside(wa[:, 0], self.ends))
        band = self.out[self.a] & self.upper & (self.dU > .8) & (self.dU < 3); fn = np.cross(w[fs[:, 1]]-w[fs[:, 0]], w[fs[:, 2]]-w[fs[:, 0]]); vn = np.zeros((G.n, 3))
        for i in range(3): np.add.at(vn, fs[:, i], fn)
        vn = unit(vn); vn *= np.sign(vn[self.a[band], 1].mean()); no = around(self.fU[band], vn[self.a[band]], u, .045)
        k = np.exp(-((u[:, None]-u)/.03)**2/2); x, y = T[:, 0], T[:, 2]+1.9; nc = k@unit(np.stack([-look(gp, x, y), np.ones(n), -look(gq, x, y)], 1)); Fo, Fc = frames(U, no), frames(T, unit(nc))
        rv = Rotation.from_matrix(np.einsum('nij,nkj->nik', Fc, Fo)).as_rotvec(); rv = (k@rv)/k.sum(1, keepdims=True)*ss(np.minimum(u, 1-u), 0, .09)[:, None]
        self.rolled = at(T, self.fU)+Rotation.from_rotvec(at(rv, self.fU)).apply(wa-at(U, self.fU))                              # what simply turns with the lid
        t = unit(np.gradient(T[:, [0, 2]], axis=0)); self.across, self.nb = np.stack([-t[:, 1], t[:, 0]], 1), unit(nc*[1, 1, 0])

    def edge(self, f, t):
        """Rounded edge of the shut lid. t = way along the skin from the border row: + up the outside, - into the margin, which runs back and up along the lower lid."""
        T, fade = self.T, self.fade; r = np.maximum(EDGE*np.interp(f, self.u, fade), .06); th = np.clip(t/r, -np.pi/4, np.pi/2); more = t-r*th
        hi = r*(1-np.cos(th))+np.where(more > 0, more, -.707*more); back = r*(1-np.sin(th))+np.where(more < 0, -.707*more, 0); pq = at(T, f)[:, [0, 2]]+at(self.across, f)*hi[:, None]
        Q = np.stack([pq[:, 0], self.sf(pq[:, 0], pq[:, 1]), pq[:, 1]], 1)-unit(at(self.nb, f))*back[:, None]; Q[:, 2] += self.line(Q[:, 0])-self.line(pq[:, 0])-OVER*np.interp(f, self.u, fade); return Q      # stepping back must not lift it off the sloping line

    def shut_skin(self):
        """The strip along the border goes on the rounded edge, the rest is spread evenly over the closed surface between that strip and the still skin."""
        G, w, X, a, o = self.G, self.w, self.X, self.a, self.out[self.a]; wa = w[a]; fs = G.fs; lid = o & self.upper & (wa[:, 2] < self.brow(wa[:, 0])) & (look(self.far, wa[:, 0], wa[:, 2]) < 4.2)
        free = np.zeros(G.n, bool); free[a[lid]] = True; k = (self.dU < 1.2*ss(1-self.fU, .01, .1)) & (self.fU > .004) & (self.fU < .996) & o & self.upper; free[a[k]] = False; free[self.loop] = False
        X[a[k]] = self.edge(self.fU[k], self.dU[k]); X[self.pU[1:-1]] = self.edge(self.fr[1:-1], 0*self.fr[1:-1])
        t = fs[free[fs].any(1) & self.out[fs].all(1)]; A = laplace(w, t, G.n); F = np.nonzero(free)[0]; K = np.setdiff1d(np.unique(t), F); phi = X[:, [0, 2]].copy(); phi[F] = spsolve(A[F][:, F].tocsc(), -(A[F][:, K]@phi[K]))
        X[F] = np.stack([phi[F, 0], self.sf(phi[F, 0], phi[F, 1]), phi[F, 1]], 1)

    def creases(self, X):
        """By how many degrees more than on the open eye two neighbour triangles are folded, at a little distance from the lid edge, and the four points of the two."""
        w, fs = self.w, self.G.fs; t = fs[self.out[fs].all(1) & self.mine[fs].all(1)]; e, i, n = np.unique(np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0, return_inverse=True, return_counts=True); o = i.ravel().argsort(kind='stable')//3
        s = (n.cumsum()-n)[n == 2]; e = e[n == 2]; a, b = t[o[s]], t[o[s+1]]; normal = lambda P, t: unit(np.cross(P[t[:, 1]]-P[t[:, 0]], P[t[:, 2]]-P[t[:, 0]])); fold = lambda P: np.degrees(np.arccos(np.clip((normal(P, a)*normal(P, b)).sum(1), -1, 1)))
        k = (np.linalg.norm(X[e]-w[e], axis=-1) > .1).any(1) & (np.linalg.norm(X[e[:, 0]]-X[e[:, 1]], axis=1) > .15); k[k] = nearest(X[self.pU], X[e[k]].mean(1))[2] > 1.5; return (fold(X)-fold(w))[k], np.c_[a, b][k]

    def iron(self):
        """Where the skin got crushed, the points there and their neighbours are made to move alike. A good mesh needs none of it."""
        G, w, X = self.G, self.w, self.X; e = G.edges[self.out[G.edges].all(1)]; A = sp.coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(G.n, G.n)).tocsr(); hold = np.zeros(G.n, bool); hold[self.loop] = True
        for _ in range(60):
            new, four = self.creases(X)
            if new.max() <= CRUSH: break
            p = np.zeros(G.n); p[four[new > CRUSH]] = 1; p = np.nonzero((A@p+p > 0) & ~hold)[0]; X[p] = w[p]+(A[p]@(X-w))/A[p].sum(1)

    # ---- 5
    def behind(self, v, gap):
        """How far the points v have to step back so that they do not show through the closed skin above the line."""
        T0, T = self.T0, self.T; p, q = self.X[v, 0], self.X[v, 2]; hi = (p > T0[0, 0]) & (p < T0[-1, 0]) & (q > self.line(p)-.15)
        return np.where(hi, np.maximum(self.X[v, 1]-self.sf(p, q)+gap*np.interp(p, T[:, 0], self.fade)+.06, 0), 0)

    def inside(self):
        """Upper margin on the rounded edge, deeper parts turn with the lid, the lower half goes with the lower lid."""
        w, X, a, o, dL, dU, wet = self.w, self.X, self.a, self.out[self.a], self.dL, self.dU, self.wet; i = ~o; wa = w[a]; h = ss(dL[i]/(dL[i]+dU[i]+1e-9), .25, .75)[:, None]; k = (1-ss(dU[i], 1., 2.5))[:, None]
        X[a[i]] = (self.edge(self.fU[i], -dU[i])*k+self.rolled[i]*(1-k))*h+(wa[i]+self.give(wa[i]))*(1-h); X[self.ball] = w[self.ball]-[0, BACK, 0]
        for v, gap in ((a[i], .35), (a[o & ~self.upper & (dL < 2.5)], .25)): v = np.setdiff1d(v, self.loop); X[v, 1] -= self.behind(v, gap)
        X[self.pL[1:-1], 1] -= self.behind(self.pL[1:-1], .25)
        if len(wet): f = nearest(self.L, w[wet])[0]; X[wet] = w[wet]+self.give(w[wet]); b = self.behind(wet, EDGE+.1); K = np.abs(f[:, None]-f) < .03; b = np.array([b[k].max() for k in K]); X[wet, 1] -= np.array([b[k].mean() for k in K])      # the wet strip steps back as a whole

    # ---- 6
    def half_way(self):
        """Every skin point stays on its arc round the eyeball, at the mean of its two distances from it."""
        w, X, a, c = self.w, self.X, self.a, self.centre; M = self.M = (w+X)/2; m = a[np.linalg.norm(X[a]-w[a], axis=1) > 1e-4]; v0, v1 = w[m]-c, X[m]-c+[0, BACK, 0]; l0, l1 = np.linalg.norm(v0, axis=1), np.linalg.norm(v1, axis=1)
        d0, d1 = v0/l0[:, None], v1/l1[:, None]; d = unit(d0+d1); M[m] = c-[0, BACK/2, 0]+d*(self.radius(d)+.5*(l0-self.radius(d0)+l1-self.radius(d1)))[:, None]

    # ---- 7
    def lash_list(self, P, ids):
        """One entry per lash: its points, upper or lower row, share of the lid, root, tip. A strip that carries many lashes is cut into slices of 1/25 of the lid."""
        rows = []
        for j in np.unique(ids):
            k = np.nonzero(ids == j)[0]; f = nearest(self.U, P[k])[0]; strip = np.ptp(f) > .15 and np.ptp(P[k, 0]) > .15*self.O[0]; bins = np.minimum((f*25).astype(int), 24) if strip else 0*f.astype(int)
            du, dl = (nearest(l, P[k])[2].min() for l in (self.U, self.L)); strip_up = du < dl
            for b in np.unique(bins):
                q = P[k[bins == b]]
                if len(q) < 3: continue
                if strip: d = nearest(self.U if strip_up else self.L, q)[2]; order = d.argsort(); m = max(len(q)//10, 1); ends = order[:m], order[-m:]; A, B = (q[e].mean(0) for e in ends); upper = strip_up
                else:                   # the two ends of the lash along its own length; the one closer to a lid border is the root
                    x = (q-q.mean(0))@np.linalg.svd(q-q.mean(0), full_matrices=False)[2][0]; ends = np.nonzero(x <= x.min()+.03*np.ptp(x))[0], np.nonzero(x >= x.max()-.03*np.ptp(x))[0]; A, B = (q[e].mean(0) for e in ends); d = [[nearest(l, e[None])[2][0] for l in (self.U, self.L)] for e in (A, B)]
                    if min(d[1]) < min(d[0]): A, B, d, ends = B, A, d[::-1], ends[::-1]
                    upper = d[0][0] < d[0][1] if abs(d[0][0]-d[0][1]) > .6 else B[2] > A[2]      # at a corner both borders are equally near: the tip decides
                rows.append(SimpleNamespace(k=k[bins == b], upper=bool(upper), root=A, tip=B, ends=ends, strip=j if strip else -1, turn=Rotation.identity(), pts=q))
        for r in rows: f, _, off = nearest(self.U if r.upper else self.L, r.root[None]); r.f, r.off = f[0], off[0]; far = np.linalg.norm(r.pts-r.root, axis=1); r.loose = r.pts[far > min(.7, .5*far.max())]-r.root      # its part that stands free
        return rows

    def lashes(self):
        """Every lash is stiff. A lower one rides on its spot of skin; an upper one sits on the front lower edge, turns down with it, and the row fans out, just clear of the skin below."""
        G, w, X, M, U, L = self.G, self.w, self.X, self.M, self.U, self.L; self.rows, self.lift, self.gap = [], np.zeros(0), np.zeros(0); self.lv = G.lash[np.sign(G.F.V[G.lash, 0]) == np.sign(self.I[0])] if len(G.lash) else G.lash
        P = self.P = self.loc(G.F.V[self.lv]); self.Y, self.Yh = P.copy(), P.copy()
        if not len(P): return
        rows = self.rows = self.lash_list(P, G.lash_id[self.lv]); nf = G.fs[self.mine[G.fs].all(1)]; nf = nf[(np.abs(w[nf].mean(1)-[15, -4, 0]) < [21, 16, 14]).all(1)]; nf = nf[(nearest(U, w[nf].mean(1))[2] < 4) | (nearest(L, w[nf].mean(1))[2] < 4)]; tree = cKDTree(w[nf].mean(1))
        for r in rows:                      # the spot of skin a lash grows from
            best = (9e9,)
            for t in nf[tree.query(r.root, min(20, len(nf)))[1]]:
                A, B, D = w[t]; E = np.stack([B-A, D-A], 1); x = np.clip(np.linalg.lstsq(E, r.root-A, rcond=None)[0], 0, 1); x /= max(1, x.sum()); y = np.linalg.norm(A+E@x-r.root); best = min(best, (y, tuple(t), (1-x.sum(), *x)), key=lambda z: z[0])
            ride = lambda Z: r.root+np.array(best[2])@(Z[list(best[1])]-w[list(best[1])]); r.full, r.half = ride(X), ride(M)
        Hx, Hm = fill_holes(heightmap(X, self.fv)), fill_holes(heightmap(M, self.fv)); ups = [r for r in rows if r.upper]
        if ups: self.upper_lashes(ups, Hx)
        clear = lambda r, z, H: z+[0, np.clip(.1-((z+r.loose)[:, 1]-look(H, (z+r.loose)[:, 0], (z+r.loose)[:, 2])).min(), 0, 1.2), 0]       # forward until the free part is 0.1 mm in front of the skin
        for r in rows:                      # a lower lash keeps its direction; its root stays under the closing line and its free part in front of the skin, shut and half way
            if r.upper: continue
            z = r.full.copy(); z[2] = min(z[2], self.line(z[0])-.4); z = clear(r, z, Hx); r.half = clear(r, r.half+(z-r.full)/2, Hm); r.full = z
        for r in rows: self.Y[r.k] = r.full+r.turn.apply(P[r.k]-r.root); self.Yh[r.k] = r.half+Rotation.from_rotvec(r.turn.as_rotvec()/2).apply(P[r.k]-r.root)
        for j in {r.strip for r in rows}-{-1}:      # a strip bends: each of its points is moved by the two slices next to it
            s = sorted((r for r in rows if r.strip == j), key=lambda r: r.f); f = np.array([r.f for r in s]); k = np.concatenate([r.k for r in s]); x = np.clip(np.interp(nearest(U if s[0].upper else L, P[k])[0], f, np.arange(len(f))), 0, len(f)-1); i = np.minimum(x.astype(int), max(len(f)-2, 0)); t = (x-i)[:, None]
            for Q, part in ((self.Y, lambda r, v: r.full+r.turn.apply(v-r.root)), (self.Yh, lambda r, v: r.half+Rotation.from_rotvec(r.turn.as_rotvec()/2).apply(v-r.root))):
                every = np.stack([part(r, P[k]) for r in s]); n = np.arange(len(k)); Q[k] = every[i, n]*(1-t)+every[np.minimum(i+1, len(f)-1), n]*t

    def upper_lashes(self, ups, Hx):
        f = np.array([r.f for r in ups]); K = np.exp(-((f[:, None]-f)/.06)**2/2); own = unit(np.array([r.tip-r.root for r in ups])); have = unit(K@own); rise, side = (np.interp(f, LASH_AT, v) for v in (LASH_RISE, LASH_SIDE))
        rise = np.radians(np.minimum(rise, np.degrees(np.arcsin(have[:, 2]))-LASH_DOWN)); side = np.radians(side+ss(f, .5, .8)*np.maximum(np.degrees(np.arctan2(have[:, 0], have[:, 1]))-side, 0))
        want = np.stack([np.cos(rise)*np.sin(side), np.cos(rise)*np.cos(side), np.sin(rise)], 1); x = np.cross(have, want); turn = Rotation.from_rotvec(unit(x)*np.arctan2(np.linalg.norm(x, axis=1), (have*want).sum(1))[:, None])
        hinge = unit(np.cross([0, 0, 1.], want)); turn = Rotation.from_rotvec(hinge*np.maximum(np.arcsin(turn.apply(own)[:, 2])-np.radians(LASH_TOP), 0)[:, None])*turn
        seat = self.edge(f, np.maximum([r.off for r in ups], .3))+[0, .02, 0]; seat[:, 1] += K@np.clip(look(Hx, seat[:, 0], seat[:, 2]-.7)-seat[:, 1]-.1, 0, .5)/K.sum(1)

        def lash(i, deg): q = Rotation.from_rotvec(-hinge[i]*np.radians(deg))*turn[i]; z = seat[i]+q.apply(ups[i].loose); return q, (z[:, 1]-look(Hx, z[:, 0], z[:, 2])).min()
        lift = np.array([next((x for x in range(0, 40, 2) if lash(i, x)[1] > .1), 40) for i in range(len(ups))]); lift = np.array([np.percentile(lift[np.abs(f-x) < .05], 80) for x in f]); self.lift = K@lift/K.sum(1)       # raised together with its neighbours until clear of the skin
        self.gap = np.zeros(len(ups))
        for i, r in enumerate(ups): r.turn, self.gap[i] = lash(i, self.lift[i]); r.half = r.half+(seat[i]-r.full)/2; r.full = seat[i]

    # ---- back to the head
    def offsets(self):
        """Full closure and half-way correction of every point of the head, millimetres."""
        G = self.G; d, h = ((x@self.R)[G.F.g] for x in (self.X-self.w, self.M-(self.w+self.X)/2)); d[G.lash] = h[G.lash] = 0; d[self.lv] = (self.Y-self.P)@self.R; h[self.lv] = (self.Yh-(self.P+self.Y)/2)@self.R; return d[:G.F.n0], h[:G.F.n0]


def blink(H, say=print):
    """Both eyes. Returns the offsets in millimetres and the two solved eyes (check.py reads their borders)."""
    G = prepare(Fine(H)); K, eyes = {}, {}
    for s in SIDES:
        e = eyes[s] = Eye(G, s); d, h = e.offsets(); K[KEY[s]], K[KEY[s]+'Half'] = d, h
        if not (np.isfinite(d).all() and np.isfinite(h).all()): sys.exit(f'{s}: the solution is not finite; look at the lid lines with head.py')
        n = f'{len(e.rows)} lashes, the upper ones raised by {e.lift.min():.0f} to {e.lift.max():.0f} degrees, at least {e.gap.min():.2f} mm clear' if len(e.lift) else f'{len(e.rows)} lashes'
        say(f'{KEY[s]} moves {int((np.abs(d) > 1e-3).any(1).sum())} points, most {np.linalg.norm(d, axis=1).max():.2f} mm; half-way shape up to {np.linalg.norm(h, axis=1).max():.2f} mm; {n}')
    return K, eyes


if __name__ == '__main__':
    if len(sys.argv) < 3: sys.exit(__doc__)
    H = Head(sys.argv[1]); K, _ = blink(H); np.savez(sys.argv[2], **{k: (v*H.unit).astype('f4') for k, v in K.items()})
