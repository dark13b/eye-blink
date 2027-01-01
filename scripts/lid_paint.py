"""lid_paint.py : a second colour map of the skin, for the shut lid.

    python lid_paint.py <head.npz> <blink.npz> <skin.png> <skin_shut.png> [match]

match  how far the shut lid takes the colour of the skin around it: 0 keeps its own from the open map, 1 takes all, .8 if not given.
       Give 0 for lids with make-up: it has to stay when they shut.

The skin of the fold is squeezed to a thin dark line while the eye is open and spread out when it is shut, and the painted line at the lash roots
opens out into a dark blot when the lid rolls down. One map cannot suit both. Fade with the closure c: colour = lerp(open map, shut map, c), in linear light.
Give it the finished open map. Never use the result for the open eye (the shadow of the fold is gone in it) and paint no lash line on it, it has a thin one of its own.
Needed only when the skin has a painted or photographed map. One plain colour looks the same open and shut.
The lids must lie on the map in large pieces. On a map that cuts them into dozens of scraps it stops: give the lids new map coordinates first and bake the old colour over.
"""
import sys
from head import *
from scipy.sparse.linalg import spsolve

LINE, SHADE = .10, .10      # how dark the line of the fold and the shade above it are on the shut lid
ROOTS, THIN = .6, .7        # dark line at the lash roots of the shut lid: how dark, how wide in mm
TREND = 2                   # how freely the colour may change from the inner to the outer corner: 0 one tone, 1 straight, 2 one bow
VIEWS = 0, 45, -45, 80, -80

blur = lambda a, s: cv2.GaussianBlur(a.astype('f8'), (0, 0), s)
away_from = lambda mask, mm: cv2.distanceTransform((~mask).astype('u1'), cv2.DIST_L2, 5)*mm


def window(uv, f, use, w, h):
    """The piece of the map around the triangles `use`: triangle and weights of every map pixel in it, its left and top end."""
    c = uv*[w, -h]+[0, h]; b = c[use]; x0, y0 = np.maximum(np.floor(b.min((0, 1))).astype(int)-12, 0); x1, y1 = np.minimum(np.ceil(b.max((0, 1))).astype(int)+12, (w, h))
    k = (c[..., 0].max(1) > x0) & (c[..., 0].min(1) < x1) & (c[..., 1].max(1) > y0) & (c[..., 1].min(1) < y1); f, c = f[k], c[k]
    _, I, B = fill(np.c_[(c-[x0, y0]).reshape(-1, 2), np.zeros(3*len(c))], np.arange(3*len(c)).reshape(-1, 3), int(x1-x0), int(y1-y0)); return np.where(I >= 0, f[np.maximum(I, 0)], -1), B, int(x0), int(y0)


def in_sight(H, P, I, B, on):
    """Which map pixels can be seen from the front or a side when the head is in the pose P."""
    p = blend(I, B, H.f, P)[on]; f = H.f[np.isin(H.m, (SKIN, EYE, WET))]; seen = np.zeros(len(p), bool); out = np.zeros(I.shape, bool)
    for yaw in VIEWS:
        q = turn(p, yaw); lo, hi = q.min(0)-1, q.max(0)+1; Z = cv2.dilate(picture(P, f, yaw, (lo[0], hi[0], lo[2], hi[2]), .1)[0], np.ones((3, 3), 'u1'))
        r, c = np.minimum(((hi[2]-q[:, 2])/.1).astype(int), Z.shape[0]-1), np.minimum(((q[:, 0]-lo[0])/.1).astype(int), Z.shape[1]-1); seen |= q[:, 1] < Z[r, c]+.15
    out[on] = seen; return out


def membrane(C, fix, free):
    """Smoothest colours over `free`, tied to C where `fix`."""
    n = C.shape[0]*C.shape[1]; ix = np.arange(n).reshape(C.shape[:2]); use = (fix | free).ravel(); I, J = [], []
    for a, b in ((ix[:, 1:], ix[:, :-1]), (ix[1:], ix[:-1])): a, b = a.ravel(), b.ravel(); k = use[a] & use[b]; I += [a[k], b[k]]; J += [b[k], a[k]]
    A = sp.coo_matrix((np.ones(sum(map(len, I))), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr(); L = sp.diags(np.asarray(A.sum(1)).ravel())-A; F, X = np.nonzero(free.ravel())[0], np.nonzero(fix.ravel() & ~free.ravel())[0]
    O = C.reshape(-1, 3).copy(); O[F] = spsolve((L[F][:, F]+sp.eye(len(F))*1e-9).tocsc(), -(L[F][:, X]@O[X])); return O.reshape(C.shape)


def pieces(f, uv, V):
    """Into how many pieces the map cuts these triangles, and which share of their area the largest one holds."""
    k = np.unique(np.c_[f.ravel(), np.round(uv.reshape(-1, 2), 5)], axis=0, return_inverse=True)[1].reshape(-1, 3); n = k.max()+1
    p = connected_components(sp.coo_matrix((np.ones(2*len(k)), (k[:, [0, 1]].ravel(), k[:, [1, 2]].ravel())), shape=(n, n)), directed=False)[1][k[:, 0]]
    a = np.bincount(p, np.linalg.norm(np.cross(V[f[:, 1]]-V[f[:, 0]], V[f[:, 2]]-V[f[:, 0]]), axis=1)); return len(a), a.max()/a.sum()


def paint(S, H, K, side, match=.8):
    d = np.linalg.norm(K[KEY[side]], axis=1); shut = H.V+K[KEY[side]]; skin_f = np.nonzero(H.m == SKIN)[0]; uv = H.uv[skin_f]; uv = uv-np.floor(uv.min(1, keepdims=True))
    lid = (d[H.f[skin_f]] > .3).all(1); n, most = pieces(H.f[skin_f][lid], uv[lid], H.V)
    if most < .5: sys.exit(f'{side}: the map cuts this lid into {n} pieces and the largest holds {most:.0%} of it. It cannot be repainted like this: give the lids new map coordinates in one piece and bake the old colour over, or live with the open map.')
    I, B, x0, y0 = window(uv, skin_f, (d[H.f[skin_f]] > .3).all(1), S.shape[1], S.shape[0]); h, w = I.shape; on = I >= 0; C = S[y0:y0+h, x0:x0+w, :3].astype('f8'); Y = C.mean(-1)
    mm = np.median(np.linalg.norm(np.diff(blend(I, B, H.f, H.V), axis=1), axis=-1)[on[:, 1:] & on[:, :-1]])                    # size of a map pixel on the face
    # --- where every map pixel lies on the shut lid
    T, Wt = H.T[side, 'crease']; at_uv = np.empty((len(H.f), 3, 2)); at_uv[skin_f] = uv; c = (at_uv[T]*Wt[..., None]).sum(1)*[S.shape[1], -S.shape[0]]+[-x0, S.shape[0]-y0]
    i = np.zeros((h, w), 'u1'); cv2.polylines(i, [np.round(c*16).astype('i4')], False, 1, 1, cv2.LINE_8, 4); dc = away_from(i > 0, mm)         # mm on the map to the fold
    Q = blend(I, B, H.f, shut); x, z = Q[..., 0], Q[..., 2]; sc = H.on(shut, side, 'crease'); bow = np.polyfit(sc[:, 0], sc[:, 2], 4); xc = np.clip(x, sc[:, 0].min(), sc[:, 0].max())
    v = (z-np.polyval(bow, xc))/np.hypot(1, np.polyval(np.polyder(bow), xc)); u = (x-sc[:, 0].min())/np.ptp(sc[:, 0])                                   # height above the fold, share along it
    b = H.on(shut, side, 'up')[::-1 if side == 'Right' else 1]; s = np.sign(b[-1, 0]-b[0, 0]); out = (x-b[0, 0])*s; width = (b[-1, 0]-b[0, 0])*s; ab = z-np.interp(out, np.maximum.accumulate((b[:, 0]-b[0, 0])*s), b[:, 2])       # way from the inner corner, height above the closing line
    near = on & (np.linalg.norm(blend(I, B, H.f, H.V)-np.median(H.on(H.V, side, 'crease'), 0), axis=-1) < 45)                    # the back of the head has the same x and z
    # --- painted hair and lash lines are no skin colour
    lid = on & (blend(I, B, H.f, d[:, None])[..., 0] > .4) & (dc < 9); tone = np.median(Y[lid & (dc > 1) & (dc < 5)]); hair = on & (blur(Y, 1) < .62*tone) & (dc > 2) & (v > 4); dh = away_from(hair, mm); ink = on & (v < 4) & (blur(Y, 1) < .7*tone)
    # --- one soft window: from the lid edge to above the fold, from the inner corner to just past the outer one, with the ends of both lines beside it
    lid = np.maximum(ss(ab, 2., 3.2), ss(ab, 0, .4)*blur(in_sight(H, shut, I, B, on), .8))*ss(out, -1.5, 1.); tail = ss(out, width-.5, width+1)*ss(ab, -6.5, -4.5)
    m = np.maximum(lid, tail)*(1-ss(v, 4.5, 7.))*(1-ss(out, width+9, width+12))*ss(dh, .8, 2.4)*near; body = near & (ab > -.5) & (v < -1) & (out > 0) & (out < width)
    free = (cv2.dilate((m > .02).astype('u1'), np.ones((3, 3), 'u1')) > 0) & on & ~body; good = on & ~free & ~body & ~ink & (dh > .8) & (dc < 16); g = blur(good, 1./mm)
    low = np.stack([blur(C[..., k]*good, 1./mm) for k in range(3)], -1)/np.maximum(g, 1e-6)[..., None]                        # colour of the clean skin around
    k = body & ~ink & (ab > 3) & (v < -3) & (dh > .8)
    if k.sum() < 50: k = body & ~ink                                                                                          # a low lid: take what there is
    if k.sum() < 50: print(f'{side}: no clean lid skin on the map, this eye keeps the open colours'); return S
    t = np.clip(u[body], *np.percentile(u[k], (2, 98))); low[body] = np.stack([np.polyval(np.polyfit(u[k], C[..., j][k], TREND), t) for j in range(3)], -1)       # the lid takes only the broad change along its clean middle: a shade painted for the open eye would open out into a patch
    low[body] += match*(np.median(C[good & near & (dc > 2)], 0)-low[body])                                                     # the narrow strip of an open lid is often painted paler and greyer: spread out it would show as a patch
    R = membrane(low, on & ~free & ((g > .15) | body), free)
    # --- the same fine grain as the skin around, a soft fold, a thin line at the lash roots
    ring = (good | body) & ~ink & (dc < 8); fine = Y-blur(Y, 1.6); noise = np.random.default_rng(7).normal(size=(h, w)); noise -= blur(noise, 1.6); R += (noise/noise.std()*np.median(np.abs(fine[ring]))*1.2)[..., None]
    R *= 1-((LINE*np.exp(-(v/.35)**2)+SHADE*(v > 0)*np.exp(-(v/1.8)**2)*ss(v, 0, .5))*ss(np.minimum(u, 1-u), .02, .25))[..., None]*[1.2, 1.05, .8]                # blue, green, red
    R *= 1-(ROOTS*np.exp(-(np.maximum(ab, -ab*ss(out, width-1, width))/THIN)**2)*ss(out/width, .03, .15)*(1-ss(out/width, .97, 1.05)))[..., None]*[1.1, 1.05, .95]
    new = S.copy(); new[y0:y0+h, x0:x0+w, :3] = np.clip(np.round(C*(1-m[..., None])+R*m[..., None]), 0, np.iinfo(S.dtype).max).astype(S.dtype)
    print(f'{side}: {int((m > .02).sum())} map pixels of {mm:.2f} mm repainted'); return new


if __name__ == '__main__':
    if len(sys.argv) < 5: sys.exit(__doc__)
    match = float(sys.argv[5]) if len(sys.argv) > 5 else .8
    H = Head(sys.argv[1]); z = np.load(sys.argv[2]); K = {k: z[k].astype('f8')/H.unit for k in z.files}; S = cv2.imread(sys.argv[3], -1)
    if len(K[KEY['Right']]) != len(H.V): sys.exit(f'{sys.argv[2]} was made for another face: it has {len(K[KEY["Right"]])} points, {sys.argv[1]} has {len(H.V)}. Run make_blink.py again.')
    if H.uv is None: sys.exit('head.npz has no map coordinates')
    if S is None or S.ndim < 3 or S.dtype not in ('u1', 'u2'): sys.exit(f'{sys.argv[3]}: a colour picture with 8 or 16 bits is needed')
    for side in SIDES: S = paint(S, H, K, side, match)
    if not cv2.imwrite(sys.argv[4], S): sys.exit(f'cannot write {sys.argv[4]}')
