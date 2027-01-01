"""check.py : measures the blink FILE on the head and says PASS or FAIL.

    python check.py <head.npz> <blink.npz> [sheet.png] [--skin open.png] [--shut shut.png] [--eye eye.png]

sheet.png: both eyes at 0, 25, 50, 75 and 100 %, from the front, 45 and 80 degrees. Look at it as well, numbers do not see everything.
With the colour map of the skin the pictures are coloured and the colours of the shut lid are measured too; --shut is the second map of lid_paint.py.
Exit code 0 = everything passed.
"""
import argparse
import sys
import make_blink as mb
from make_blink import *
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

VIEWS = 0, 45, -45, 80, -80                     # degrees around the head
STAGES = 0, .25, .5, .75, 1.
linear = lambda c: np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
srgb = lambda c: np.where(c <= .0031308, c*12.92, 1.055*np.maximum(c, 1e-9)**(1/2.4)-.055)


def load(path):
    im = cv2.imread(path)
    if im is None: sys.exit(f'cannot read the picture {path}')
    return linear(im[..., ::-1].astype('f4')/255).astype('f4')


def sample(tex, uv):
    """Colours of a map at map coordinates (0,0 = lower left corner, as in Blender)."""
    uv = uv-np.floor(uv); return cv2.remap(tex, (uv[..., 0]*tex.shape[1]-.5).astype('f4'), ((1-uv[..., 1])*tex.shape[0]-.5).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def map_place(I, B, uv):
    """Map coordinates of every pixel. uv = one pair per corner of every triangle."""
    w = np.stack([1-B.sum(-1), B[..., 0], B[..., 1]], -1); return (uv[np.maximum(I, 0)]*w[..., None]).sum(-2)


def pose(H, K, side, c):
    """All points with one eye closed by c, millimetres."""
    return H.V+c*K[KEY[side]]+4*c*(1-c)*K[KEY[side]+'Half']


# ---------------------------------------------------------------- pictures
def shot(H, P, yaw, box, px, maps):
    """The colours of the maps in a soft light, or plain clay without maps."""
    if SKIN not in maps: return clay(H, P, yaw, box, px)[0]
    k = np.isin(H.m, (SKIN, EYE, WET, LASH, BROW)); f, m, uv = H.f[k], H.m[k], H.uv[k]; Z, I, B, _ = picture(P, f, yaw, box, px/2); t = m[np.maximum(I, 0)]; n = unit(blend(I, B, f, normals(P, f, H.g))); at_ = map_place(I, B, uv)
    c = np.where((t == SKIN)[..., None], sample(maps[SKIN], at_), sample(maps[EYE], at_) if EYE in maps else np.array([.55, .5, .48])); hair = np.isin(t, (LASH, BROW)); c = np.where(hair[..., None], np.where((t == LASH)[..., None], [.012, .008, .007], [.03, .017, .012]), c)
    key, side, eye = back(yaw, -.45, -.8, .55), back(yaw, .75, -.65, .1), back(yaw, 0, -1, 0); shine = np.clip(n@unit(key+eye), 0, 1); shine = np.where(t == SKIN, .045*shine**18, .35*shine**220)
    c = c*np.where(hair[..., None], .8, (1.02*np.clip((n@key)*.8+.2, 0, 1)+.42*np.clip((n@side)*.6+.4, 0, 1)+.1)[..., None]*[1.03, 1., .96])+np.where(hair, 0, shine)[..., None]
    c = np.where((I < 0)[..., None], .55, c).astype('f4'); c = cv2.resize(c, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); return (np.clip(srgb(c), 0, 1)*255).astype('u1')[..., ::-1].copy()


def sheet(H, K, out, maps, px=.15):
    rows = []
    for s in SIDES:
        sg = -1 if s == 'Right' else 1; m = sum(H.corners(s))/2
        for yaw in (0, 45*sg, 80*sg):
            c = turn(m[None], yaw)[0]; box = c[0]-26, c[0]+26, c[2]-17, c[2]+23; row = []
            for w in STAGES:
                now = dict(maps)
                if 'shut' in maps: now[SKIN] = maps[SKIN]*np.float32(1-w)+maps['shut']*np.float32(w)          # the material of the game fades the same way
                im = shot(H, pose(H, K, s, w), yaw, box, px, now); cv2.putText(im, f'{s} {abs(yaw)} deg  {w*100:.0f} %', (6, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); row.append(np.pad(im, ((0, 3), (0, 3), (0, 0)), constant_values=255))
            rows.append(np.concatenate(row, 1))
    if not cv2.imwrite(out, np.concatenate(rows)): sys.exit(f'cannot write {out}')


# ---------------------------------------------------------------- numbers
def heights(H, K):
    """Heights of both borders above the straight line between the corners of the open eye, millimetres."""
    print('height of the lid borders above the line between the corners, mm: inner corner, inner third, middle, outer third, outer corner')
    for s in SIDES:
        f = -1 if s == 'Right' else 1; I, O = H.corners(s); part = lambda p: (p[:, 0]-I[0])/(O[0]-I[0]); hgt = lambda p, x: np.interp(x, part(p)[::f], (p[:, 2]-I[2]-(O[2]-I[2])*part(p))[::f])
        for w in STAGES: P = pose(H, K, s, w); print(f'  {s:5} {w*100:3.0f} % | upper', ' '.join(f'{hgt(H.on(P, s, "up"), x):+5.1f}' for x in (.02, 1/3, .5, 2/3, .98)), '| lower', ' '.join(f'{hgt(H.on(P, s, "low"), x):+5.1f}' for x in (.02, 1/3, .5, 2/3, .98)))


def numbers(H, K, maps):
    """Everything is measured on the file. A fresh make_blink only tells which mesh points are the lid borders of this open face."""
    bad = []; fresh, eyes = mb.blink(H, say=lambda *_: None); F = eyes['Right'].G.F; f, m, g, V = F.f, F.m, F.g, F.V; front = f[np.isin(m, (SKIN, EYE, WET))]

    def say(s, name, text, ok): bad.extend([] if ok else [f'{s} {name}']); print('PASS' if ok else 'FAIL', s, '|', name, '|', text)
    for s in SIDES:
        E, full, half = eyes[s], K[KEY[s]], K[KEY[s]+'Half']; L, pU, pL, w = E.L, E.pU, E.pL, E.w; mine = np.sign(V[:, 0]) == np.sign(E.I[0]); ball, wet, out = E.G.ball[g] & mine, E.G.wet[g] & mine, E.out[g] & mine
        near = np.linalg.norm(E.loc(V)-[14, 0, 3], axis=1) < 30; at_ = lambda c: F.spread(pose(H, K, s, c))
        dif = max(np.abs(fresh[KEY[s]]-full).max(), np.abs(fresh[KEY[s]+'Half']-half).max()); say(s, 'file was made for this face', f'largest difference to a fresh make_blink {dif:.3f} mm', dif < .002)
        P1 = at_(1.); X = E.loc(F.one(P1)); a = X[pU]; k = np.r_[True, a[1:, 0] > np.maximum.accumulate(a[:, 0])[:-1]+.02]; p, q = a[k, 0], a[k, 2]; line = lambda x: np.interp(x, p, q); end = p[-1]          # the closing line as the mesh really lies
        # 1 nothing of the eyeball or the wet strip in sight, no hole, no skin inside out
        seen = []
        for yaw in VIEWS:
            c = turn(V[ball], yaw); Z, I, _, c2 = picture(P1, front, yaw, (c[:, 0].min(), c[:, 0].max(), c[:, 2].min(), c[:, 2].max()), .05); t = front[np.maximum(I, 0)]; seen.append(int(((I >= 0) & (ball | wet)[t].all(-1)).sum()))
            if yaw == 0: t2 = c2[t]; turned = np.sign((t2[..., 1, 0]-t2[..., 0, 0])*(t2[..., 2, 1]-t2[..., 0, 1])-(t2[..., 1, 1]-t2[..., 0, 1])*(t2[..., 2, 0]-t2[..., 0, 0])); ok = (I >= 0) & out[t].all(-1); hole = int((I < 0).sum()); flip = int((ok & (turned != np.sign(turned[ok].sum()))).sum())
        say(s, 'shut: no eyeball, no wet strip in sight', f'picture points in the views {VIEWS}: {seen}, one point = 0.05 mm', sum(seen) == 0); say(s, 'shut: no hole, no skin inside out', f'{hole} and {flip} picture points from the front', hole == 0 and flip < 60)
        # 2 on the way down the lid never cuts into the eyeball: looked at from the centre of the eyeball outward
        fo, fb = f[(m == SKIN) & (out & near)[f].all(1)], f[ball[f].all(1)]; r = []; mid = E.loc(V[ball]).mean(0)
        for x in (.1, .25, .4, .5, .6, .75, .9, 1.):
            P = E.loc(at_(x)); v = P-(E.centre+P[ball].mean(0)-mid); ok = v[:, 1] > 1.5; v1 = np.maximum(v[:, 1], .1); view = lambda t, sign: fill(np.c_[(v[:, 0]/v1+1.6)*200, (v[:, 2]/v1+1.6)*200, sign/v1], t[ok[t].all(1)], 640, 640)
            Zs, Is, _ = view(fo, -1.); Zb, Ib, _ = view(fb, 1.); hit = (Is >= 0) & (Ib >= 0); yy, xx = np.nonzero(hit); ray = np.sqrt(1+((xx+.5)/200-1.6)**2+((yy+.5)/200-1.6)**2); gap = (-1/Zs[hit]-1/Zb[hit])*ray; r.append((x, gap.min(), (gap < 0).mean()*100))
        say(s, 'lid stays in front of the eyeball', ', '.join(f'{x*100:.0f} %: {c:+.2f}' for x, c, _ in r)+f' mm at least; at most {max(n for *_, n in r):.2f} % of the skin cuts in', all(n < .05 for *_, n in r))
        # 3 the closing line
        n = np.linspace(p[0], end, 200); z = gaussian_filter(line(n), 3); d = np.diff(z); d = d[np.abs(d) > .004]; bends = int((np.diff(np.sign(d)) != 0).sum()); u = (p-p[0])/(end-p[0]); off = np.abs(q-np.polyval(np.polyfit(u, q, 4), u)).max(); steep = np.degrees(np.arctan(np.abs(np.gradient(z, n)))).max()
        say(s, 'closing line is one clean bow', f'{bends} turning point, lowest at {n[z.argmin()]/end*100:.0f} % from the inner corner, {off:.2f} mm off a smooth curve, steepest {steep:.0f} degrees', bends == 1 and off < .3 and steep < 50)
        c = z-np.interp(n, L[:, 0], L[:, 2]); i = n < .8*end; say(s, 'closing line lies at the open lower lid', f'{c[6:][i[6:]].min():+.2f} to {c[i].max():+.2f} mm from its border, in the outer fifth up to {c[~i][:-6].max():+.2f}', np.abs(c[6:][i[6:]]).max() < 1 and c[~i][:-6].max() < 1.5)
        v = (X-w)[pL]; j = (w[pL, 0] > 4) & (w[pL, 0] < .8*end); say(s, 'lower lid slides to the nose, hardly rises', f'middle part up {v[j, 2].min():+.2f} to {v[j, 2].max():+.2f} mm, toward the nose {-v[j, 0].max():.2f} to {-v[j, 0].min():.2f} mm', v[j, 2].max() < 1 and v[j, 0].max() < 0)
        # 4 the shut lid as a surface
        S = fill_holes(heightmap(X, E.fv)); up = np.arange(1, 12.05, .1); cols = [gaussian_filter1d(look(S, 0*up+x, line(x)+up), 3) for x in np.arange(5, end-5, 1.)]; fold = np.mean([len(find_peaks(np.r_[-99, c[:80], -99], prominence=.1)[0]) > 1 for c in cols])*100; c = cols[len(cols)//2]; bulge = max((c[:j]-np.linspace(c[0], c[j-1], j)).max() for j in range(50, len(c)+1, 5))       # up to the place where it goes under the fold
        say(s, 'shut lid is one round dome without folds', f'a second fold on {fold:.0f} % of its width, bulges {bulge:.1f} mm in front of a straight sheet', fold < 35 and bulge > .8)
        new = E.creases(X)[0]; say(s, 'no crushed fold beside the lid', f'sharpest new crease {new.max():.0f} degrees; over 30 degrees at {int((new > 30).sum())} edges of the mesh', new.max() < 100)
        # 5 lashes, both rows, on the whole way down
        if E.rows:
            o = E.loc(V); stiff, fall, gap = [0.], [], []; t = front[(mine & near)[front].all(1)]; dist = lambda Q: np.linalg.norm(Q[:, None]-Q[None], axis=-1)
            for x in STAGES[1:]:
                P = E.loc(at_(x)); S = fill_holes(heightmap(P, t))
                for r in E.rows:
                    i = E.lv[r.k]; y = P[i]; far = np.linalg.norm(o[i]-r.root, axis=1)
                    if r.strip < 0: stiff.append(np.abs(dist(o[i])-dist(y)).max())
                    free = y[far > min(.7, .5*far.max())]; gap.append((free[:, 1]-look(S, free[:, 0], free[:, 2])).min())
                    if r.upper and x == 1: v = y[r.ends[1]].mean(0)-y[r.ends[0]].mean(0); fall.append(np.degrees(np.arcsin(v[2]/np.linalg.norm(v))))
            say(s, 'lashes stiff, clear of lids and eyeball, hang down when shut', f'{len(E.rows)} lashes, 25 to 100 %: shape change at most {max(stiff):.3f} mm, closest to the surface behind {min(gap):+.2f} mm; upper row when shut {min(fall, default=-90):.0f} to {max(fall, default=-90):.0f} degrees to level', max(stiff) < .05 and max(fall, default=-90) < 0 and min(gap) > -.15)
        # 6 the rest of the face
        still = (np.sign(H.V[:, 0]) != np.sign(E.I[0])) | np.isin(np.arange(len(H.V)), H.f[H.m == BROW]) | (np.linalg.norm(E.loc(H.V)-[14, 0, 3], axis=1) > 36); far = max(np.abs(x[still]).max() for x in (full, half)); say(s, 'brow, nose, cheek, other eye stay still', f'largest movement {far:.3f} mm over {int(still.sum())} points', far == 0)
        # 7 colours of the shut lid, from the front
        if SKIN in maps:
            k = np.isin(H.m, (SKIN, EYE, WET)); P = pose(H, K, s, 1.); c = P[np.unique(H.f[H.m == EYE])]; c = c[np.sign(c[:, 0]) == np.sign(E.I[0])]; _, I, B, _ = picture(P, H.f[k], 0, (c[:, 0].min()-4, c[:, 0].max()+4, c[:, 2].min()-4, c[:, 2].max()+4), .05)
            rgb = srgb(sample(maps.get('shut', maps[SKIN]), map_place(I, B, H.uv[k]))); c = rgb.mean(-1)*255; y = E.loc(blend(I, B, H.f[k], P)); up = y[..., 2]-line(y[..., 0]); lid = (y[..., 0] > 4) & (y[..., 0] < end-4) & (I >= 0); zone = lid & (up > 2.5) & (up < 8.5)
            step = np.percentile(np.r_[np.abs(c[10:]-c[:-10])[zone[10:] & zone[:-10]], np.abs(c[:, 10:]-c[:, :-10])[zone[:, 10:] & zone[:, :-10]]], 99.5); say(s, 'no hard colour edge on the shut lid', f'over half a millimetre {step:.0f} of 255 levels (995 of 1000 places)', step < 16)
            tone = cv2.cvtColor(rgb.astype('f4'), cv2.COLOR_RGB2LAB); ring = lid & (H.m[k][np.maximum(I, 0)] == SKIN) & (((up > 11) & (up < 18)) | ((up < -5) & (up > -11))); a, b = np.median(tone[zone], 0), np.median(tone[ring], 0) if ring.any() else np.median(tone[zone], 0)
            say(s, 'shut lid has the colour of the skin around it', f'colour distance {np.linalg.norm(a-b):.0f} (light {a[0]:.0f}, strength of colour {np.hypot(*a[1:]):.0f}; around it {b[0]:.0f} and {np.hypot(*b[1:]):.0f})', np.linalg.norm(a-b) < 8)
            dark = up[lid & (up > 0) & (up < 6) & (c < .6*np.median(c[zone]))]; top = np.percentile(dark, 99) if len(dark) else 0.; say(s, 'dark line at the lash roots stays thin on the shut lid', f'reaches {top:.1f} mm up the lid, front view', top < 1.3)
    if 'shut' in maps:                          # the whole map, also what none of the views can see
        a, b = (srgb(maps[x]).mean(-1)*255 for x in (SKIN, 'shut')); uv = H.uv[H.m == SKIN].reshape(-1, 2); uv = uv-np.floor(uv); i = np.minimum((uv*[a.shape[1], -a.shape[0]]+[0, a.shape[0]]).astype(int), [a.shape[1]-1, a.shape[0]-1]); P = H.V[H.f[H.m == SKIN].ravel()[(np.abs(a-b) > 2)[i[:, 1], i[:, 0]]]]
        far = np.minimum(*[np.linalg.norm(P-np.median(H.on(H.V, s, 'up'), 0), axis=1) for s in SIDES]).max(initial=0); dark = b[a-b > 2].min(initial=255); say('both', 'shut map changes only the upper lids, no dark spot', f'farthest changed skin {far:.0f} mm from the middle of a lid edge, darkest place it makes darker {dark:.0f} of 255 levels', far < 40 and dark > 25)
    print('ALL PASSED' if not bad else 'NOT PASSED: '+'; '.join(bad)); return not bad


if __name__ == '__main__':
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A.add_argument('head'); A.add_argument('blink'); A.add_argument('sheet', nargs='?')
    for x in ('skin', 'shut', 'eye'): A.add_argument('--'+x)
    A = A.parse_args(); H = Head(A.head); z = np.load(A.blink); K = {k: z[k].astype('f8')/H.unit for k in z.files}
    for s in SIDES: K.setdefault(KEY[s]+'Half', 0*K[KEY[s]])                      # a blink without the half-way shape is measured as it is
    if len(z[KEY['Right']]) != len(H.V): sys.exit(f'{A.blink} has {len(z[KEY["Right"]])} points, {A.head} has {len(H.V)}')
    maps = {k: load(p) for k, p in ((SKIN, A.skin), ('shut', A.shut), (EYE, A.eye)) if p}; ok = numbers(H, K, maps); heights(H, K)
    if A.sheet: sheet(H, K, A.sheet, maps); print('pictures:', A.sheet)
    sys.exit(0 if ok else 1)
