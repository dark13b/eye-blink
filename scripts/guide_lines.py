"""guide_lines.py : lays the lines of your reference picture over the lines of the model and measures how far they are apart.

    python guide_lines.py <head.npz> <reference picture> <lines.json> <look.png> [--limit 1.0]

lines.json, pixels of the reference picture, which has to show the face from the front with open eyes:
    {"Right up": [[x, y], ...], "Right low": [...], "Right crease": [...], "Right iris": [...], "Left up": ...}
    up = border of the upper lid, low = border of the lower lid, both from corner to corner, 7 points or more
    crease = the fold above the upper lid; iris = 5 points or more on the visible edge of the coloured ring
"Right" is HER right eye, on the left of the picture. One eye is enough if the picture shows only one well.

look.png: reference left, model right, the same place and size in both. Solid = drawn on the reference, dashed = the model.
Ends with 0 only if every line is there, both borders meet in both corners, and no place is more than the limit beside the reference (the fold: twice that).
Go on correcting the model, or a line you drew wrong, and run it again until it does.
"""
import argparse, json, sys
import cv2, numpy as np
from scipy.spatial import cKDTree
from head import EYE, LINES, SIDES, Head, clay

LIMBUS, PX, PEN = 6.05, .06, {'up': (40, 40, 230), 'low': (40, 190, 40), 'crease': (230, 140, 30), 'iris': (0, 200, 240)}


def walk(p, n=200):
    """The same line with n points at equal distances."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, d[-1], n), d, p[:, i]) for i in (0, 1)], 1)


def circle(p):
    x = np.linalg.lstsq(np.c_[2*p, np.ones(len(p))], (p*p).sum(1), rcond=None)[0]; return x[:2], np.sqrt(x[2]+x[:2]@x[:2])


def fit(a, b):
    """Turn, size and place (no mirror, no bending) that bring the points a nearest to b: p -> s*p+t, as complex numbers."""
    a, b = a@[1, 1j], b@[1, 1j]; s = np.vdot(a-a.mean(), b-b.mean())/np.vdot(a-a.mean(), a-a.mean()); return s, b.mean()-s*a.mean()


def compare(H, drawn, limit=1., say=print):
    """Returns the faults, the lines of the reference in millimetres of the model, and the placing."""
    bad, ref = [], {}; sides = [s for s in SIDES if any(k.startswith(s) for k in drawn)]
    if not sides: return ['no lines drawn'], ref, None
    for s in sides:
        for l in (*LINES, 'iris'):
            p = drawn.get(f'{s} {l}', []); need = 5 if l == 'iris' else 7
            if len(p) < need: bad.append(f'{s} {l}: {len(p)} points, at least {need} are needed'); continue
            p = np.array(p, 'f8')*[1, -1]; ref[s, l] = p if l == 'iris' else p[p[:, 0].argsort()]
    sides = [s for s in sides if (s, 'up') in ref and (s, 'low') in ref]
    if not sides: return bad, {}, None
    ends = lambda P, s: np.array([(P[s, 'up'][i]+P[s, 'low'][i])/2 for i in (0, -1)]); ours = {(s, l): H.on(H.V, s, l)[:, [0, 2]] for s in sides for l in LINES}; ours = {k: p[p[:, 0].argsort()] for k, p in ours.items()}
    f = fit(np.concatenate([ends(ref, s) for s in sides]), np.concatenate([ends(ours, s) for s in sides])); put = lambda p: (lambda z: np.stack([z.real, z.imag], 1))(f[0]*(p@[1, 1j])+f[1]); ref = {k: put(p) for k, p in ref.items() if k[0] in sides}
    for (s, l), p in ref.items():
        if l == 'iris': continue
        a, b = walk(p), walk(ours[s, l]); inside = lambda x, o: (x[:, 0] > o[:, 0].min()) & (x[:, 0] < o[:, 0].max()) if l == 'crease' else np.ones(len(x), bool); far = np.r_[cKDTree(b).query(a)[0][inside(a, b)], cKDTree(a).query(b)[0][inside(b, a)]]; top = limit*(2 if l == 'crease' else 1)
        at = a[cKDTree(b).query(a)[0].argmax()]; ok = len(far) and far.max() <= top; say('PASS' if ok else 'FAIL', s, l, f'| {far.mean():.2f} mm beside the reference, at most {far.max():.2f} (limit {top:.1f}), worst at x {at[0]:+.1f} z {at[1]:+.1f}' if len(far) else '| does not lie over the eye')
        if not ok: bad.append(f'{s} {l} is off')
    for s in sides:
        for who, P in (('reference', ref), ('model', ours)):
            gap = [np.linalg.norm(P[s, 'up'][i]-P[s, 'low'][i]) for i in ((0, -1) if s == 'Left' else (-1, 0))]; ok = max(gap) < .6; say('PASS' if ok else 'FAIL', s, f'corners on the {who}', f'| the borders end {gap[0]:.2f} mm apart at the nose, {gap[1]:.2f} at the temple (limit 0.6)')
            if not ok: bad.append(f'{s}: the lid lines of the {who} do not meet in the corner')
        if (s, 'iris') in ref:
            (x, z), r = circle(ref[s, 'iris']); sg = -1 if s == 'Right' else 1; e = H.V[np.unique(H.f[H.m == EYE])]; e = e[sg*e[:, 0] > 0]; C = (e.min(0)+e.max(0))/2; R = np.ptp(e[:, 2])/2; D = np.sqrt(R*R-LIMBUS**2); down = np.arcsin(np.clip((C[2]-z)/D, -.9, .9)); out = np.arcsin(np.clip(sg*(x-C[0])/D/np.cos(down), -.9, .9))
            say(f'     {s} iris | {2*r:.1f} mm wide (a real one 11 to 13). To look like the reference: real_eye.py --look {np.degrees(out):.0f} {np.degrees(down):.0f}')
            if not 4.5 < r < 7.5: bad.append(f'{s} iris is {2*r:.1f} mm wide: is its circle drawn right?')
    return bad, ref, f


def draw(H, image, ref, f, out):
    rows = []
    for s in sorted({k[0] for k in ref}, key=SIDES.index):
        box = H.frame(s); w, h = round((box[1]-box[0])/PX), round((box[3]-box[2])/PX); xx, yy = np.meshgrid(np.arange(w), np.arange(h)); z = ((box[0]+(xx+.5)*PX+1j*(box[3]-(yy+.5)*PX))-f[1])/f[0]
        pair = [cv2.remap(image, z.real.astype('f4'), (-z.imag).astype('f4'), cv2.INTER_AREA), cv2.resize(clay(H, H.V, 0, box, PX)[0], (w, h))]
        for im in pair:
            pix = lambda p: np.round(np.stack([(p[:, 0]-box[0])/PX, (box[3]-p[:, 1])/PX], 1)*16).astype('i4')
            for l in LINES:
                if (s, l) in ref: cv2.polylines(im, [pix(walk(ref[s, l]))], False, PEN[l], 2, cv2.LINE_AA, 4)
                p = pix(walk(H.on(H.V, s, l)[:, [0, 2]], 161)); [cv2.polylines(im, [p[i:i+5]], False, tuple(int(.45*c+140) for c in PEN[l]), 2, cv2.LINE_AA, 4) for i in range(0, 160, 8)]
            if (s, 'iris') in ref: c, r = circle(ref[s, 'iris']); cv2.circle(im, tuple(int(v) for v in pix(c[None])[0]), int(r/PX*16), PEN['iris'], 2, cv2.LINE_AA, 4)
        for im, name in zip(pair, (f'{s} eye, reference', 'model')): cv2.putText(im, name, (12, 28), 0, .8, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(im, name, (12, 28), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack(pair))
    if rows and not cv2.imwrite(out, np.vstack(rows)): sys.exit(f'cannot write {out}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ('head', 'reference', 'lines', 'look'): a.add_argument(n)
    a.add_argument('--limit', type=float, default=1., help='mm'); a = a.parse_args(); image = cv2.imdecode(np.fromfile(a.reference, 'u1'), 1)
    if image is None: sys.exit(f'cannot read {a.reference}')
    H = Head(a.head); bad, ref, f = compare(H, json.load(open(a.lines, encoding='utf8')), a.limit)
    if ref: draw(H, image, ref, f, a.look)
    print('ALL LINES MEET: '+a.look if not bad else 'NOT YET: '+'; '.join(bad)+(f'. Look at {a.look}' if ref else '')); sys.exit(bool(bad))
