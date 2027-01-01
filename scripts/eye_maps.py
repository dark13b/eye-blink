"""eye_maps.py : paints the iris and the white of the eye for a close-up, from numbers alone. About 15 seconds.

    python eye_maps.py <folder> [--iris R G B]       average colour of the iris, 0 to 255, as your reference shows it (default 92 58 30, brown)

Writes iris.png and iris_bump.png (one row = one distance from the pupil to the root, one column = one direction), eye_white.png
(32 mm wide, the nose on the left: real_eye.py mirrors it for the other eye) and look.jpg, which shows both. Look at it before going on.
"""
import argparse
from pathlib import Path
import cv2, numpy as np
from head import njit, ss

WIDE = 32                                                             # mm across the picture of the white
rng = np.random.default_rng(11); blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), float(s)); unit1 = lambda a: (a-a.mean())/a.std(); bell = lambda x: np.exp(-x*x)
srgb = lambda a: (np.where(a <= .0031308, a*12.92, 1.055*np.maximum(a, 1e-9)**(1/2.4)-.055).clip(0, 1)*255+.5).astype('u1')
linear = lambda a: np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)


def noise(h, w, s, r=rng, wrap=False):
    """Soft noise, features about 2.5 s wide, spread 1."""
    k = max(1, int(s/3)); a = r.standard_normal((h//k+9, w//k+(0 if wrap else 9))).astype('f4'); p = 4*int(np.ceil(s/k))
    if wrap: a = np.concatenate([a[:, -p:], a, a[:, :p]], 1)
    a = blur(a, s/k); a = a[:, p:-p] if wrap else a; return unit1(cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC) if k > 1 else a[:h, :w])


@njit
def strokes(img, x, y, w, a, start, wrap):
    """Soft lines drawn over each other, the strongest wins. Line i holds the points start[i]:start[i+1], w = half width, a = strength."""
    H, W = img.shape
    for i in range(len(start)-1):
        for p in range(start[i], start[i+1]):
            r = 2.2*w[p]+1
            for yy in range(max(0, int(y[p]-r)), min(H, int(y[p]+r)+2)):
                for xx in range(int(x[p]-r), int(x[p]+r)+2):
                    if wrap: xi = xx % W
                    elif xx < 0 or xx >= W: continue
                    else: xi = xx
                    v = a[p]*np.exp(-((xx-x[p])**2+(yy-y[p])**2)/(w[p]*w[p]+.15))
                    if v > img[yy, xi]: img[yy, xi] = v


def vessels(img, seeds, step, bend, stop, branch, width, r=rng, pull=None):
    """Fine blood vessels: threads that wander round their way, split and thin out. seeds: x, y, direction, length, half width, strength. pull gives the way at a place."""
    X, Y, Wd, A, S = [], [], [], [], [0]; todo = [list(s) for s in seeds]; done = 0
    while todo and done < 3000:
        x, y, d, L, w, a = todo.pop(); n = int(L/step); turn = dev = 0.; way = d; xs = []; done += 1
        for i in range(n):
            turn = .93*turn-.010*dev+r.normal(0, bend); dev += turn; way += pull(x, y, way) if pull is not None else 0.; d = way+dev; x += np.cos(d)*step; y += np.sin(d)*step
            if stop(x, y): break
            t = i/n; xs.append((x, y, max(w*(1-.65*t), width), a*min(1, i/6)*(1-t**3)))
            if r.random() < branch*step and i > 8 and w > width*1.3: todo.append([x, y, d+r.choice([-1, 1])*r.uniform(.3, .9), (L-i*step)*r.uniform(.35, .85), w*(1-.65*t)*r.uniform(.55, .85), a*.85])
        if len(xs) > 4: q = np.array(xs); X.append(q[:, 0]); Y.append(q[:, 1]); Wd.append(q[:, 2]); A.append(q[:, 3]); S.append(S[-1]+len(q))
    if X: strokes(img, np.concatenate(X), np.concatenate(Y), np.concatenate(Wd), np.concatenate(A), np.array(S), False)
    return img


def iris(D, colour):
    """Threads in three layers, a wavy ring between the inner and the outer zone, holes, furrows, a dark root."""
    w, h = 4096, 1024; r = np.random.default_rng(3); th = (np.arange(w)+.5)/w*2*np.pi; rho = ((np.arange(h)+.5)/h)[:, None]; per = w/(2*np.pi)

    def wave(lo, hi):                                                 # one number per angle, closed round the circle, spread 1
        k = np.arange(lo, hi+1); a = r.normal(0, 1, len(k))/np.sqrt(k); return unit1((a[:, None]*np.cos(k[:, None]*th+r.uniform(0, 2*np.pi, len(k))[:, None])).sum(0))
    col = .285+.028*wave(2, 6)+.022*wave(12, 34)+.010*wave(50, 110); C_ = lambda a: col[(np.asarray(a)*per).astype(int) % w]
    # holes between the threads: large ones along the wavy ring, small ones at the root
    n1, n2 = 15, 22; ta = np.sort(r.uniform(0, 2*np.pi, n1)); holes = np.concatenate([np.stack([ta, C_(ta)+r.uniform(.05, .13, n1), r.uniform(.014, .055, n1), r.uniform(.030, .10, n1), r.uniform(.30, .85, n1)], 1), np.stack([r.uniform(0, 2*np.pi, n2), r.uniform(.80, .91, n2), r.uniform(.010, .026, n2), r.uniform(.02, .045, n2), r.uniform(.25, .7, n2)], 1)])
    hole = np.zeros((h, w), 'f4')
    for a, p, sa, sp_, s in holes: da = (th-a+np.pi) % (2*np.pi)-np.pi; q = np.abs(rho-p)/sp_; wide = sa*np.sqrt(np.clip(1-q**1.6, 0, 1)); hole = np.maximum(hole, s*(1-ss(np.abs(da)[None]/np.maximum(wide, 1e-4), .55, 1.12))*(q < 1))
    hole = blur(hole, 3.2)

    def threads(n, start, end, wander, half, strength, seed, seen=1.):
        q = np.random.default_rng(seed); X, Y, Wd, A, S = [], [], [], [], [0]
        for a0 in (np.arange(n)+q.uniform(-.45, .45, n))/n*2*np.pi:
            p0, p1 = start(a0, q), end(a0, q)
            if p1-p0 < .04: continue
            m = max(6, int((p1-p0)*h/2)); p = np.linspace(p0, p1, m); t = np.linspace(0, 1, m); a = a0+wander*(q.normal(0, 1)*np.sin(np.pi*t*q.uniform(.7, 1.6)+q.uniform(0, 6))+.45*q.normal(0, 1)*np.sin(np.pi*t*q.uniform(2.5, 5)+q.uniform(0, 6)))
            for ac, pc, sa, sp_, s in holes: da = (a-ac+np.pi) % (2*np.pi)-np.pi; near = np.abs(p-pc) < 2*sp_; a = a+np.where(near, np.where(da >= 0, 1, -1)*sa*.95*np.exp(-(da/(1.3*sa))**2)*np.exp(-((p-pc)/(.85*sp_))**2), 0)
            wd = half*np.exp(q.normal(0, .38)); X.append(a*per); Y.append(p*h); Wd.append(wd*(.75+.5*np.sin(np.pi*np.clip(t, .05, .95)))); A.append(strength(q)*np.minimum(1, np.minimum(t, 1-t)*12+.25)*(1-.25*q.random()*np.sin(9*t+q.uniform(0, 6))**2)); S.append(S[-1]+m)
        img = np.zeros((h, w), 'f4'); strokes(img, np.concatenate(X), np.concatenate(Y), np.concatenate(Wd), np.concatenate(A), np.array(S), True); return img
    ring = lambda j: (lambda a, q: C_(a)+q.uniform(-.05, .04)+j); top = threads(560, ring(0), lambda a, q: q.uniform(.62, 1.), .035, 5.2, lambda q: q.uniform(.35, 1.), 21); fine = threads(1500, lambda a, q: q.uniform(.2, .6), lambda a, q: q.uniform(.6, 1.), .02, 2.6, lambda q: q.uniform(.2, .8), 22); deep = threads(300, ring(-.02), lambda a, q: 1., .05, 12., lambda q: q.uniform(.4, 1.), 23); inner = threads(760, lambda a, q: q.uniform(.015, .05), lambda a, q: C_(a)+q.uniform(-.10, .03), .010, 3.4, lambda q: q.uniform(.25, .9), 24)
    zone = 1/(1+np.exp(-(rho-col)/.014)); edge = (bell((rho-col)/.024)+.35*bell((rho-col-.035)/.05))*np.clip(.75+.40*wave(8, 40), 0, 1.6); furrow = np.zeros((h, w), 'f4')
    for p in (.60, .70, .785, .865): a = p+.012*wave(2, 7)+.004*wave(10, 25); furrow += bell((rho-a)/.015)*np.clip(.45+.65*wave(2, 9), 0, 1)
    ruff = 1-ss(rho, .022+.007*np.clip(wave(35, 80), -1.5, 1.5), .042); cloud = noise(h, w, 60, r, True); grain = noise(h, w, 4, r, True); patch = noise(h, w, 190, r, True)
    t = .15+zone*(.25*top+.11*fine+.20*deep)+(1-zone)*(.11+.22*inner)+.24*edge+.05*cloud+.025*grain+.05*patch; t = t*(1-.42*hole*(1-.45*fine))*(1-.15*furrow)*(1-.35*ss(rho, .62, .95)); t = np.clip(t, 0, 1.1)
    stops = np.array([0, .18, .42, .68, 1.1]); cs = np.array([(.0075, .0030, .0015), (.030, .0105, .0040), (.088, .0330, .0100), (.205, .0870, .0260), (.400, .215, .0800)]); c = np.stack([np.interp(t, stops, cs[:, i]) for i in range(3)], -1); warm = np.clip(.5+.35*patch+.6*bell((rho-col-.04)/.10), 0, 1.4)[..., None]; c = c*(1+warm*np.array([.10, .02, -.12]))
    c *= (1-.90*ruff)[..., None]*(1-.88*ss(rho, .80+.015*wave(3, 9), .985))[..., None]; spots = np.zeros((h, w), 'f4'); m = 5; strokes(spots, r.uniform(0, w, m), r.uniform(.45, .8, m)*h, r.uniform(9, 19, m), r.uniform(.4, .9, m), np.arange(m+1), True); c *= 1-.65*spots[..., None]
    c *= linear(np.array(colour)/255)/c.mean((0, 1)); cv2.imwrite(f'{D}/iris.png', srgb(c)[..., ::-1])
    H = zone*(.045*top+.012*fine+.030*deep)+(1-zone)*(.022*inner-.012)+.075*edge-.060*hole-.014*furrow+.010*cloud-.05*ss(rho, .9, 1.)+.05*ruff; cv2.imwrite(f'{D}/iris_bump.png', (np.clip(blur(H.astype('f4'), 1.)/.4+.5, 0, 1)*65535).astype('u2'))
    n = 900; yy, xx = np.mgrid[0:n, 0:n]; q = (np.hypot(xx-n/2, yy-n/2)/(n/2)*6.3-1.7)/(6.3-1.7); a = np.arctan2(n/2-yy, xx-n/2) % (2*np.pi); look = cv2.remap(srgb(c)[..., ::-1], (a*per).astype('f4'), (np.clip(q, 0, .999)*h).astype('f4'), cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE); look[q < 0] = 0; look[q > 1] = 220; return look


def white(D):
    """Cream, not white: bluish next to the iris, pink and full of fine vessels toward the corners, redder where it runs under the lids."""
    S = 88; n = WIDE*S; r = np.random.default_rng(6); a = (np.arange(n)+.5)/S-WIDE/2; X, Z = np.meshgrid(a, -a); rr = np.hypot(X, Z); ns = lambda s: noise(n, n, s*S, r)
    c = np.ones((n, n, 3), 'f4')*np.array([.405, .343, .303], 'f4'); mix = lambda w_, t: np.add(c, np.clip(w_, 0, 1)[..., None]*(np.array(t, 'f4')-c), out=c); mix(.42*bell((rr-6.6)/.75), (.40, .42, .46)); mix(ss(np.abs(X), 7.2, 12)*(.42+.10*ns(.9)), (.42, .30, .25)); mix(.22*bell((np.abs(X)-8.8)/1.5)*bell((Z+.5)/2.2)*(1+.5*ns(.5)), (.47, .37, .24)); mix(.10+.06*ns(2.2), (.50, .38, .33)); c *= (1+.018*ns(1.3)+.014*ns(.25))[..., None]
    def pull(x, y, d):
        u, v = x/S-WIDE/2, WIDE/2-y/S; q = np.hypot(u, v); go = np.arctan2(v, -u); e = (go-d+np.pi) % (2*np.pi)-np.pi; side = (go+np.pi/2*np.sign(np.sin(d-go)+1e-9)-d+np.pi) % (2*np.pi)-np.pi; k = 1-ss(q, 7.0, 8.4); return .004*e*(1-k)+.02*side*k
    stop = lambda m: lambda x, y: not (0 < x < n and 0 < y < n) or np.hypot(x-n/2, y-n/2) < m*S
    def seeds(k, wd, st, L):
        out = []
        for i in range(k): s = r.choice([-1, 1]); q = r.uniform(-1, 1); x, z = (r.uniform(9.8, 13) if s > 0 else -r.uniform(8.6, 11.5), 5.2*q) if i % 5 else (9*q, s*r.uniform(8.5, 11)); out.append(((x+WIDE/2)*S, (WIDE/2-z)*S, np.arctan2(z, -x)+r.normal(0, .35), r.uniform(*L)*S, r.uniform(*wd)*S, r.uniform(*st)))
        return out
    v = vessels(np.zeros((n, n), 'f4'), seeds(84, (.022, .055), (.45, 1.), (3.5, 8)), 2., .022, stop(6.75), .0026, .010*S, r, pull); hair = vessels(np.zeros((n, n), 'f4'), seeds(240, (.011, .019), (.3, .8), (1.5, 6)), 2., .030, stop(6.5), .003, .008*S, r, pull); dp = blur(vessels(np.zeros((n, n), 'f4'), seeds(20, (.07, .13), (.5, 1.), (3, 6)), 3., .016, stop(7.3), .0012, .05*S, r, pull), 6)
    lose = np.clip(.80+.45*ns(.7), .2, 1.1)*(.45+.55*ss(rr, 6.6, 8.8)); c *= 1-(blur(v, 1.3)*lose)[..., None]*np.array([.08, .31, .33]); c *= 1-(blur(hair, .9)*lose)[..., None]*np.array([.05, .25, .25]); c *= 1-(dp*(.4+.6*ss(rr, 7, 10)))[..., None]*np.array([.17, .22, .12])
    mix(.55*ss(np.abs(Z)+.25*ns(.8), 4.5, 8.5), (.50, .25, .20)); mix(.8*(1-ss(X+.3*ns(.6), -13, -8.5)), (.30, .11, .085)); mix(.5*ss(X+.3*ns(.6), 10.5, 14.5), (.37, .16, .12))
    c = srgb(c)[..., ::-1]; cv2.imwrite(f'{D}/eye_white.png', c); return cv2.resize(c, (900, 900), interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('folder'); a.add_argument('--iris', nargs=3, type=float, default=(92, 58, 30), metavar=('R', 'G', 'B')); a = a.parse_args(); Path(a.folder).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(f'{a.folder}/look.jpg', np.hstack([iris(a.folder, a.iris), white(a.folder)])); print('iris.png, iris_bump.png, eye_white.png and look.jpg in', a.folder)
