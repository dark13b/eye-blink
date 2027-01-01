"""pupil.py : how wide the pupil is at every moment, from the light that reaches the eye.

    python pupil.py            checks the numbers against the published ones and prints the plan of the film of real_film.py

Light to pupil: Pamplona, Oliveira, Baranoski 2009 (ACM TOG 28-4, 106), equations 1, 2, 15 to 17, R = .4 Hz. Their S = 600 fits their two subjects; 900 is used here, see below.
    resting size   D = 4.9 - 3 tanh(.4 (log10 L - .5))  mm, L in blondels
    delay          253 - 14 ln(fL) + 70 R - 29 R ln(fL) ms, fL = .0929 L
    movement       dM/dt = 5.2 - .45 ln(flux/4.8118e-10) - 2.3026 M, M = atanh((D - 4.9)/3), dilating three times slower
Ordinary blink: Yoo et al. 2021 (PLoS ONE 16-12, e0261463): starts .3 s after it, -.2 mm at .9 s, back at 3 s.
The model starts at full speed at once, which looks like a jump. Muscle does not, so S is 900 and the result goes through a soft start
of .1 s. Both values are choices for the eye of the viewer, not measurements.
"""
import numpy as np
from timing import closure

LID = .003                                                       # share of the light that comes through a shut lid: .3 to .5 % of green, 5.6 to 9 % of red (Ando, Kripke 1996; Bierman, Figueiro, Rea 2011). Green counts most for the pupil
rest = lambda L: 4.9-3*np.tanh(.4*(np.log10(L)-.5))
delay = lambda L, R=.4: (253-14*np.log(.0929*L)+70*R-29*R*np.log(.0929*L))/1000


def after_blink(t):
    """mm that an ordinary blink takes away, t seconds after it."""
    u = np.clip((np.asarray(t, 'f8')-.3)/2.7, 0, 1); k = 2.; p = .6/2.7                   # peak at .9 s, zero at .3 and 3 s
    return -.2*(u/p)**k*np.clip((1-u)/(1-p), 0, 1)**(k*(1-p)/p)


def track(light, closed, seconds, blinks=(), hz=1000, S=900., start=None, soft=.1, seed=4):
    """light(t) in blondels in front of the eye, closed(t) from 0 to 1. Returns times and the diameter in mm for an average adult."""
    t = np.arange(int(round(seconds*hz)))/hz; L = np.array([light(x)*(1-closed(x)*(1-LID)) for x in t]); D = np.empty(len(t)); d = rest(L[0]) if start is None else start
    area = np.pi/4*d*d
    for i in range(len(t)):
        j = max(0, i-int(round(delay(L[i])*hz))); flux = L[j]*1e-6*np.pi/4*(D[j] if i else d)**2; M = np.arctanh(np.clip((d-4.9)/3, -.999, .999)); dM = 5.2-.45*np.log(flux/4.8118e-10)-2.3026*M
        d = 4.9+3*np.tanh(M+dM*(1000/hz)/(S if dM < 0 else 3*S)); D[i] = d
    for _ in range(2):                                           # soft start and stop, twice a first order lag
        o = np.empty_like(D); o[0] = D[0]; a = 1-np.exp(-1/(hz*soft/2))
        for i in range(1, len(D)): o[i] = o[i-1]+a*(D[i]-o[i-1])
        D = o
    for b in blinks: D = D+after_blink(t-b)
    r = np.random.default_rng(seed); w = sum(np.sin(2*np.pi*f*t+r.uniform(0, 6.28))*g for f, g in ((.11, .35), (.19, .3), (.28, .25), (.9, .1)))
    return t, D+.08*w                                            # hippus: the pupil is never quite still


# ---- the film: seconds of film, how many times slower than life, how shut the eye is u seconds into the part
SLOW = 10; WINDOW = 600.                                         # light of a bright window, blondels
PLAN = ((.7, SLOW, lambda u: 1.), (2., SLOW, lambda u: closure(.13+u/SLOW)), (.4, 1, lambda u: 0.), (.43, 1, closure), (.57, 1, lambda u: 0.), (.43, 1, closure), (.4, 1, lambda u: 0.), (.17, SLOW, lambda u: 0.), (.8, SLOW, lambda u: closure(u/SLOW)), (.7, SLOW, lambda u: 1.))
LENGTH = sum(p[0] for p in PLAN)                                 # begins and ends on shut eyes, so it loops


def when(t):
    """Film time -> how shut the eyes are, and how many real seconds have passed."""
    real = 0.
    for d, slow, f in PLAN:
        if t < d: return min(max(f(t), 0.), 1.), real+t/slow
        t -= d; real += d/slow
    return 1., real


def plan(t):
    """Closure and pupil (mm) at the film times t. The pupil lives in real time. The eyes were shut for long, so it begins wide."""
    c, real = np.array([when(x) for x in t]).T; cf, rf = np.array([when(x) for x in np.arange(0, LENGTH, .002)]).T
    q, D = track(lambda x: WINDOW, lambda x: np.interp(x, rf, cf), real[-1]+.1, start=rest(WINDOW*LID)); return c, np.interp(real, q, D)


if __name__ == '__main__':
    assert abs(rest(1e-5)-7.8272) < 1e-3, rest(1e-5)             # number printed in the paper
    b = after_blink(np.arange(0, 4, .01)); assert abs(b.min()+.2) < 1e-6 and abs(b.argmin()*.01-.9) < .011 and b[:30].max() == 0 and b[300:].min() == 0
    on = 1.; lit = lambda t: 300. if t >= on else 1.; t, D = track(lit, lambda t: 0., 4.); v = np.gradient(D, t); s = t[np.argmax(v < -.5)]-on
    print(f'light goes from 1 to 300 blondels: {D[900]:.2f} mm, starts to shrink after {s*1000:.0f} ms, fastest {v.min():.1f} mm/s, {np.interp(on+1, t, D):.2f} mm after 1 s, {D[-1]:.2f} mm at the end (rest {rest(300.):.2f})')
    assert .17 < s < .35 and -8 < v.min() < -3 and abs(D[-1]-rest(300.)) < .35
    t2, D2 = track(lambda t: 300. if t < on else 1., lambda t: 0., 6.); v2 = np.gradient(D2, t2); print(f'and back to 1: fastest {v2.max():.1f} mm/s, {np.interp(on+1, t2, D2):.2f} mm after 1 s, {D2[-1]:.2f} mm after 5 s'); assert v2.max() < -.6*v.min()
    t = np.arange(0, LENGTH, 1/30); c, d = plan(t); print('film, every half second:', ', '.join(f'{x:.1f} s shut {100*y:.0f} % pupil {z:.1f} mm' for x, y, z in zip(t[::15], c[::15], d[::15]))); assert len(t) == 198 and c[0] == c[-1] == 1 and d[0] > 4.9 and d[150] < 3.6
    print('pupil ok')
