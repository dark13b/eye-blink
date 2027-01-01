"""timing.py : how far the lids are shut at any moment. Needs nothing but Python.

    python timing.py [pictures per second]      prints the closure of one blink picture by picture (default 30 and 60) and checks it

Closing 80 ms, shut 50 ms, opening 150 ms and slowing down. Measured on people (Kwon 2013): 76 ms closing, 58 ms shut, 97 % open again after 299 ms; here it is 284 ms.
"""
import math
import sys

CLOSE, HOLD, OPEN = .08, .05, 35.       # seconds, seconds, speed of opening
EVERY, SPREAD = 3.5, 1.6                # a blink every 3.5 s, begun up to 1.6 s late: 17 blinks a minute, 2 to 5 s apart, never at an even beat


def closure(t):
    """0 = open, 1 = shut, t seconds after the blink began."""
    if t <= CLOSE+HOLD: s = min(max(t/CLOSE, 0), 1); return s*s*(3-2*s)
    u = OPEN*(t-CLOSE-HOLD); return (1+u)*math.exp(-u)


def begin(k):
    """Second at which blink number k begins; the same on every run."""
    s = math.sin(12.9898*k)*43758.5453; return EVERY*k+SPREAD*(s-math.floor(s))


def lids(time):
    """Closure at a moment of the whole clip."""
    k = math.floor(time/EVERY); k -= time < begin(k); return closure(time-begin(k))


half = lambda c: 4*c*(1-c)              # weight of the half-way shape that belongs to closure c

if __name__ == '__main__':
    for fps in [float(x) for x in sys.argv[1:]] or [30., 60.]:
        print(f'{fps:g} pictures a second:', ' '.join(f'{closure(i/fps):.2f}' for i in range(int(.42*fps)+1)))
        worst = min(max(closure(p/200/fps+i/fps) for i in range(int(fps))) for p in range(200)); print(f'  the most shut picture of a blink is at least {worst*100:.0f} % shut, wherever the blink begins between two pictures')
        assert fps < 24 or worst > .99, 'the lids are not shut long enough for this picture rate'
    gaps = [begin(k+1)-begin(k) for k in range(2000)]; print(f'gaps between blinks {min(gaps):.1f} to {max(gaps):.1f} s, {60/EVERY:.0f} a minute')
    assert closure(0) == 0 and closure(.1) == 1 and closure(1) < 1e-6 and max(lids(t/100) for t in range(1000)) == 1
