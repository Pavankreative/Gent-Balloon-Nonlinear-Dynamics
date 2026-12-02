#!/usr/bin/env python3
"""Run: python upgrade_all.py [--out DIR]. Requires numpy, scipy >= 1.12, sympy, matplotlib.

Equation (11) has unit radial mass and electrical force 2 V(t)^2 x^3. A fifth
power is incompatible with the specified voltage energy -V(t)^2 x^4/2.
All variables are dimensionless. The two centres share a single separating saddle.
Time zero on each homoclinic is its turn. Outputs go to physical_results by default.
VAC > Vcrit gives simple zeros of the first-order Melnikov function. Vretained
uses the quadratic voltage harmonic on the unperturbed loop. Direct simulations
use the full squared voltage. The load and frequency grids follow runA/runB.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import sympy as sp
from scipy.integrate import cumulative_simpson, quad, simpson, solve_ivp
from scipy.optimize import brentq, newton

JM, P, DC, ZETA, OMEGA = 30., 1.20, .10, .05, 1.
FREQ = np.linspace(.30, 3., 55)
PG, VG = np.linspace(.95, 1.45, 11), np.linspace(0., .20, 9)
COLORS = ("#176593", "#ae462d")


def invariant(x):
    return 2*x**2 + x**-4 - 3


def g(x):
    return 2*(x - x**-5)/(1 - invariant(x)/JM)


def dg(x):
    q = 1 - invariant(x)/JM
    return 2*(1 + 5*x**-6)/q + 2*g(x)**2/JM


def U(x, p=P, v=DC):
    return -JM/2*np.log1p(-invariant(x)/JM) - p*x**3/3 - v**2*x**4/2


def force(x, p=P, v=DC):
    return p*x*x + 2*v*v*x**3 - g(x)


def slope(x, p=P, v=DC):
    return 2*p*x + 6*v*v*x*x - dg(x)


def pressure(x, v):
    return g(x)/x**2 - 2*v*v*x


def root(f, a, b):
    return brentq(f, a, b, xtol=1e-15, rtol=1e-15)


LOCK = tuple(root(lambda x: invariant(x)-JM, *ab) for ab in ((.1, 1.), (1., 8.)))
GRID = np.linspace(LOCK[0]+1e-7, LOCK[1]-1e-7, 1201)


def roots_on(f, grid):
    y = f(grid)
    hits = np.flatnonzero(np.signbit(y[1:]) != np.signbit(y[:-1]))
    return np.array([root(f, grid[i], grid[i+1]) for i in hits])


def folds(v):
    return roots_on(lambda x: dg(x)/x**2 - 2*g(x)/x**3 - 2*v*v, GRID)


def geometry(p, v):
    eq = roots_on(lambda x: force(x, p, v), GRID)
    if len(eq) != 3 or not np.array_equal(np.sign(slope(eq,p,v)), [-1,1,-1]):
        return eq, ()
    left, saddle, right = eq
    level = lambda x: U(x,p,v) - U(saddle,p,v)
    turns = root(level, GRID[0], left), root(level, right, GRID[-1])
    return eq, turns


def check_potential():
    x, j, p, v = sp.symbols("x j p v", positive=True)
    q = 1 - (2*x**2 + x**-4 - 3)/j
    pot = -j*sp.log(q)/2 - p*x**3/3 - v**2*x**4/2
    static = p + 2*v**2*x - 2*(x - x**-5)/(q*x**2)
    if sp.cancel(sp.diff(pot,x) + x**2*static) != 0:
        raise ArithmeticError("Symbolic energy-force identity failed")
    xs = np.linspace(1.05, 3.9, 4000)
    err = np.max(abs(U(xs+1e-24j).imag/1e-24 + force(xs)))
    hs = 10.**-np.arange(2, 9)
    fd = [np.max(abs((U(xs+h)-U(xs-h))/(2*h) + force(xs))) for h in hs]
    iq = max(abs(U(z)-U(1.1) + quad(force,1.1,z,epsabs=2e-13,epsrel=2e-13)[0])
             for z in np.linspace(1.1, 3.9, 60))
    if max(err,iq) > 1e-12:
        raise ArithmeticError(f"Energy check failed: complex step {err:g}, quadrature {iq:g}")
    return hs, fd, err, iq


@dataclass
class Loop:
    s: float
    k: float
    seed: float
    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    d: float
    d_rk: float
    drift: float

    def coefficient(self, omega):
        w = np.atleast_1d(omega)
        tail = 2*self.s**3*self.k*self.seed*np.imag(np.exp(1j*w*self.t[0])/(self.k+1j*w))
        return 2*simpson(self.x**3*self.u*np.sin(w[:,None]*self.t), x=self.t, axis=1) + tail


def loop(p, v, s, turn):
    """Shoot outwards to the first velocity zero; reflect about that event."""
    a = turn - s
    k = np.sqrt(slope(s,p,v))
    b = np.copysign(1e-6, a)
    def rhs(t, y):
        x, u, _ = y
        return u, force(x,p,v), u*u
    def at_turn(t, y): return y[1]
    at_turn.terminal, at_turn.direction = True, -np.sign(a)
    sol = solve_ivp(rhs, (0,40/k), (s+b,k*b,0), method="DOP853", events=at_turn,
                    dense_output=True, rtol=2e-13, atol=2e-15, max_step=.30)
    if not sol.success or not len(sol.t_events[0]):
        raise ArithmeticError(f"Missing manifold turn at P={p:g}, DC={v:g}")
    T = sol.t_events[0][0]
    t = np.linspace(0, T, max(513, 2*int(np.ceil(T/.04))+1))
    x, u, action = sol.sol(t)
    d_rk = 2*action[-1] + k*b*b
    energy = U(s,p,v)
    def speed(z): return np.sqrt(max(0., 2*(energy-U(z,p,v))))
    d = 2*quad(speed, min(s,turn), max(s,turn), epsabs=2e-13, epsrel=2e-13)[0]
    drift = np.max(abs(u*u/2 + U(x,p,v)-energy))
    if abs(d-d_rk) > 2e-9*d + 1e-13 or abs(x[-1]-turn) > 2e-8:
        raise ArithmeticError(f"Manifold and energy routes disagree at P={p:g}, DC={v:g}")
    return Loop(s, k, b, t-T, x, u, d, d_rk, drift)


def energy_coefficient(s, turn, w):
    """Independent nominal Fourier quadrature with x = s + (turn-s) sech(q)^2."""
    q = np.linspace(0, 12, 8193)
    a = turn-s
    b, z = a/np.cosh(q)**2, -a*np.tanh(q)**2   # x-s and x-turn
    x = s+b
    gap = U(s)-U(x)
    fpp = lambda y: slope(y+1e-24j).imag/1e-24
    gap = np.where(abs(b)<2e-5, b*b*(slope(s)/2 + b*fpp(s)/6), gap)
    gap = np.where(abs(z)<2e-5, z*(force(turn)+z*(slope(turn)/2+z*fpp(turn)/6)), gap)
    dx = -2*b*np.tanh(q)
    dt = np.empty_like(q)
    dt[0] = np.sqrt(2*abs(a/force(turn)))
    dt[1:] = abs(dx[1:])/np.sqrt(2*gap[1:])
    t = cumulative_simpson(dt, x=q, initial=0)
    k = np.sqrt(slope(s))
    tail = -2*s**3*k*b[-1]*np.imag(np.exp(1j*w*t[-1])/(k-1j*w))
    return 2*simpson(x**3*dx*np.sin(w[:,None]*t), x=q, axis=1) + tail


def two_harmonic(loss, a, b):
    """Threshold for a V sin(theta)+b V^2 sin(2 theta), on the DC orbit."""
    a, b = abs(a), abs(b)
    if not a: return np.sqrt(loss/b) if b else np.inf
    if not b: return loss/a
    def balance(v):
        if v == 0: return -loss
        A, B = a*v, b*v*v
        c = 4*B/(A + np.hypot(A, np.sqrt(32.)*B))
        return np.sqrt(1-c*c)*(A+2*B*c)-loss
    return root(balance, 0., min(loss/a,np.sqrt(loss/b))*(1+1e-12))


def spectrum(o, dc, omega):
    c1, c2 = np.split(o.coefficient(np.r_[omega, 2*omega]), 2)
    a = 4*dc*c1
    first = np.divide(ZETA*o.d, abs(a), out=np.full_like(a,np.inf), where=a!=0)
    retained = np.array([two_harmonic(ZETA*o.d, u, b) for u,b in zip(a,c2)])
    return c1, c2, first, retained


def load_sweep(out, nominal):
    cases = []
    iw = int(np.argmin(abs(FREQ-OMEGA)))
    print("Pressure/voltage grid: each entry is P(Vcrit_L,Vcrit_R) at Omega=1; inf = no linear coupling.")
    with (out/"sweeps.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow("P DC n_eq eq1 eq2 eq3 loop turn D_quad D_RK Omega C1 C2 M_offset M1_per_VAC Vcrit Vretained".split())
        for v in VG:
            band = np.sort(pressure(folds(v),v))
            entries = []
            for p in PG:
                eq, turns = geometry(p,v)
                inside = len(band)==2 and band[0]<p<band[1]
                cases.append((p,v,len(eq),bool(turns),inside))
                base = [p,v,len(eq),*eq,*[""]*(3-len(eq))]
                if not turns:
                    wr.writerow(base+[""]*11)
                    continue
                both = []
                for i,turn in enumerate(turns):
                    o = nominal[i] if (abs(p-P)+abs(v-DC)<1e-14) else loop(p,v,eq[1],turn)
                    c1, c2, first, second = spectrum(o,v,FREQ)
                    prefix = base+["LR"[i],turn,o.d,o.d_rk]
                    for w,c,b,u,z in zip(FREQ,c1,c2,first,second):
                        wr.writerow(prefix+[w,c,b,-ZETA*o.d,4*v*c,u,z])
                    both.append(first[iw])
                entries.append(f"{p:.2f}({both[0]:.5g},{both[1]:.5g})")
            print(f"  DC={v:.3f}  "+"  ".join(entries))
    mismatch = sum(eight!=inside for _,_,_,eight,inside in cases)
    print(f"  {sum(c[2]==3 for c in cases)} three-root, {sum(c[3] for c in cases)} figure-eight"
          f" / {len(cases)} pairs; fold-band mismatches={mismatch}")
    if mismatch: raise ArithmeticError("Load-grid classification disagrees with fold envelope")
    return cases


def report(eq, turns, orbits, spec, checks):
    _, fd, err, iq = checks
    print(f"Gent sphere | Jm={JM:g} P={P:g} DC={DC:g} zeta={ZETA:g} | lock=({LOCK[0]:.10f},{LOCK[1]:.10f})")
    print(f"U'+F: symbolic 0; complex-step max {err:.3e} (4000 stretches); energy quadrature max {iq:.3e}")
    print("  central differences h=1e-2 ... 1e-8: "+" ".join(f"{e:.2e}" for e in fd))
    for tag,x in zip(("centre L","saddle s","centre R"),eq):
        k = slope(x)
        ev = (-ZETA + np.array([1,-1])*np.sqrt(complex(ZETA**2+4*k)))/2
        rn = newton(force,x+.005,fprime=slope,tol=1e-14)
        print(f"  {tag:8s} {x:.12f}  |F|={abs(force(x)):.1e}  F'={k:.9f}  "
              f"eig=({ev[0]:.7g},{ev[1]:.7g})  |Newton-Brent|={abs(rn-x):.1e}")
    print(f"  U_s={U(eq[1]):.12f}; barrier heights L,R = {U(eq[1])-U(eq[0]):.10f}, {U(eq[1])-U(eq[2]):.10f}")
    ws = np.r_[FREQ,2*FREQ]
    i = int(np.argmin(abs(FREQ-OMEGA)))
    nodes = []
    phase = np.linspace(0,2*np.pi,131073)
    for name,o,tp,(c,b,v,z) in zip("LR",orbits,turns,spec):
        independent = energy_coefficient(o.s,tp,ws)
        dc = max(abs(np.r_[c,b]-independent))
        if dc>2e-8: raise ArithmeticError(f"Independent Fourier quadrature failed on {name}: {dc:g}")
        phase_err = abs(np.max(4*DC*z[i]*c[i]*np.sin(phase)+z[i]**2*b[i]*np.sin(2*phase))-ZETA*o.d)
        j = np.argmin(v)
        fn = lambda w: o.coefficient(w)[0]
        zeros = [root(fn,FREQ[jj],FREQ[jj+1]) for jj in np.flatnonzero(c[:-1]*c[1:]<0)]
        nodes.append(zeros)
        print(f"  {name} turn={tp:.12f}  |RK-turn|={abs(tp-o.x[-1]):.1e}  D_quad={o.d:.12f}  "
              f"D_RK8={o.d_rk:.12f}  rel={abs(o.d_rk/o.d-1):.1e}  max|H-Hs|={o.drift:.1e}")
        print(f"    Omega=1: C1={c[i]:.10f} C2={b[i]:.10f} Vcrit={v[i]:.10f} Vretained={z[i]:.10f}"
              f"  harmonic ratio={v[i]*abs(b[i])/(2*DC*abs(c[i])):.6g}  phase check={phase_err:.1e}")
        print(f"    M1(theta) = {-ZETA*o.d:.10f} {4*DC*c[i]:+.10f} VAC sin(theta)")
        print(f"    min-grid Vcrit={v[j]:.9f} at {FREQ[j]:.2f}; min-grid |C1|={min(abs(c)):.6g};"
              f" max |C_RK-C_energy|={dc:.2e}; bracketed C1 zeros={','.join(f'{w:.8f}' for w in zeros) or 'none'}")
    print("First-order Melnikov M(theta)=-zeta*D + 4*DC*VAC*C1*sin(theta), theta = drive phase lag at turn.")
    print("Vretained adds VAC^2*C2*sin(2 theta) on the DC orbit. At DC=0 the leading balance is zeta=O(VAC^2).")
    print("The constant quadratic term integrates to [lambda^4/4] at the two saddle endpoints, hence zero.")
    print(" Omega       C_L        C_R     Vcrit_L     Vcrit_R   |   Omega       C_L        C_R     Vcrit_L     Vcrit_R")
    def line(j):
        return f"{FREQ[j]:5.2f} {spec[0][0][j]:10.5g} {spec[1][0][j]:10.5g} {spec[0][2][j]:11.6g} {spec[1][2][j]:11.6g}"
    half = (len(FREQ)+1)//2
    for j in range(half):
        print(line(j) + ("   |   "+line(j+half) if j+half<len(FREQ) else ""))
    def ordering(w):
        return orbits[0].d*abs(orbits[1].coefficient(w)[0])-orbits[1].d*abs(orbits[0].coefficient(w)[0])
    diff = spec[0][2]-spec[1][2]
    for j in np.flatnonzero(diff[:-1]*diff[1:]<0):
        print(f"  Equal first-order thresholds at Omega={root(ordering,FREQ[j],FREQ[j+1]):.9f}")
    fold = folds(DC)
    vc = root(lambda v: pressure(folds(v)[0],v)-P,VG[0],VG[-1])
    print(f"  DC={DC:g}: open pressure window ({pressure(fold[1],DC):.9f},{pressure(fold[0],DC):.9f}),"
          f" at stretches {fold[1]:.9f}, {fold[0]:.9f}; P={P:g}: upper DC fold={vc:.9f} at {folds(vc)[0]:.9f}")
    return nodes


def save(fig, out, n):
    fig.savefig(out/f"fig{n}.png", dpi=360, facecolor="white")
    plt.close(fig)


def basic_figures(out, eq, turns, orbits, spec, cases, checks, nodes):
    xs = np.linspace(turns[0]-.07,turns[1]+.14,1001)
    fig,(a,b) = plt.subplots(1,2,figsize=(7.2,3.0))
    lo,hi = np.sort(pressure(folds(DC),DC))
    a.axhspan(lo,hi,color="#dfe9ed",label="Three-equilibrium window")
    a.plot(xs,pressure(xs,DC),color="#232f36")
    a.axhline(P,color=".35",ls="--",lw=.9,label="Nominal pressure")
    b.plot(xs,U(xs)-U(eq[1]),color="#232f36")
    b.axhline(0,color=".55",lw=.8)
    for j,x in enumerate(eq):
        for ax,y in ((a,P),(b,U(x)-U(eq[1]))):
            ax.plot(x,y,"s" if j==1 else "o",color="#222222",ms=4)
    b.plot(turns,[0,0],"^",color=COLORS[0],label="Homoclinic turns")
    a.set(xlabel=r"Stretch $\lambda$",ylabel="Equilibrium pressure",title="(a)  Static balance",ylim=(.9,1.5))
    b.set(xlabel=r"Stretch $\lambda$",ylabel=r"$U(\lambda)-U(\lambda_s)$",title="(b)  Saddle energy level")
    a.legend(loc="lower right",fontsize=7); b.legend(); save(fig,out,1)
    fig,a = plt.subplots(figsize=(5.5,3.3))
    for name,o,color in zip("LR",orbits,COLORS):
        a.plot(np.r_[o.x,o.x[::-1]],np.r_[o.u,-o.u[::-1]],color=color,label=f"Loop {name}")
    a.plot(eq[[0,2]],[0,0],"ko",ms=4); a.plot(eq[1],0,"ks",ms=5)
    a.set(xlabel=r"Stretch $\lambda$",ylabel=r"Radial stretch rate $\dot\lambda$")
    a.legend(); save(fig,out,2)
    fig,a = plt.subplots(figsize=(5.6,3.3))
    for name,o,z,zeros,color in zip("LR",orbits,spec,nodes,COLORS):
        extra = [w+delta for w in zeros for delta in (-.005,-.001,0,.001,.005)]
        w = np.unique(np.r_[np.linspace(FREQ[0],FREQ[-1],217),extra])
        c = abs(o.coefficient(w))
        vc = np.divide(ZETA*o.d,4*DC*c,out=np.full_like(c,np.nan),where=c>0)
        for zero in zeros:
            vc[w==zero] = np.nan
            a.axvline(zero,color=color,lw=.9,ls=":",label=f"{name} forcing zero")
        a.semilogy(w,vc,color=color,label=f"Loop {name}"); a.plot(FREQ,z[2],".",color=color,ms=2.7)
    a.axvline(OMEGA,color=".65",ls="--",lw=.8)
    a.set(xlabel=r"Drive frequency $\Omega$",ylabel=r"First-order $V_{\rm AC,crit}$")
    a.legend(); save(fig,out,3)
    fig,a = plt.subplots(figsize=(5.6,3.4))
    volt = np.linspace(VG[0],VG[-1],201)
    bounds = np.array([np.sort(pressure(folds(v),v)) for v in volt])
    a.fill_betweenx(volt,*bounds.T,color="#dfe9ed"); a.plot(bounds,volt,color=".35",lw=.9)
    for flag,marker,col,label in ((True,"o",COLORS[0],"Figure-eight"),(False,"x",".55","Single well")):
        a.scatter(*np.array([(p,v) for p,v,_,f,_ in cases if f==flag]).T,marker=marker,color=col,s=14,label=label)
    a.plot(P,DC,"*",color=COLORS[1],ms=11,label="Nominal",mec="white",mew=.5)
    a.set(xlabel=r"Pressure $P_{\rm nd}$",ylabel=r"Bias voltage $V_{\rm DC}$",xlim=(.93,1.47),ylim=(-.008,.208))
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=8); save(fig,out,4)
    hs,fd,err,_ = checks
    fig,a = plt.subplots(figsize=(5.3,3.1))
    a.loglog(hs,fd,"o-",color=COLORS[0],ms=4,label="Central difference")
    a.loglog(hs[:4],.2*fd[0]*(hs[:4]/hs[0])**2,ls=":",color=".35",label=r"$O(h^2)$")
    a.axhline(max(err,np.finfo(float).eps),ls="--",color=COLORS[1],label="Complex step")
    a.set(xlabel="Central-difference step h",ylabel=r"$\max|U^\prime+F|$")
    a.legend(); save(fig,out,5)


def flights(eq, side, w, vac, h, phase, periods, fine, trace=False):
    """Independent launches advanced in small blocks; each has two directed events."""
    centre, target, direction = eq[2*side], eq[2-2*side], 1-2*side
    n, period = len(h), 2*np.pi/w
    barrier = U(eq[1])-U(centre)
    y0 = np.r_[np.full(n,centre), direction*np.sqrt(2*barrier*h)]
    def rhs(t,y):
        x,u = y[:n],y[n:]
        return np.concatenate((u,force(x,P,DC+vac*np.cos(w*t+phase))-ZETA*u))
    def section(i,level):
        def passage(t,y): return y[i]-level
        passage.direction = direction
        return passage
    events = [section(i,level) for level in (eq[1],target) for i in range(n)]
    tol = 5e-11 if fine else 2e-9
    step = min(.5,period/24)/(2 if fine else 1)
    sol = solve_ivp(rhs,(0,periods*period),y0,method="DOP853",events=events,dense_output=trace,
                    rtol=tol,atol=tol/100,max_step=step)
    if not sol.success or not np.all((LOCK[0]<sol.y[:n]) & (sol.y[:n]<LOCK[1])):
        raise ArithmeticError(f"Driven orbit failed or left the Gent domain: {sol.message}")
    hits = np.array([e[0] if e.size else np.nan for e in sol.t_events]).reshape(2,n)
    if np.any(np.isfinite(hits[1]) & (~np.isfinite(hits[0]) | (hits[0]>hits[1]))):
        raise ArithmeticError("Opposite centre reached without an earlier DC-saddle crossing")
    if not trace: return hits, None
    stop = hits[1,0] if np.isfinite(hits[1,0]) else sol.t[-1]
    t = np.linspace(0,stop,max(80,int(18*stop)+1))
    return hits, (t/period,sol.sol(t)[0])


def transport_figure(out, eq, orbits, n, periods):
    h, phi = np.meshgrid((np.arange(n)+.5)/n, 2*np.pi*np.arange(n)/n, indexing="ij")
    h, phi = h.ravel(), phi.ravel()
    count = len(h)
    samples = [int(.9*n)*n+j for j in (0,round(3*n/8))]
    phase_pair = phi[samples[1]]/(2*np.pi)
    palette = ("#eef0ee",*COLORS,"#704576","#242628")
    fig = plt.figure(figsize=(10,8.4))
    grid = fig.add_gridspec(6,3,height_ratios=[1.3,1,1.3,1,.18,.18])
    traces = []
    fig.suptitle(f"Interwell first passage over {periods:g} drive cycles  ·  traces at h = {h[samples[0]]:.4g}",fontsize=12)
    print(f"Driven RK8: {n} energy fractions x {n} phases per origin; {periods:g} drive periods;"
          f" trace h={h[samples[0]]:.5f}, phase/(2pi)=0 and {phase_pair:.5g}.")
    print("  Launch at each DC centre toward the saddle; h = initial kinetic energy / DC barrier height.")
    print("  Voltages I,II,III = low/4, sqrt(low*high), 3*high for the two local thresholds.")
    print("  Counts confirmed at two tolerances. Exit = first arrival at the opposite DC centre.")
    with (out/"transport.csv").open("w",newline="") as f:
        wr = csv.writer(f)
        wr.writerow("Omega VAC regime origin h phase_rad horizon t_saddle t_opposite t_saddle_fine t_opposite_fine".split())
        for row,w in enumerate((OMEGA,FREQ[0])):
            vl,vr = [spectrum(o,DC,np.array([w]))[2][0] for o in orbits]
            low,high = sorted((vl,vr))
            print(f"  Omega={w:g} Vcrit_L={vl:.9f} Vcrit_R={vr:.9f} lower loop={'L' if vl<vr else 'R'}")
            for col,vac in enumerate((low/4,np.sqrt(low*high),3*high)):
                tag = ("I","II","III")[col]
                a = fig.add_subplot(grid[2*row,col]); traces.append(a)
                b = fig.add_subplot(grid[2*row+1,col])
                a.axhline(eq[1],color=".45",ls=":",lw=.85)
                times = np.empty((2,2,2,count))  # tolerance, origin, event, launch
                for side in range(2):
                    for k in range(0,count,48):
                        block = slice(k,min(k+48,count))
                        for level in range(2):
                            times[level,side,:,block],_ = flights(eq,side,w,vac,h[block],phi[block],periods,level)
                    for i in range(count):
                        vals = times[:,side,:,i].ravel()
                        wr.writerow([w,vac,tag,"LR"[side],h[i],phi[i],periods*2*np.pi/w,
                                     *[t if np.isfinite(t) else "" for t in vals]])
                    for i,style in zip(samples,("-","--")):
                        hit,(t,x) = flights(eq,side,w,vac,h[i:i+1],phi[i:i+1],periods,True,True)
                        if not np.array_equal(np.isfinite(hit[:,0]),np.isfinite(times[1,side,:,i])):
                            raise ArithmeticError("Illustrated launch disagrees with its batched classification")
                        a.plot(t,x,color=COLORS[side],ls=style,lw=1.)
                        if np.isfinite(hit[1,0]): a.plot(t[-1],x[-1],"o",color=COLORS[side],ms=3.5)
                hit = np.isfinite(times)
                both = hit[0] & hit[1]
                passes = both.sum(axis=-1)
                disputed = (hit[0]!=hit[1]).any(axis=(0,1))
                state = both[0,1].astype(int) + 2*both[1,1].astype(int)
                state[disputed] = 4
                state = state.reshape(n,n)
                agreement = abs(times[0][both]-times[1][both]) * w/(2*np.pi)
                delta = np.max(agreement,initial=0.)
                a.set(title=rf"({chr(97+3*row+col)})  $\Omega={w:g}$    {tag}    $V_{{\rm AC}}={vac:.5f}$",
                      xlabel="Drive cycles",xlim=(0,periods))
                if col==0: a.set_ylabel(r"Stretch $\lambda$")
                b.imshow(np.c_[state,state[:,0]],origin="lower",cmap=ListedColormap(palette),
                         interpolation="nearest",aspect="auto",vmin=-.5,vmax=4.5,
                         extent=(-.5/n,1+.5/n,0,1))
                b.set(xlim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],xlabel=r"Drive phase $\phi/(2\pi)$",
                      title=f"L→R {passes[0,1]}/{count}     R→L {passes[1,1]}/{count}")
                if col==0: b.set_ylabel("Energy fraction h")
                print(f"    {tag:3s} VAC={vac:.9f}  DC-saddle(L,R)={tuple(map(int,passes[:,0]))} "
                      f"opposite-centre(L->R,R->L)={tuple(map(int,passes[:,1]))}/{count} per origin; "
                      f"paired [L only,R only,both]={[int(np.sum(state==z)) for z in (1,2,3)]}; "
                      f"unresolved pairs={sum(disputed)}; max event shift={delta:.2e} cycles",flush=True)
    ymin,ymax = min(a.get_ylim()[0] for a in traces),max(a.get_ylim()[1] for a in traces)
    for a in traces: a.set_ylim(ymin,ymax)
    keys = [Line2D([],[],color=c,label=f"{k} start") for k,c in zip("LR",COLORS)]
    keys += [Line2D([],[],color=".25",ls=ls,label=label) for ls,label in
             (("-",r"$\phi=0$"),("--",rf"$\phi/(2\pi)={phase_pair:.3g}$"),(":","DC saddle"))]
    keys.append(Line2D([],[],color=".25",ls="",marker="o",ms=4,label="First opposite-centre arrival"))
    mkeys = [Patch(color=c,label=s) for c,s in zip(palette,("Neither","L→R","R→L","Both launches","Unresolved"))]
    for j,handles in enumerate((keys,mkeys)):
        foot = fig.add_subplot(grid[4+j,:]); foot.axis("off")
        foot.legend(handles=handles,loc="center",ncol=len(handles),fontsize=8)
    save(fig,out,6)
    print("  Maps measure finite-time transport on the sampled launch sections. Asymptotic basin fractality is untested.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("physical_results"))
    parser.add_argument("--grid",type=int,default=16,help="Number of energy and phase samples per axis")
    parser.add_argument("--periods",type=int,default=12,help="Forcing periods for direct trajectories")
    opt = parser.parse_args()
    if opt.grid<4 or opt.periods<1: parser.error("use grid >= 4 and periods >= 1")
    opt.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.titlesize":9,"axes.titlelocation":"left","axes.spines.top":False,
                         "axes.spines.right":False,"legend.frameon":False,"figure.constrained_layout.use":True})
    checks = check_potential()
    eq,turns = geometry(P,DC)
    orbits = [loop(P,DC,eq[1],tp) for tp in turns]
    spec = [spectrum(o,DC,FREQ) for o in orbits]
    nodes = report(eq,turns,orbits,spec,checks)
    with TemporaryDirectory(dir=opt.out) as tmp:
        out = Path(tmp)
        cases = load_sweep(out,orbits)
        basic_figures(out,eq,turns,orbits,spec,cases,checks,nodes)
        transport_figure(out,eq,orbits,opt.grid,opt.periods)
        for file in out.iterdir(): file.replace(opt.out/file.name)
    print(f"Saved fig1.png through fig6.png, sweeps.csv and transport.csv in {opt.out.resolve()}")


if __name__ == "__main__":
    main()
