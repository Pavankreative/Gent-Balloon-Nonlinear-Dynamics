#!/usr/bin/env python3
"""Reproducible upgrade audit; NumPy/SciPy/Matplotlib only (plus stdlib).
Run: python ws_upgrade_verify.py --out ws_results [--grid 32 --cycles 96]
All thresholds/areas are numerical asymptotic predictions, not exact finite-forcing
results. Frequency searches are bounded. Damping at a forcing zero is scaled
zeta = delta*a**2; no full second-order claim is made at fixed non-small damping.
"""
import argparse, csv, sys, warnings
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp, simpson, quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P0, V0, J0, Z = 1.2, .1, 30., .05
EPS = np.finfo(float).eps
np.set_printoptions(precision=17)

def log(*x): print(*x, flush=True)
def ff(x): return format(float(x), '.17g')
def root(f,a,b): return brentq(f,a,b,xtol=2e-14,rtol=4*EPS)
class Model:
    def __init__(self,J,P,V):
        self.J,self.P,self.V=J,P,V
        self.lock=(root(lambda x:2*x*x+x**-4-3-J,.01,1),root(lambda x:2*x*x+x**-4-3-J,1,2*np.sqrt(J+3))) if np.isfinite(J) else (0.,np.inf)
    def q(self,x): return 1-(2*x*x+x**-4-3)/self.J
    def g(self,x): return 2*(x-x**-5)/self.q(x)
    def dg(self,x): return 2*(1+5*x**-6)/self.q(x)+2*self.g(x)**2/self.J
    def F(self,x): return self.P*x*x+2*self.V**2*x**3-self.g(x)
    def Fx(self,x): return 2*self.P*x+6*self.V**2*x*x-self.dg(x)
    def Fxx(self,x): return np.imag(self.Fx(x+1e-25j))/1e-25
    def U(self,x):
        I=2*x*x+x**-4-3
        W=-self.J/2*np.log1p(-I/self.J) if np.isfinite(self.J) else I/2
        return W-self.P*x**3/3-self.V**2*x**4/2
    def pressure(self,x): return self.g(x)/x**2-2*self.V**2*x
    def folds(self):
        if not np.isfinite(self.J): return []
        a,b=self.lock; x=np.linspace(a+1e-7,b-1e-7,5001)
        return roots_grid(lambda x:self.dg(x)/x**2-2*self.g(x)/x**3-2*self.V**2,x)
    def geom(self):
        if not np.isfinite(self.J): return None # positive P gives U -> -infinity; pressure has at most one maximum
        a,b=self.lock; folds=self.folds(); knots=[a+1e-8,*folds,b-1e-8]
        eq=[root(self.F,l,r) for l,r in zip(knots[:-1],knots[1:]) if self.F(l)*self.F(r)<0]
        if len(eq)!=3 or list(np.sign(self.Fx(np.array(eq))))!=[-1,1,-1]: return None
        l,s,r=eq; f=lambda x:self.U(x)-self.U(s)
        return np.array(eq),[root(f,a+1e-8,l),root(f,r,b-1e-8)]
    def driven(self,x,t,w,a,theta,z): return self.P*x*x+2*(self.V+a*np.cos(w*t-theta))**2*x**3-self.g(x)

def roots_grid(fun,grid, min_signal=0.):
    y=np.asarray(fun(grid)); out=[]
    for i in range(len(grid)-1):
        if y[i]*y[i+1]<0 and max(abs(y[i]),abs(y[i+1]))>min_signal:
            out.append(root(lambda z:float(np.asarray(fun(z)).ravel()[0]),grid[i],grid[i+1]))
    return out

class Orbit:
    def __init__(self,m,s,turn,seed=1e-7,dt=.018):
        self.m,self.s,self.turn=m,s,turn; self.k=np.sqrt(m.Fx(s)); self.b=np.copysign(seed,turn-s)
        def event(t,y): return y[1]
        event.terminal=True; event.direction=-np.sign(self.b)
        sol=solve_ivp(lambda t,y:[y[1],m.F(y[0])],(0,45/self.k),[s+self.b,self.k*self.b],events=event,dense_output=True,method='DOP853',rtol=2.3e-13,atol=2e-15,max_step=.2)
        if not sol.success or not len(sol.t_events[0]): raise RuntimeError('conservative turn not found')
        self.T=sol.t_events[0][0]; self.sol=sol.sol
        self.t=np.linspace(0,self.T,2*int(np.ceil(self.T/dt))+1)
        self.x,self.u=self.at(self.t)
        self.D=2*quad(lambda x:np.sqrt(max(0.,2*(m.U(s)-m.U(x)))),min(turn,s),max(turn,s),epsabs=1e-11,epsrel=1e-11)[0]
        self.turn_error=abs(self.x[0]-turn)
        self.drift=np.max(abs(.5*self.u**2+m.U(self.x)-m.U(s)))
    def at(self,t):
        t=np.asarray(t); z=self.sol(np.clip(self.T-abs(t),0,self.T)); x=z[0]; u=-np.sign(t)*z[1]
        return x,u
    def C(self,w):
        w=np.atleast_1d(w); t=self.t
        integral=2*simpson(self.x**3*self.u*np.sin(w[:,None]*t),x=t,axis=1)
        tail=-2*self.s**3*self.k*self.b*np.imag(np.exp(1j*w*self.T)/(self.k-1j*w))
        return integral+tail
    def critical(self,w): return Z*self.D/(4*self.m.V*abs(self.C(w)))

def zeros(o,grid): return roots_grid(o.C,grid,1e-10)
def reversal(os,grid):
    l,r=os
    return roots_grid(lambda w:l.D*abs(r.C(w))-r.D*abs(l.C(w)),grid,1e-10)

def second(o,w,n=1001,tol=2e-9):
    """At C(w)=0, solve L y=f1 with periodic saddle asymptote.
    x_h even, u_h odd. y_e and y_o are first-order deformations for cos/sin
    forcing. Gauge y'(0)=0 on each half; y_o(0)=0 is the Fredholm check.
    M2(theta)=K sin(2theta) - delta*D, zeta=delta*a^2.
    K includes 1/2 Fxx*y^2, f1_x*y, and the explicit voltage square.
    No orbit-deformation terms discarded. Tail truncation checked separately.
    """
    m=o.m; t=np.linspace(0,o.T,n); den=w*w+o.k**2
    yp=-4*m.V*o.s**3/den
    ys=[]
    for trig in (np.cos,np.sin):
        def rhs(t,y):
            x,_=o.at(t); return np.vstack((y[1],m.Fx(x)*y[0]+4*m.V*x**3*trig(w*t)))
        sol=solve_bvp(rhs,lambda a,b:np.array([a[1],b[0]-yp*trig(w*o.T)]),t,np.vstack((yp*trig(w*t),np.zeros_like(t))),tol=tol,max_nodes=30000)
        if not sol.success: raise RuntimeError('first-order BVP: '+sol.message)
        ys.append(sol)
    t=np.linspace(0,o.T,8001); x,u=o.at(t); e,h=[sol.sol(t)[0] for sol in ys]; c,s=np.cos(w*t),np.sin(w*t)
    terms=np.array([simpson(u*m.Fxx(x)*e*h,x=t),simpson(u*12*m.V*x*x*(c*h+s*e),x=t),simpson(u*4*x**3*c*s,x=t)])
    # Factor 2 for half orbit, factor 1/2 from cos(theta)sin(theta).
    # Exact tail beyond T omitted, O(exp(-kT)); test with smaller seed.
    return terms,ys[1].sol(0)[0],max(np.max(sol.rms_residuals) for sol in ys)

def saddle_periodic(m,s,w,a,z,tol=2e-9):
    period=2*np.pi/w; t=np.linspace(0,period,161)
    def rhs(t,y): return np.vstack((y[1],m.driven(y[0],t,w,a,0,z)-z*y[1]))
    sol=solve_bvp(rhs,lambda l,r:l-r,t,np.vstack((np.full_like(t,s),np.zeros_like(t))),tol=tol,max_nodes=10000)
    if not sol.success or np.max(abs(sol.y[0]-s))>.45: raise RuntimeError('continued saddle BVP failed or left branch')
    # Floquet multipliers using variational RK8 along periodic solution.
    def var(t,v):
        x=sol.sol(t)[0]; f=2*m.P*x+6*(m.V+a*np.cos(w*t))**2*x*x-m.dg(x)
        return (np.array([[0,1],[f,-z]])@v.reshape(2,2)).ravel()
    v=solve_ivp(var,(0,period),np.eye(2).ravel(),method='DOP853',rtol=2e-11,atol=2e-13)
    ev=np.linalg.eigvals(v.y[:,-1].reshape(2,2))
    if not (min(abs(ev))<1<max(abs(ev))): raise RuntimeError('periodic orbit is not a saddle')
    return sol,ev

def split(o,w,a,z,theta,ps,T=None,tol=2e-8,verify=False):
    """Finite-forcing half-orbit BVP on velocity=0 section, phase fixed.
    Ends matched in stretch to periodic saddle (finite-T approximation).
    Signed energy difference is unstable minus stable; RK8 reintegration from
    section toward the saddle checks each BVP over a short, well-conditioned span.
    """
    m=o.m; T=o.T if T is None else T; t=np.linspace(0,T,401); xs,us=o.at(t); vals=[]; errors=[]
    period=2*np.pi/w
    for sign in (-1,1):
        endpoint=ps.sol((sign*T-theta/w)%period)[0]
        def rhs(q,y): return np.vstack((sign*y[1],sign*(m.driven(y[0],sign*q,w,a,theta,z)-z*y[1])))
        sol=solve_bvp(rhs,lambda l,r:np.array([l[1],r[0]-endpoint]),t,np.vstack((xs,sign*us)),tol=tol,max_nodes=10000)
        if not sol.success or abs(sol.y[0,0]-o.turn)>.3*abs(o.turn-o.s): raise RuntimeError('half-orbit BVP failed/branch check')
        vals.append(m.U(sol.y[0,0]));
        if verify:
            end=min(T,2/o.k)
            rk=solve_ivp(lambda q,y:rhs(q,y[:,None])[:,0],(0,end),sol.y[:,0],method='DOP853',rtol=2e-12,atol=2e-14,dense_output=True)
            errors.append(np.max(abs(rk.sol(np.linspace(0,end,101))-sol.sol(np.linspace(0,end,101)))))
    return vals[0]-vals[1],max(errors,default=np.nan)

def direct(o,w,K):
    acrit=np.sqrt(Z*o.D/abs(K)); rows=[]
    # First validate asymptotic prediction with zeta scaled to keep a small.
    # Then attempt actual baseline damping. No claim of threshold if branch lost.
    for z in (Z*1e-6,Z*1e-5,Z*1e-4,Z*1e-2,Z):
        pred=np.sqrt(z*o.D/abs(K)); log('  direct zeta=',ff(z),'predicted=',ff(pred))
        for ratio in (.8,1.2):
            a=ratio*pred
            try:
                ps,ev=saddle_periodic(o.m,o.s,w,a,z)
                phase=np.linspace(0,2*np.pi,25); v=[]; errors=[]
                for th in phase:
                    val,err=split(o,w,a,z,th,ps,verify=True); v.append(val);errors.append(err)
                v=np.array(v); log('   amplitude',ff(a),'split range',ff(v.min()),ff(v.max()),'predicted range',ff(-z*o.D-abs(K)*a*a),ff(-z*o.D+abs(K)*a*a),'sign change',bool(v.min()<0<v.max()),'RK8 max short-segment error',ff(max(errors)),'Floquet',ev)
                rows.append((z,a,v.min(),v.max(),max(errors)))
            except (RuntimeError,ValueError,FloatingPointError) as e:
                log('   amplitude',ff(a),'UNVERIFIED:',str(e)); rows.append((z,a,np.nan,np.nan,np.nan))
    return rows

def lobe(o,w,a):
    B=abs(4*o.m.V*a*o.C(w)[0]); L=Z*o.D
    if B<=L: return np.nan,np.nan
    alpha=np.arcsin(L/B)
    return (2*B*np.cos(alpha)-L*(np.pi-2*alpha))/w,(2*B*np.cos(alpha)+L*(np.pi+2*alpha))/w

def survey(out,grid):
    rows=[]
    for J in (10.,30.,100.,np.inf):
        for V in (.025,.05,.1,.15,.2):
            m=Model(J,P0,V); f=m.folds(); b=sorted(m.pressure(np.array(f))) if len(f)==2 else []
            for P in sorted(set([P0]+([b[0]+h*(b[1]-b[0]) for h in (.1,.3,.5,.7,.9)] if b else []))):
                m=Model(J,P,V);g=m.geom();r=[[],[],[]];status='no figure-eight'
                if g:
                    try:
                        eq,t=g;os=[Orbit(m,eq[1],x,dt=.035) for x in t];r=[reversal(os,grid),zeros(os[0],grid),zeros(os[1],grid)];status='figure-eight'
                    except (RuntimeError,ValueError) as e:status='failed: '+str(e)
                rows.append((J,P,V,status,*[';'.join(ff(v) for v in a) for a in r]));log(' J,P,V',*[ff(v) for v in (J,P,V)],status,'cross,L-zero,R-zero',r)
    with (out/'ws_continuation.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['Jm','P','Vdc','status','crossings','L_zeros','R_zeros']);wr.writerows(rows)
    return rows

def refs(m,eq,w,a,cycles):
    T=2*np.pi/w;rr=[]
    for c in eq[[0,2]]:
        def rhs(t,y):return [y[1],m.driven(y[0],t,w,a,0,Z)-Z*y[1]]
        sol=solve_ivp(rhs,(0,cycles*T),[c,0],method='DOP853',rtol=1e-10,atol=1e-12,max_step=.4,dense_output=True)
        if not sol.success:rr.append(None);continue
        end=sol.y[:,-1];err=np.linalg.norm(end-sol.sol((cycles-1)*T));log(' reference centre',ff(c),'closure',ff(err))
        rr.append(solve_ivp(rhs,(0,T),end,method='DOP853',rtol=1e-11,atol=1e-13,dense_output=True).sol if err<1e-6 else None)
    if all(r is not None for r in rr) and np.linalg.norm(rr[0](0)-rr[1](0))<1e-5:rr[1]=None;log(' reference cycles coincide')
    return rr

def maps(m,eq,w,a,n,cycles,rr,tol):
    T=2*np.pi/w;h,phi=np.meshgrid((np.arange(n)+.5)/n,2*np.pi*np.arange(n)/n,indexing='ij');h,phi=h.ravel(),phi.ravel();N=n*n
    hs=sorted(set([12,min(48,cycles),cycles]));times=np.full((2,N),np.nan);labels=np.full((len(hs),2,N),-1,int);failed=0
    for side in range(2):
        c,target=eq[2*side],eq[2-2*side];direction=1-2*side;barrier=m.U(eq[1])-m.U(c)
        for start in range(0,N,128):
            ix=slice(start,min(start+128,N));ph=phi[ix];k=len(ph);y=np.r_[np.full(k,c),direction*np.sqrt(2*barrier*h[ix])]
            def rhs(t,y):
                x,u=y[:k],y[k:];return np.r_[u,m.driven(x,t,w,a,-ph,Z)-Z*u]
            def event(i):
                def ev(t,y):return y[i]-target
                ev.direction=direction;return ev
            sol=solve_ivp(rhs,(0,cycles*T),y,method='DOP853',rtol=tol,atol=tol/100,max_step=min(.5,T/30),events=[event(i) for i in range(k)],t_eval=np.array(hs)*T)
            if not sol.success:failed+=k;continue
            times[side,ix]=[e[0]/T if len(e) else np.nan for e in sol.t_events]
            for j,H in enumerate(hs):
                yy=np.vstack((sol.y[:k,j],sol.y[k:,j]));lab=np.full(k,-1,int)
                for r,ref in enumerate(rr):
                    if ref is not None:lab[np.linalg.norm(yy-ref(ph/w),axis=0)<1e-5]=r
                labels[j,side,ix]=lab
    log(' map failed launches',failed,'horizons',hs)
    return times.reshape(2,n,n),labels.reshape(len(hs),2,n,n),hs

def uncertainty(lab):
    ans=[]
    for d in (1,2,4,8):
        if d>=lab.shape[0]:continue
        valid=diff=0
        for u,v in ((lab[:-d],lab[d:]),(lab,np.roll(lab,d,axis=1))):
            ok=(u>=0)&(v>=0);valid+=int(ok.sum());diff+=int(((u!=v)&ok).sum())
        ans.append((d,valid,diff,diff/valid if valid else np.nan))
    return ans

def save(fig,out,n):fig.savefig(out/f'ws_fig{n}.png',dpi=300,bbox_inches='tight');plt.close(fig)

def main(out,n,cycles):
    log('WS-02–07 | Jm,P,Vdc,zeta=',J0,P0,V0,Z,'grid',n,'cycles',cycles,'numpy',np.__version__)
    log('Bounded numerical sign-change roots only; no exact/global root claim.')
    m=Model(J0,P0,V0);eq,turn=m.geom();log('Equilibria',eq,'turns',turn)
    os=[Orbit(m,eq[1],t) for t in turn];fine=[Orbit(m,eq[1],t,seed=1e-8,dt=.009) for t in turn]
    grid=np.linspace(.05,8.,320);log('Nominal reversals [0.05,8]',reversal(os,grid))
    fig,ax=plt.subplots(1,2,figsize=(10,4));dr=[]
    for i,(o,b) in enumerate(zip(os,fine)):
        name='LR'[i];z1=zeros(o,grid);z2=zeros(b,grid);log('Loop',name,'D',ff(o.D),'turn error',ff(o.turn_error),'energy drift',ff(o.drift),'roots',z1,'refined',z2)
        ax[0].plot(grid,o.C(grid),label=name);ax[1].semilogy(grid,o.critical(grid),label=name)
        for w in z2:
            if not z1 or min(abs(w-r) for r in z1)>1e-5:log(' unresolved root',ff(w));continue
            w0=min(z1,key=lambda r:abs(r-w));log(' zero',ff(w),'residual',ff(b.C(w)[0]),'root shift',ff(abs(w-w0)))
            try:
                terms,odd,res=second(b,w);terms0,_,_=second(o,w0,n=701,tol=1e-8);K=terms.sum()
                log(' K terms (Fxx,f1x,explicit)',terms,'K',ff(K),'coarse K',ff(terms0.sum()),'odd origin defect',ff(odd),'BVP residual',ff(res))
                log(' M2(theta)=K*sin(2theta)-delta*D; predicted VACcrit',ff(np.sqrt(Z*b.D/abs(K))))
                if abs(K-terms0.sum())>1e-4*max(abs(K),1e-12) or abs(odd)>1e-5:log(' convergence gate FAILED');continue
                dr.extend([(name,w,*r) for r in direct(b,w,K)])
            except (RuntimeError,ValueError) as e:log(' second-order audit failed',e)
    for a in ax:a.set_xlabel('Frequency Ω');a.legend();a.grid(alpha=.2)
    ax[0].axhline(0,color='.5');ax[0].set_ylabel('Signed Fourier coefficient');ax[1].set_ylabel('First-order critical voltage');save(fig,out,1)
    with (out/'ws_direct.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['loop','omega','zeta','vac','split_min','split_max','rk8_error']);wr.writerows(dr)
    log('WS-04/05: independent bracketed roots on sampled parameter slices, not pseudo-arclength continuation or universal proof. Neo-Hookean P>0 lacks a confining high-stretch well: x^8*dP/dx=14-2*x^6-2*Vdc^2*x^8 has exactly one positive zero.')
    rows=survey(out,grid);fig,axes=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
    for J,a in zip((10.,30.,100.),axes):
        for j,p,v,status,c,l,r in rows:
            if j!=J:continue
            a.scatter(p,v,c='tab:blue' if c else 'tab:orange' if status=='figure-eight' else '.7',marker='o' if l else 'x',s=55)
            if c:a.annotate(c.split(';')[0][:5],(p,v),fontsize=6,xytext=(2,3),textcoords='offset points')
        a.set(title=f'Jm={J:g}',xlabel='Pressure P');a.grid(alpha=.15)
    axes[0].set_ylabel('DC voltage');fig.suptitle('Blue: reversal; orange: none detected; grey: no figure-eight\nCircle: left forcing zero detected; cross: not detected');save(fig,out,2)
    log('WS-06: leading-order area integrals, not exact full-map lobe areas.')
    fig,ax=plt.subplots(1,2,figsize=(10,4));mf,ma=plt.subplots(2,4,figsize=(13,6.2),constrained_layout=True)
    for row,w in enumerate((.3,1.)):
        a=float(np.sqrt(os[0].critical(w)[0]*os[1].critical(w)[0]));log('Omega',ff(w),'intermediate VAC',ff(a))
        for side,o in enumerate(os):
            log(' loop','LR'[side],'positive/negative area integrals',*[ff(v) for v in lobe(o,w,a)])
            vs=np.linspace(0,3*max(x.critical(w)[0] for x in os),151);ar=np.array([lobe(o,w,v) for v in vs]);ax[row].plot(vs,ar[:,0],label='LR'[side]+' positive');ax[row].plot(vs,ar[:,1],ls='--',label='LR'[side]+' negative')
        ax[row].axvline(a,color='.5',ls=':');ax[row].set(title=f'Ω={w:g}',xlabel='AC voltage',ylabel='Leading-order area');ax[row].legend(fontsize=8)
        rr=refs(m,eq,w,a,max(100,cycles));times,labels,hs=maps(m,eq,w,a,n,cycles,rr,2e-8)
        np.savez_compressed(out/f'ws_maps_{w:g}.npz',times=times,labels=labels,horizons=hs,omega=w,vac=a)
        for side in range(2):
            log(' side','LR'[side],'first arrivals <=12, <=horizon',int(np.sum(times[side]<=12)),int(np.isfinite(times[side]).sum()),'total',n*n)
            for j,H in enumerate(hs):log(' horizon',H,'labels unresolved,L,R',*[int(np.sum(labels[j,side]==v)) for v in (-1,0,1)])
            log(' label uncertainty (step,valid,diff,fraction)',uncertainty(labels[-1,side]))
            im=ma[row,2*side].imshow(times[side],origin='lower',aspect='auto',extent=(0,1,0,1),vmin=0,vmax=cycles,cmap='viridis');ma[row,2*side].set_title(f'Ω={w:g}, {"LR"[side]} escape cycles');mf.colorbar(im,ax=ma[row,2*side],shrink=.7)
            ma[row,2*side+1].imshow(labels[-1,side],origin='lower',aspect='auto',extent=(0,1,0,1),vmin=-1,vmax=1,cmap=matplotlib.colors.ListedColormap(['.75','tab:blue','tab:orange']),interpolation='nearest');ma[row,2*side+1].set_title(f'{"LR"[side]} final labels')
        nn=max(8,n//2);t0,l0,_=maps(m,eq,w,a,nn,cycles,rr,2e-8);t1,l1,_=maps(m,eq,w,a,nn,cycles,rr,2e-10);ok=np.isfinite(t0)&np.isfinite(t1)
        log(' tolerance check grid',nn,'event mismatch',int(np.sum(np.isfinite(t0)!=np.isfinite(t1))),'max event delta',ff(np.max(abs(t0[ok]-t1[ok]),initial=0)),'label mismatch',int(np.sum(l0!=l1)))
    save(fig,out,3)
    for a in ma.ravel():a.set(xlabel='Initial phase / 2π',ylabel='Energy fraction')
    mf.suptitle('Escape (blank=censored); finite-horizon labels (grey=unresolved, blue=L, orange=R)');save(mf,out,4)
    log('WS-07: finite-horizon diagnostics only. Grid-step fractions use different normalized phase and energy coordinate distances; not a fitted uncertainty exponent. No asymptotic fractality proof. Canonical oscillator comparison not performed.')
    log('AUDIT END: no manuscript generated.')

class Tee:
    def __init__(self,a,b):self.a,self.b=a,b
    def write(self,s):self.a.write(s);self.b.write(s);return len(s)
    def flush(self):self.a.flush();self.b.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('ws_results'));p.add_argument('--grid',type=int,default=32);p.add_argument('--cycles',type=int,default=96);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.grid<8 or a.cycles<12:p.error('grid >= 8 and cycles >= 12')
    with (a.out/'ws_console_summary.txt').open('w') as f:
        orig=sys.stdout;sys.stdout=Tee(orig,f)
        try:main(a.out,a.grid,a.cycles)
        finally:sys.stdout=orig
