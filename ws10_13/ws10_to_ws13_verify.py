#!/usr/bin/env python3
"""WS10--13: independent numerical extension of frozen Gent V2.
Run: python ws10_to_ws13_verify.py [--out DIRECTORY]
Only NumPy, SciPy, Matplotlib and standard library. No FEM, no manuscript edits.
Finite time BVP tangencies are numerical approximations, not rigorous global
existence proofs. Roots searched on a stated bounded frequency interval.
Phase convention: V=Vdc+A*cos(w*t-theta), signed unstable-minus-stable energy.
"""
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp, simpson, quad
from scipy.optimize import brentq, root
from scipy.special import loggamma, gammaln
from scipy.interpolate import make_interp_spline
from numpy.polynomial.legendre import leggauss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
J,P,V,Z=30.,1.2,.1,.05
LOCK=(brentq(lambda a:2*a*a+a**-4-3-J,.1,1),brentq(lambda a:2*a*a+a**-4-3-J,1,5))
EPS=np.finfo(float).eps

def log(*args): print(*args,flush=True)
def rr(f,l,r): return brentq(f,l,r,xtol=1e-13,rtol=1e-14)
def roots(fun,grid,signal=1e-10):
    y=np.asarray(fun(grid)); return [rr(lambda x:float(np.asarray(fun(x)).ravel()[0]),l,r) for l,r,a,b in zip(grid[:-1],grid[1:],y[:-1],y[1:]) if a*b<0 and max(abs(a),abs(b))>signal]

class Shell:
    # Exact radial incompressible kinematics; Gauss-Legendre reference-volume quadrature.
    def __init__(self,eta,n=48):
        self.e=eta; x,w=leggauss(n); self.x=1+eta*(x+1)/2; self.w=w/2*self.x**2
    def parts(self,a):
        a=np.asarray(a); e=self.e
        if e==0:
            l=a; D=1-(2*l*l+l**-4-3)/J; I1=4*(l-l**-5); I2=4+20*l**-6
            return -J/2*np.log(D),I1/(2*D),I2/(2*D)+I1**2/(2*J*D**2),a**4,4*a**3,12*a*a,np.ones_like(a),np.zeros_like(a)
        aa=a[...,None]; x=self.x; r=(aa**3+x**3-1)**(1/3); l=r/x
        l1=aa**2/(x*r*r); l2=2*aa/(x*r*r)-2*aa**4/(x*r**5)
        D=1-(2*l*l+l**-4-3)/J; I1=4*(l-l**-5); I2=4+20*l**-6
        W=-J/2*np.log(D); W1=I1/(2*D); W2=I2/(2*D)+I1**2/(2*J*D**2)
        E=np.sum(self.w*W,axis=-1); E1=np.sum(self.w*W1*l1,axis=-1); E2=np.sum(self.w*(W2*l1*l1+W1*l2),axis=-1)
        b=(a**3+e*(3+3*e+e*e))**(1/3); b1=a*a/b**2; b2=2*a/b**2-2*a**4/b**5; d=3+3*e+e*e
        g=(a*b**3+a*a*b*b+a**3*b)/d
        g1=(b**3+3*a*b*b*b1+2*a*b*b+2*a*a*b*b1+3*a*a*b+a**3*b1)/d
        g2=(6*b*b*b1+a*(6*b*b1*b1+3*b*b*b2)+2*b*b+8*a*b*b1+2*a*a*(b1*b1+b*b2)+6*a*b+6*a*a*b1+a**3*b2)/d
        m=a**4/g; m1=m*(4/a-g1/g)
        return E,E1,E2,g,g1,g2,m,m1
    def quantities(self,a):
        E,E1,E2,g,g1,g2,m,m1=self.parts(a)
        U=E-P*a**3/3-.5*V*V*g; U1=E1-P*a*a-.5*V*V*g1; U2=E2-2*P*a-.5*V*V*g2
        return U,U1,U2,m,m1,g1,g2
    def U(self,a): return self.quantities(a)[0]
    def U1(self,a): return self.quantities(a)[1]
    def F(self,a): return -self.U1(a)
    def Fx(self,a): return -self.quantities(a)[2]
    def Fq(self,a):
        _,u1,u2,m,m1,_,_=self.quantities(a); return -u2/m+u1*m1/(2*m*m)
    def Fqq(self,a): return np.imag(self.Fq(np.asarray(a)+1e-24j))/1e-24/np.sqrt(self.quantities(a)[3])
    def geom(self):
        grid=np.linspace(LOCK[0]+1e-5,LOCK[1]-1e-5,1501); eq=roots(self.U1,grid,0)
        if len(eq)!=3 or not np.all(np.sign(self.quantities(np.array(eq))[2])==[1,-1,1]): raise ValueError(f'no verified figure eight, roots={eq}')
        l,s,r=eq; f=lambda a:self.U(a)-self.U(s)
        # Probe near locking only as far as needed; quadrature near singularity not used for root value.
        return np.array(eq),[rr(f,LOCK[0]+1e-7,l),rr(f,r,LOCK[1]-1e-7)]

class Orbit:
    def __init__(self,m,s,turn,seed=1e-9,dt=.008):
        self.m,self.s,self.turn=m,s,turn; self.k=np.sqrt(m.Fq(s)); self.b=np.copysign(seed,turn-s)
        def rhs(t,y):
            x,u=y; _,U1,_,mass,m1,_,_=m.quantities(x); return [u,(-U1-.5*m1*u*u)/mass]
        def ev(t,y): return y[1]
        ev.terminal=True; ev.direction=-np.sign(self.b)
        sol=solve_ivp(rhs,(0,45/self.k),[s+self.b,self.k*self.b],events=ev,method='DOP853',dense_output=True,rtol=2.3e-13,atol=2e-15,max_step=.16)
        if not sol.success or not len(sol.t_events[0]): raise RuntimeError('orbit event failure')
        self.T=sol.t_events[0][0]; self.sol=sol.sol; self.t=np.linspace(0,self.T,2*int(np.ceil(self.T/dt))+1)
        self.x,self.u=self.at(self.t)
        _,_,_,mass,_,g1,_=m.quantities(self.x); self.h=g1*self.u/4
        self.hs=m.quantities(s)[5]*self.k*self.b/4
        self.D=2*quad(lambda a: np.sqrt(max(0.,2*m.quantities(a)[3]*(m.U(s)-m.U(a)))),min(s,turn),max(s,turn),epsabs=2e-12,epsrel=2e-12)[0]
        self.drift=np.max(abs(.5*mass*self.u**2+m.U(self.x)-m.U(s)))
        self.turn_error=abs(self.x[0]-turn)
    def at(self,t):
        t=np.asarray(t); z=self.sol(np.clip(self.T-t,0,self.T)); beyond=t>self.T; tail=self.b*np.exp(-self.k*np.maximum(t-self.T,0))
        return np.where(beyond,self.s+tail,z[0]),np.where(beyond,-self.k*tail,-z[1])
    def C(self,w):
        w=np.atleast_1d(w); tail=-2*self.hs*np.imag(np.exp(1j*w*self.T)/(self.k-1j*w))
        return 2*simpson(self.h*np.sin(w[:,None]*self.t),x=self.t,axis=1)+tail
    def Cp(self,w):
        tail=-2*self.hs*np.imag(np.exp(1j*w*self.T)*(1j*self.T/(self.k-1j*w)+1j/(self.k-1j*w)**2))
        return 2*simpson(self.h*self.t*np.cos(w*self.t),x=self.t)+tail
    def second(self,w,tol=2e-9):
        # Variations in constant-mass q coordinate, q'(a)=sqrt(m).
        m=self.m; t=np.linspace(0,self.T,1001); _,_,_,ms,_,gs,_=m.quantities(self.s); yp=-V*gs/np.sqrt(ms)/(w*w+self.k*self.k)
        ys=[]
        for trig in (np.cos,np.sin):
            def fun(t,y):
                x,_=self.at(t); _,_,_,mass,_,g1,_=m.quantities(x); return np.vstack((y[1],m.Fq(x)*y[0]+V*g1/np.sqrt(mass)*trig(w*t)))
            sol=solve_bvp(fun,lambda a,b:np.array([a[1],b[0]-yp*trig(w*self.T)]),t,np.vstack((yp*trig(w*t),np.zeros_like(t))),tol=tol,max_nodes=30000)
            if not sol.success: raise RuntimeError('second order BVP '+sol.message)
            ys.append(sol)
        t=np.linspace(0,self.T,12001); x,u=self.at(t); _,_,_,mass,m1,g1,g2=m.quantities(x); qv=np.sqrt(mass)*u; e,h=[sol.sol(t)[0] for sol in ys]; c,s=np.cos(w*t),np.sin(w*t)
        H=g1/(4*np.sqrt(mass)); Hq=(g2-.5*g1*m1/mass)/(4*mass)
        terms=np.array([simpson(qv*m.Fqq(x)*e*h,x=t),simpson(qv*4*V*Hq*(c*h+s*e),x=t),simpson(qv*4*H*c*s,x=t)])
        return terms.sum(),terms,ys[1].sol(0)[0],max(np.max(sol.rms_residuals) for sol in ys)

def pair(m,seed=1e-9,dt=.008):
    eq,turn=m.geom(); return eq,turn,[Orbit(m,eq[1],v,seed,dt) for v in turn]
GRID=np.linspace(.05,8.,601)
def spectral(os):
    l,r=os; return roots(l.C,GRID),roots(r.C,GRID),roots(lambda w:l.D*abs(r.C(w))-r.D*abs(l.C(w)),GRID)

# Direct finite-time stable/unstable branch computation. Solve for perturbation
# relative to the same conservative orbit. Phase sensitivity integrated as a
# linear variational BVP, not finite differencing tiny energy differences.
def gentF(x): return P*x*x+2*V*V*x**3-2*(x-x**-5)/(1-(2*x*x+x**-4-3)/J)
def gentFx(x):
    D=1-(2*x*x+x**-4-3)/J; g=2*(x-x**-5)/D
    return 2*P*x+6*V*V*x*x-2*(1+5*x**-6)/D-2*g*g/J

def gent_diff(x,d):
    # Stable F(x+d)-F(x) without subtraction of nearly equal forces.
    y=x+d; l=np.log1p(d/x); di=2*d*(2*x+d)+x**-4*np.expm1(-4*l)
    D=1-(2*x*x+x**-4-3)/J; DD=-di/J; n=2*(x-x**-5); dn=2*(d-x**-5*np.expm1(-5*l))
    return P*d*(x+y)+2*V*V*d*(x*x+x*y+y*y)-(dn*D-n*DD)/(D*(D+DD))

class Direct:
    def __init__(self,o,z,w,T,tol):
        self.o=o;self.z=z;self.w=w;self.T=T;self.tol=tol;self.e=np.sqrt(z); self.period=2*np.pi/w
        # Mesh resolution fixed initially to make sensitivity error reproducible.
        self.t=np.linspace(0,T,max(401,int(T*35)+1));self.last=None;self.calls=0
        ti=np.linspace(0,T,int(T/.003)+1); xx,uu=o.at(ti); self.xx=make_interp_spline(ti,xx,k=5); self.uu=make_interp_spline(ti,uu,k=5);self.guess={}

    def saddle(self,A):
        e,z,w,s=self.e,self.z,self.w,self.o.s;t=np.linspace(0,self.period,201)
        def f(t,y):
            c=np.cos(w*t); x=s+e*y[0]; return np.vstack((y[1],gent_diff(s,e*y[0])/e+2*(2*V*A*c+A*A*c*c)*x**3/e-z*y[1]))
        amp=-4*V*(A/e)*s**3/(w*w+self.o.k**2);guess=np.vstack((amp*np.cos(w*t),-w*amp*np.sin(w*t)))
        sol=solve_bvp(f,lambda a,b:a-b,t,guess,tol=self.tol,max_nodes=12000)
        if not sol.success:raise RuntimeError('periodic saddle '+sol.message)
        return sol
    def eval(self,theta,a,curv=False):
        self.calls+=1; e,z,w,T=self.e,self.z,self.w,self.T; A=e*a;ps=self.saddle(A); out=[];maxres=0.
        for sign in (-1,1):
            t=self.t; phase=(sign*T-theta/w)%self.period; end=ps.sol(phase);endtheta=-end[1]/w
            xT=self.xx(T); endpoint=(self.o.s-xT)/e+end[0]
            # solve scaled orbit perturbation and first phase derivative in one BVP.
            def f(t,y):
                x,u=self.xx(t),self.uu(t); q=x+e*y[0]; ph=sign*w*t-theta; c=np.cos(ph);s=np.sin(ph); vv=2*(2*V*A*c+A*A*c*c)
                f0=gent_diff(x,e*y[0])/e+vv*q**3/e-sign*z*(u/e+y[1]); fx=gentFx(q)+3*vv*q*q
                ft=4*A*(V+A*c)*s*q**3/e
                return np.vstack((y[1],f0,y[3],fx*y[2]+ft-sign*z*y[3]))
            def bc(l,r): return np.array([l[1],r[0]-endpoint,l[3],r[2]-endtheta])
            def jac(t,y):
                x=self.xx(t);q=x+e*y[0];ph=sign*w*t-theta;c=np.cos(ph);s=np.sin(ph);vv=2*(2*V*A*c+A*A*c*c)
                fx=gentFx(q)+3*vv*q*q;fxx=np.imag(gentFx(q+1e-24j))/1e-24+6*vv*q
                jj=np.zeros((4,4,len(t)));jj[0,1]=1;jj[1,0]=fx;jj[1,1]=-sign*z;jj[2,3]=1;jj[3,0]=e*fxx*y[2]+12*A*(V+A*c)*s*q*q;jj[3,2]=fx;jj[3,3]=-sign*z
                return jj
            guess=self.guess[sign].sol(t) if sign in self.guess else np.zeros((4,len(t)))
            sol=solve_bvp(f,bc,t,guess,fun_jac=jac,tol=self.tol,max_nodes=12000)
            if sol.success:self.guess[sign]=sol
            if not sol.success: raise RuntimeError('half orbit sign='+str(sign)+' T='+str(T)+' tol='+str(self.tol)+' residual='+str(np.max(sol.rms_residuals))+' '+sol.message)
            if abs(e*sol.y[0,0])>.15*abs(self.o.turn-self.o.s): raise RuntimeError('branch jump')
            maxres=max(maxres,np.max(sol.rms_residuals));out.append(sol.y[:,0])
        u,s=out; dx=e*(u[0]-s[0]); dxp=e*(u[2]-s[2]); x0=self.o.at(0.)[0];xu=x0+e*u[0];xs=x0+e*s[0]
        # At v=0, DC energy difference, stable integration of U' over [xs,xu].
        xm=.5*(xu+xs); H=-gentF(xm)*dx; Hp=-gentF(xm)*dxp-gentFx(xm)*.5*e*(u[2]+s[2])*dx
        # exact identity for tangency: dx=dxp=0. H formula error O(dx^3).
        self.last=(H,Hp,maxres,xu,xs);return np.array([dx/z,dxp/z])
    def tangent(self,theta,a):
        def fn(p): return self.eval(p[0],p[1])
        sol=root(fn,[theta,a],method='hybr',options={'xtol':1e-8,'eps':1e-7,'maxfev':45});res=fn(sol.x);H,Hp,mr,*_=self.last
        if np.linalg.norm(res,np.inf)>2e-5 or sol.x[1]<=0:raise RuntimeError(f'tangency residual {res}, {sol.message}')
        th,ac=sol.x;h=.001;self.eval(th+h,ac);up=self.last[1];self.eval(th-h,ac);lo=self.last[1];curvature=(up-lo)/(2*h)
        # amplitude derivative at tangency, scaled amplitude coordinate
        ha=max(.001,ac*1e-4);self.eval(th,ac+ha);up=self.last[0];self.eval(th,ac-ha);lo=self.last[0];dA=(up-lo)/(2*ha*self.e)
        if curvature>=0 or dA<=0:raise RuntimeError(f'not onset maximum: curvature={curvature}, dH/dA={dA}')
        return np.array([ac,th%(2*np.pi),curvature,dA,H,Hp,mr,np.linalg.norm(res,np.inf)])

def envelope(D,K,cp,xi):
    # extrema in phase from b*cos(theta)+2*c*cos(2theta)=0.
    def extrema(a):
        b=4*V*cp*a*xi;c=K*a*a
        if a==0:return [(-D,0.)]
        v=np.roots([4*c,b,-2*c]);out=[]
        for x in v:
            if abs(x.imag)<1e-12 and abs(x.real)<=1:
                th=np.arccos(x.real)
                for t in (th,2*np.pi-th):out.append((-D+b*np.sin(t)+c*np.sin(2*t),t))
        return sorted(out,reverse=True)
    a=rr(lambda a:extrema(a)[0][0],1e-10,2*np.sqrt(D/abs(K))+1)
    return a,extrema(a)[0][1]


class PolyOrbit:
    def __init__(self,k,s,alpha,beta,side,additive=False):
        self.k,self.s,self.alpha,self.beta,self.side=k,s,alpha,beta,side;self.additive=additive
        self.t=np.linspace(0,36/k,8001);x,u=self.at(self.t); self.x=x; self.u=u
        self.D=2*simpson(u*u,x=self.t); self.h=u if additive else (s+x)**3*u
    def at(self,t):
        k,s,al,be,side=self.k,self.s,self.alpha,self.beta,self.side
        c=np.sqrt(al*al/(9*k**4)+be/(2*k*k)); den=-al/(3*k*k)+side*c*np.cosh(k*t); x=1/den
        return x,-side*c*k*np.sinh(k*t)/den**2
    def C(self,w):
        w=np.atleast_1d(w);return 2*simpson(self.h*np.sin(w[:,None]*self.t),x=self.t,axis=1)

def In(n,w,k):
    w=np.asarray(w);return np.exp((n-1)*np.log(2)-np.log(k)+2*np.real(loggamma((n+1j*w/k)/2))-gammaln(n))
def Q(w,k,s,B,side):
    return sum(co*(side*B)**n*In(n,w,k) for n,co in enumerate([0,4*s**3,6*s*s,4*s,1]) if n)

def figsave(fig,out,name):
    fig.tight_layout();fig.savefig(out/name,dpi=1000,bbox_inches='tight');plt.close(fig)

def report_scaling(sc,out):
    sc=np.asarray(sc,float);sc=sc[np.argsort(sc[:,0])]
    if len(sc)>=2:
        slope=np.polyfit(np.log(sc[:,0]),np.log(sc[:,1]),1)[0]
        log('Fitted log-log slope (all resolved lower-branch tangencies)=',slope,'target 0.50 +/- .02:',abs(slope-.5)<=.02,'max ratio error=',np.max(abs(sc[:,3]-1)))
    if len(sc)>=3:
        low=sc[:3];slope3=np.polyfit(np.log(low[:,0]),np.log(low[:,1]),1)[0];fit=np.polyfit(np.sqrt(low[:,0]),low[:,3],1)
        log('Weakest-three fitted slope=',slope3,'target 0.50 +/- .02:',abs(slope3-.5)<=.02,'descriptive R extrapolation against sqrt(zeta), intercept=',fit[1],'; not a proof of the limit')
    fig,ax=plt.subplots(1,2,figsize=(10,4));zz=np.geomspace(5e-9,1e-6,100);a0=sc[0,2]/np.sqrt(sc[0,0]);ax[0].loglog(zz,a0*np.sqrt(zz),'k--',label='Second-order prediction');ax[0].loglog(sc[:,0],sc[:,1],'o',label='Direct local tangency');ax[0].set(xlabel=r'$\zeta$',ylabel=r'$V_{AC,crit}$');ax[0].legend();ax[1].semilogx(sc[:,0],sc[:,3],'o-');ax[1].axhline(1,color='k',ls='--');ax[1].set(xlabel=r'$\zeta$',ylabel='Numerical / asymptotic');figsave(fig,out,'ws11_scaling.png')
    return sc

def floquet_check(o,z,w,A):
    d=Direct(o,z,w,18/o.k,1e-8);ps=d.saddle(A);e=np.sqrt(z)
    def fun(t,y):
        q=o.s+e*ps.sol(t)[0];vv=2*(2*V*A*np.cos(w*t)+A*A*np.cos(w*t)**2);j=np.array([[0,1],[gentFx(q)+3*vv*q*q,-z]])
        return (j@y.reshape(2,2)).ravel()
    v=solve_ivp(fun,(0,d.period),np.eye(2).ravel(),method='DOP853',rtol=2e-12,atol=2e-14)
    if not v.success:raise RuntimeError(v.message)
    mat=v.y[:,-1].reshape(2,2);ev=np.sort(np.abs(np.linalg.eigvals(mat)));det=np.linalg.det(mat);err=abs(det-np.exp(-z*d.period));return ev,err

def audit_floquet(o,w0,sc,de):
    log('Periodic-saddle Floquet audit: zeta, Omega, A, |mu_s|, |mu_u|, determinant error, hyperbolic')
    cases=[(r[0],w0,r[1]) for r in sc]+[(1e-7,r[1],r[3]*np.sqrt(1e-7)) for r in de if r[0]!=0]
    for z,w,A in cases:
        try:
            ev,err=floquet_check(o,z,w,A);log(' ',z,w,A,*ev,err,bool(ev[0]<1<ev[1]))
        except Exception as exc:log(' ',z,w,A,'FLOQUET CHECK FAILED',repr(exc))

def retry_last(o,w0,K,D):
    z=1e-6;a0=np.sqrt(D/abs(K));coarse=Direct(o,z,w0,18/o.k,2e-8);fine=Direct(o,z,w0,21/o.k,1e-8)
    # Seed the lower branch from the previous damping case. The second maximum
    # can fail to reach zero at this damping; do not discard the lower branch.
    c=coarse.tangent(2.27,.86*a0);f=fine.tangent(c[1],c[0]);change=abs(f[0]-c[0])/f[0];A=np.sqrt(z)*f[0];pred=np.sqrt(z)*a0
    return [z,A,pred,A/pred,*f[1:],change,np.nan]

def main(out,section="all"):
    log('WS10--13 independent verification | numpy',np.__version__,'| Jm,P,Vdc,zeta=',J,P,V,Z)
    log('Phase: cos(Omega*t-theta); Delta_H=unstable minus stable; finite-time BVP with Dirichlet endpoint matching; not an exact infinite-time or global proof.')
    log('Bounded sign-change roots on [0.05,8]; no roots outside interval excluded. No COMSOL or manuscript changes.')
    m=Shell(0);eq,turn,os=pair(m);o=os[0];zerosL,zerosR,cross=spectral(os);w0=zerosL[0];wx=cross[0];K,terms,odd,res=o.second(w0)
    eqf,turnf,of=pair(m,seed=2e-10,dt=.004);w0f=spectral(of)[0][0];Kf,tf,oddf,resf=of[0].second(w0f,tol=4e-10)
    cp=o.Cp(w0);cpf=of[0].Cp(w0f);cd=(o.C(w0+1e-4)[0]-o.C(w0-1e-4)[0])/(2e-4)
    log('\nBASELINE: lock=',LOCK,'equilibria=',eq,'turns=',turn,'k=',o.k)
    log('D_L,D_R=',o.D,os[1].D,'Omega0=',w0,'Omegax=',wx,'K=',K,'K terms=',terms,'odd solvability=',odd,'BVP residual=',res)
    log('Refinement (seed 2e-10, dt .004, BVP tol 4e-10): Omega0=',w0f,'K=',Kf,'Cprime=',cpf,'odd=',oddf,'BVP residual=',resf)
    log('Cprime analytic quadrature=',cp,'central difference h=1e-4=',cd,'root residual=',o.C(w0)[0],'max energy drift=',max(x.drift for x in os))
    log('Use refined baseline for direct predictions. Cprime nonzero:',abs(cpf)>1e-8)
    o=of[0];w0=w0f;K=Kf;cp=cpf;D=o.D
    if section == "retry":
        row=retry_last(o,w0,K,D);log('RETRY lower branch (other branch unresolved):',' '.join(f'{v:.12g}' for v in row));return
    if section != "spectral":
        log('\nWS11 direct local tangencies: zeta, A_num, A_th, R, theta, curvature, dH/dA, H, Htheta, BVPres, scaled root residual, relative refinement change, other local A')
        scaling=[];zvals=[5e-9,1e-8,5e-8,1e-7,5e-7,1e-6];a0=np.sqrt(D/abs(K))
        for z in zvals:
            try:
                coarse=Direct(o,z,w0,18/o.k,2e-8);fine=Direct(o,z,w0,21/o.k,1e-8)
                cands=[coarse.tangent(th,a0) for th in (3*np.pi/4,7*np.pi/4)]
                cc=min(cands,key=lambda v:v[0]);fc=[fine.tangent(c[1],c[0]) for c in cands];f=min(fc,key=lambda v:v[0]);other=max(fc,key=lambda v:v[0]);A=np.sqrt(z)*f[0];pred=np.sqrt(z)*a0;change=abs(f[0]-cc[0])/f[0];row=[z,A,pred,A/pred,*f[1:],change,np.sqrt(z)*other[0]];scaling.append(row);log(' ', ' '.join(f'{v:.12g}' for v in row), 'PASS' if change<.005 else 'REFINEMENT WARNING')
            except Exception as exc:
                log(' ',z,'INITIAL TWO-BRANCH SOLVE FAILED',repr(exc))
                if z==1e-6:
                    try:
                        row=retry_last(o,w0,K,D);scaling.append(row);log(' ',' '.join(f'{v:.12g}' for v in row),'LOWER BRANCH PASS; other branch unresolved' if row[-2]<.005 else 'REFINEMENT WARNING')
                    except Exception as ee:log(' ',z,'UNRESOLVED',repr(ee))
                else:log(' ',z,'UNRESOLVED')
        if len(scaling):sc=report_scaling(scaling,out)
        else:sc=np.empty((0,13));log('No resolved direct tangencies; scaling plot unavailable.')
        log('\nWS10 detuning envelope: xi, Omega, a_th, a_num, relative error, phase, curvature, relative refinement change')
        xx=np.linspace(-4,4,161);env=np.array([envelope(D,K,cp,x) for x in xx]);det=[];z=1e-7
        for xi in [-4,-3,-2,-1,0,1,2,3,4]:
            w=w0+np.sqrt(z)*xi;ac,th=envelope(D,K,cp,xi)
            try:
                if xi==0 and len(sc) and np.any(sc[:,0]==z):
                    r=sc[sc[:,0]==z][0];f=np.array([r[1]/np.sqrt(z),r[4],r[5]]);change=r[-2]
                else:
                    coarse=Direct(o,z,w,18/o.k,2e-8);c=coarse.tangent(th,ac);fine=Direct(o,z,w,21/o.k,1e-8);f=fine.tangent(c[1],c[0]);change=abs(f[0]-c[0])/f[0]
                row=[xi,w,ac,f[0],(f[0]-ac)/ac,f[1],f[2],change];det.append(row);log(' ',' '.join(f'{v:.12g}' for v in row),'PASS' if change<.005 else 'REFINEMENT WARNING')
            except Exception as exc:log(' ',xi,w,ac,'UNRESOLVED',repr(exc))
        de=np.array(det);fig,ax=plt.subplots(figsize=(6.8,4.4));ax.plot(xx,env[:,0],'k-',label='Leading detuning envelope');
        if len(de):ax.plot(de[:,0],de[:,3],'o',label=r'Direct tangencies, $\zeta=10^{-7}$')
        ax.set(xlabel=r'$\xi=(\Omega-\Omega_0)/\sqrt{\zeta}$',ylabel=r'$a_{crit}=V_{AC,crit}/\sqrt{\zeta}$');ax.legend();figsave(fig,out,'ws10_detuning.png')
        audit_floquet(o,w0,sc,de)
    if section == "direct": return
    log('\nWS12 model comparison (A additive forcing normalized separately; B--D cubic coupling)')
    s=eq[1];k=o.k;L=turn[0]-s;R=turn[1]-s;B=(R-L)/2;beta=2*k*k/B**2;betaC=-2*k*k/(L*R);alphaC=3*betaC*(L+R)/4
    log('Comparator parameters s,k,B,beta_sym,alpha_asym,beta_asym:',s,k,B,beta,alphaC,betaC,'s>B:',s>B)
    log('Asymmetric turning values:',[x.at(0)[0]+s for x in [PolyOrbit(k,s,alphaC,betaC,i) for i in (-1,1)]])
    comp={name:[PolyOrbit(k,s,al,be,i,add) for i in (-1,1)] for name,al,be,add in [('A',0,beta,True),('B',0,beta,False),('C',alphaC,betaC,False)]};comp['D']=of
    fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True)
    for ax,(name,p) in zip(axs.flat,comp.items()):
        l,r=p;ls,rs,cr=spectral(p);log(name,'D_L,D_R=',l.D,r.D,'L zeros=',ls,'R zeros=',rs,'crossings=',cr if name!='A' else 'identical thresholds at every frequency')
        if name=='A':log('  exact symmetric D=',2*k*B*B/3,'max Fourier discrepancy=',np.max(abs(l.C(GRID)-GRID*B*In(1,GRID,k))))
        if name=='B':
            for i,orb in zip((-1,1),p):log('  sech^n analytical transform side',i,'max C discrepancy=',np.max(abs(orb.C(GRID)+GRID*Q(GRID,k,s,B,i)/4)))
            ar=roots(lambda w:Q(w,k,s,B,-1),np.linspace(.001,25,2001),1e-12);log('  analytic Q_L roots [0.001,25]=',ar,'Q_L(0)=',Q(0,k,s,B,-1),'Q_L(25)=',Q(25,k,s,B,-1),'max |Q_L|/Q_R in [0.05,8]=',np.max(abs(Q(GRID,k,s,B,-1))/Q(GRID,k,s,B,1)))
            log('  proof: I_n>0 (Gamma product), Q_R=E+O, Q_L=E-O with E,O>0; Q_L(0)<0 since s>B; asymptotic I_n ~ const*omega^(n-1)*exp(-pi*omega/(2k)), so n=4 dominates and Q_L>0 eventually. Equal D prevents reversal.')
        ax.plot(GRID,l.C(GRID)/l.D,label='Left');ax.plot(GRID,r.C(GRID)/r.D,label='Right');ax.axhline(0,color='0.5',lw=.7);ax.set_title(name+' : normalized forcing spectrum');ax.set(ylabel=r'$C_i/D_i$',xlabel=r'$\Omega$');ax.legend()
    figsave(fig,out,'ws12_comparators.png')
    log('\nWS13 incompressible radial shell: eta, D_L, D_R, Omega_x, Omega_0, Cprime, K, K relative refinement, root absolute refinement, odd defect, BVP residual')
    thick=[]
    for eta in [0,.005,.01,.02,.04]:
        try:
            if eta==0:pp=of;zl,zr,xr=spectral(pp);k2=K;od=oddf;re=resf;dk=abs(Kf-terms.sum())/abs(Kf);dw=abs(w0f-zerosL[0])
            else:
                _,_,p=pair(Shell(eta,32),seed=1e-8,dt=.012);z1,_,x1=spectral(p);kc=p[0].second(z1[0],tol=4e-9)[0]
                _,_,pp=pair(Shell(eta,64),seed=5e-10,dt=.006);zl,zr,xr=spectral(pp);k2,_,od,re=pp[0].second(zl[0],tol=8e-10);dk=abs(k2-kc)/abs(k2);dw=abs(zl[0]-z1[0]);log('  eta',eta,'crossing shift',abs(xr[0]-x1[0]) if xr and x1 else 'n/a','energy drift',max(o.drift for o in pp))
            row=[eta,pp[0].D,pp[1].D,xr[0] if xr else np.nan,zl[0],pp[0].Cp(zl[0]),k2,dk,dw,od,re];thick.append(row);log(' ',' '.join(f'{v:.12g}' for v in row),'all roots',zl,zr,xr)
        except Exception as exc:log(' ',eta,'UNRESOLVED',repr(exc))
    log('Thickness sensitivity at eta=0 (one-sided second-order differences; eta>=0): h, C_eta, IFT slope, direct root slope, absolute difference')
    for h in [.001,.0005]:
        try:
            vals=[];ww=[]
            for e in [h,2*h]:
                _,_,p=pair(Shell(e,48),seed=5e-10,dt=.006);vals.append(p[0].C(w0)[0]);ww.append(rr(lambda w:p[0].C(w)[0],w0-.3,w0+.3))
            c0=o.C(w0)[0];ce=(-3*c0+4*vals[0]-vals[1])/(2*h);ift=-ce/cp;fd=(-3*w0+4*ww[0]-ww[1])/(2*h);log(' ',h,ce,ift,fd,abs(ift-fd))
        except Exception as exc:log(' ',h,'UNRESOLVED',repr(exc))
    tt=np.array(thick);fig,ax=plt.subplots(1,2,figsize=(10,4));
    if len(tt):ax[0].plot(tt[:,0],tt[:,3],'o-',label='Threshold reversal');ax[0].plot(tt[:,0],tt[:,4],'s-',label='Forcing zero');ax[1].plot(tt[:,0],tt[:,6],'o-');ax[0].legend()
    ax[0].set(xlabel=r'$H/A$',ylabel='Frequency');ax[1].set(xlabel=r'$H/A$',ylabel=r'$K_L$');figsave(fig,out,'ws13_thickness_continuation.png')
    log('\nFinished. Numerical tangencies are finite-time branch solutions, not proof that no other global tangency exists. Shell results are incompressible radial, not FEM verification. No new COMSOL runs.')

def assemble(out):
    # Optional stage-log assembly: original full run plus the separately executed
    # continuation retry. Default invocation solves everything without these logs.
    full=(out/'run.log').read_text();retry=(out/'retry_check'/'run.log').read_text();marker='RETRY lower branch (other branch unresolved):'
    row=np.array([float(x) for x in retry.split(marker)[-1].strip().split()]);assert len(row)==13
    start=full.index('WS11 direct local tangencies:');end=full.index('WS10 detuning envelope:');part=full[start:end];lines=part.splitlines();sc=[]
    for l in lines:
        if l.startswith('  ') and l.endswith(' PASS'):
            v=[float(x) for x in l.split()[:-1]];assert len(v)==13;sc.append(v)
    assert len(sc)==5 and row[0]==1e-6
    sc=np.vstack([sc,row]);base=full[:start];log(base.rstrip());log(lines[0]);log('Initial sixth-case two-branch attempt failed; continuation restart resolved lower-phase branch. Competing branch remains unresolved.')
    for r in sc:log(' ',' '.join(f'{x:.12g}' for x in r),'LOWER BRANCH PASS; other branch unresolved' if np.isnan(r[-1]) else 'PASS')
    for l in lines:
        if 'UNRESOLVED' in l:log('Original failed attempt:',l.strip())
    sc=report_scaling(sc,out)
    s2=full[end:];e=s2.index('WS12 model comparison');detpart=s2[:e];log('\n'+detpart.rstrip());de=[]
    for l in detpart.splitlines():
        if l.startswith('  ') and l.endswith(' PASS'):de.append([float(x) for x in l.split()[:-1]])
    assert len(de)==9;de=np.asarray(de)
    log('Detuning max absolute relative discrepancy=',np.max(abs(de[:,4])),'max discrepancy for |xi|>=2=',np.max(abs(de[abs(de[:,0])>=2,4])))
    # New verification of saddle hyperbolicity; all values computed from the same ODE.
    m=Shell(0);eq,turn=m.geom();o=Orbit(m,eq[1],turn[0],seed=2e-10,dt=.004);w0=rr(lambda w:o.C(w)[0],2.5,2.9);audit_floquet(o,w0,sc,de)
    # Render the four original plots at 1000 dpi from numerical data, never by raster upscaling.
    K=float(base.split("K= ")[-1].split()[0]);D=o.D;cp=o.Cp(w0);xx=np.linspace(-4,4,161);env=np.array([envelope(D,K,cp,x) for x in xx]);fig,ax=plt.subplots(figsize=(6.8,4.4));ax.plot(xx,env[:,0],'k-',label='Leading detuning envelope');ax.plot(de[:,0],de[:,3],'o',label=r'Direct tangencies, $\zeta=10^{-7}$');ax.set(xlabel=r'$\xi=(\Omega-\Omega_0)/\sqrt{\zeta}$',ylabel=r'$a_{crit}=V_{AC,crit}/\sqrt{\zeta}$');ax.legend();figsave(fig,out,'ws10_detuning.png')
    r=Orbit(m,eq[1],turn[1],seed=2e-10,dt=.004);s=eq[1];k=o.k;L=turn[0]-s;R=turn[1]-s;B=(R-L)/2;beta=2*k*k/B**2;betaC=-2*k*k/(L*R);alphaC=3*betaC*(L+R)/4
    comp={name:[PolyOrbit(k,s,al,be,i,add) for i in (-1,1)] for name,al,be,add in [('A',0,beta,True),('B',0,beta,False),('C',alphaC,betaC,False)]};comp['D']=[o,r];fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True)
    for ax,(name,p) in zip(axs.flat,comp.items()):
        l,r=p;ax.plot(GRID,l.C(GRID)/l.D,label='Left');ax.plot(GRID,r.C(GRID)/r.D,label='Right');ax.axhline(0,color='0.5',lw=.7);ax.set_title(name+' : normalized forcing spectrum');ax.set(ylabel=r'$C_i/D_i$',xlabel=r'$\Omega$');ax.legend()
    figsave(fig,out,'ws12_comparators.png')
    thickpart=s2.split('WS13 incompressible radial shell:')[1].split('Thickness sensitivity')[0];tt=np.array([[float(x) for x in l.split('all roots')[0].split()] for l in thickpart.splitlines() if 'all roots' in l]);assert len(tt)==5
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(tt[:,0],tt[:,3],'o-',label='Threshold reversal');ax[0].plot(tt[:,0],tt[:,4],'s-',label='Forcing zero');ax[1].plot(tt[:,0],tt[:,6],'o-');ax[0].legend();ax[0].set(xlabel=r'$H/A$',ylabel='Frequency');ax[1].set(xlabel=r'$H/A$',ylabel=r'$K_L$');figsave(fig,out,'ws13_thickness_continuation.png')
    log('All four plots rendered directly from numerical data at 1000 dpi.')
    log('\n'+s2[e:].rstrip());log('\nASSEMBLY: original full executed run, separate lower-branch continuation retry, and periodic-saddle Floquet audit. Run default command to reproduce directly. All non-convergence retained explicitly.')

class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,s):
        for f in self.streams:f.write(s)
    def flush(self):
        for f in self.streams:f.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--section',choices=['all','spectral','direct','retry','assemble'],default='all');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'ws10_to_ws13_summary.txt').open('w') as f:
        old=sys.stdout;sys.stdout=Tee(old,f)
        try:
            if a.section=='assemble':assemble(a.out)
            else:main(a.out,a.section)
        finally:sys.stdout=old
