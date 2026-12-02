"""Independent radial Gent shell audit. Python 3; NumPy/SciPy; Matplotlib for figure only.
Run: python finite_thickness_audit.py
Optional COMSOL TXT exports in the repository's comsol/exports/ directory
(or next to this script for standalone reruns) are read and verified when present.
No COMSOL runtime or fitted material constants are used.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, root
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss, Legendre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
JM,P,VDC,VAC,ZETA=30.,1.2,.1,.005,.05
ETAS=np.array([0.,.001,.005,.01,.02,.05,.1])
# Full precision from the user's COMSOL 6.4 tables 17--20.
FEM=np.array([1.292658843004441,2.9472106873573756,1.1574692694630453,1.9233090692316537])
FEM_PP=0.04673045249837693 # previous refined transient audit; checked against export if present
TIMES=np.linspace(0,10*np.pi,1001)

def load_export(name):
    p=OUT.parent/'comsol'/'exports'/name
    if not p.exists(): p=OUT/name
    return np.loadtxt(p,comments='%') if p.exists() else None

def fem_refs():
    names=['comsol_equilibrium_left_mesh384.txt','comsol_equilibrium_right_mesh384.txt',
           'comsol_eigenfrequency_left_mesh384.txt','comsol_eigenfrequency_right_mesh384.txt']
    vals=[]
    for i,n in enumerate(names):
        d=load_export(n)
        if d is None: vals.append(FEM[i]); continue
        if i<2: vals.append(float(d[0])); assert np.allclose(d[2:],[24000.,336.06681885794967])
        else:
            j=np.argmax(d[:,4]); assert d[j,4]>.99 and d[j,2]==0
            vals.append(d[j,3])
    assert np.allclose(vals,FEM,rtol=1e-12,atol=1e-12)
    dat=load_export('comsol_transient_mesh384.txt')
    if dat is not None:
        assert dat.shape==(1001,8) and np.isfinite(dat).all()
        assert np.allclose(dat[:,2],TIMES) and np.allclose(dat[:,7],VDC+VAC*np.sin(TIMES))
        return np.array(vals),np.ptp(dat[:,4]),dat[:,4]
    return np.array(vals),FEM_PP,None

class Thick:
    def __init__(self,eta,n=64,elastic=True,electric=True,inertia=True):
        self.e=eta; self.elastic=elastic; self.electric=electric; self.inertia=inertia
        x,w=leggauss(n); self.x=1+eta*(x+1)/2; self.w=w/2
    def parts(self,a):
        e=self.e; x=self.x
        r=np.cbrt(a**3+x**3-1) if e and self.elastic else np.full_like(x,a)
        if e and self.elastic:
            l=r/x; l1=a*a/(x*r*r); l2=2*a/(x*r*r)-2*a**4/(x*r**5); weight=self.w*x*x
        else:
            l=np.full_like(x,a); l1=np.ones_like(x); l2=np.zeros_like(x); weight=self.w
        I=2*l*l+l**-4; I1=4*(l-l**-5); I2=4+20*l**-6
        D=1-(I-3)/JM
        if np.any(D<=0): raise ValueError('Gent locking exceeded')
        W=-JM/2*np.log(D); W1=I1/(2*D); W2=I2/(2*D)+I1**2/(2*JM*D**2)
        E=np.array([np.dot(weight,W),np.dot(weight,W1*l1),np.dot(weight,W2*l1*l1+W1*l2)])
        # Rationalized capacitance, differentiating products exactly.
        b=np.cbrt(a**3+e*(3+3*e+e*e)); b1=a*a/b**2; b2=2*a/b**2-2*a**4/b**5
        d=3+3*e+e*e
        g=(a*b**3+a*a*b*b+a**3*b)/d
        g1=(b**3+3*a*b*b*b1+2*a*b*b+2*a*a*b*b1+3*a*a*b+a**3*b1)/d
        g2=(6*b*b*b1+a*(6*b*b1*b1+3*b*b*b2)+2*b*b+8*a*b*b1+2*a*a*(b1*b1+b*b2)+6*a*b+6*a*a*b1+a**3*b2)/d
        if not e: g,g1,g2=a**4,4*a**3,12*a*a
        m=a**4/g if self.inertia else 1.; m1=m*(4/a-g1/g) if self.inertia else 0.
        G=np.array([g,g1,g2]) if self.electric else np.array([a**4,4*a**3,12*a*a])
        return E,G,m,m1
    def eval(self,a,v=VDC):
        E,G,m,m1=self.parts(a)
        U=E-.5*v*v*G-P*np.array([a**3/3,a*a,2*a])
        return U,m,m1
    def pressure(self,a,v=VDC):
        E,G,_,_=self.parts(a); return (E[1]-.5*v*v*G[1])/a**2
    def eq(self):
        # Split at known baseline intervals, verify all roots by independent scan.
        f=lambda a:self.eval(a)[0][1]
        grid=np.linspace(.8,3.4,501); fs=np.array([f(x) for x in grid]);
        rr=np.array([brentq(f,x,y,xtol=1e-14) for x,y,fx,fy in zip(grid[:-1],grid[1:],fs[:-1],fs[1:]) if fx*fy<0])
        # At some eta a fold can annihilate two roots: do not manufacture roots.
        ww=np.array([self.eval(a)[0][2]/self.eval(a)[1] for a in rr]); assert max(abs(f(a)) for a in rr)<1e-10
        return rr,ww
    def transient(self,a,rtol=1e-11,atol=1e-13):
        def rhs(t,y):
            l,v=y; U,m,m1=self.eval(l,VDC+VAC*np.sin(t)); return [v,-ZETA*v-(U[1]+.5*m1*v*v)/m]
        sol=solve_ivp(rhs,(0,TIMES[-1]),[a,0.],method='DOP853',t_eval=TIMES,rtol=rtol,atol=atol,max_step=.1)
        assert sol.success; return sol.y[0]
    def linear(self,a,omega=None,zeta=ZETA):
        U,m,_=self.eval(a); _,G,_,_=self.parts(a); om2=U[2]/m if omega is None else omega**2
        F=VDC*VAC*G[1]/m
        s=solve_ivp(lambda t,y:[y[1],-zeta*y[1]-om2*y[0]+F*np.sin(t)],(0,TIMES[-1]),[0.,0.],t_eval=TIMES,method='DOP853',rtol=1e-12,atol=1e-14,max_step=.1)
        assert s.success; return a+s.y[0]

class Compressible:
    """Independent radial Ritz model: J(s)=1+sum c_j P_j(2s-1), s=(x^3-1)/delta.
    Exact mass and energy quadratures, analytic gradient/Hessian, no fitting.
    q=(a^3,c_0,...). isochoric Gent matches documented native split; full invariant
    variant is a separate constitutive sensitivity, not a claimed COMSOL model.
    """
    def __init__(self,eta,K,degree=5,n=96,iso=True):
        self.e=eta; self.K=K; self.iso=iso; self.delta=(1+eta)**3-1
        z,w=leggauss(n); s=(z+1)/2; self.w=w/2*self.delta/(3*eta); self.x=(1+self.delta*s)**(1/3)
        L=[Legendre.basis(j) for j in range(degree+1)]
        self.B=np.column_stack([np.zeros(n)]+[p(z) for p in L]);
        self.A=np.column_stack([np.ones(n)]+[self.delta*(p.integ()(z)-p.integ()(-1))/2 for p in L]);
        self.R0=self.delta*s; self.end=np.r_[1.,self.delta,np.zeros(degree)]; self.start=np.r_[1.,np.zeros(degree+1)]
    def calc(self,q,v=VDC):
        R3=self.R0+self.A@q; J=1+self.B@q
        if np.min(R3)<=0 or np.min(J)<=0: raise ValueError('nonpositive volume')
        r=R3**(1/3); L=np.log(r/self.x); Z=np.log(J)
        dL=self.A/(3*R3[:,None]); dZ=self.B/J[:,None]
        hL=-np.einsum('ni,nj->nij',dL,dL)*3; hZ=-np.einsum('ni,nj->nij',dZ,dZ)
        k1,k2=(4/3,-2/3) if self.iso else (2.,0.)
        f1=np.exp(k1*Z-4*L); f2=2*np.exp(k2*Z+2*L)
        g1=k1*dZ-4*dL; g2=k2*dZ+2*dL
        h1=k1*hZ-4*hL; h2=k2*hZ+2*hL
        I=f1+f2; D=1-(I-3)/JM
        if np.min(D)<=0: raise ValueError('Gent lock')
        dI=f1[:,None]*g1+f2[:,None]*g2
        hI=f1[:,None,None]*(h1+np.einsum('ni,nj->nij',g1,g1))+f2[:,None,None]*(h2+np.einsum('ni,nj->nij',g2,g2))
        W=-JM/2*np.log(D)+self.K/2*(J-1)**2
        dW=dI/(2*D[:,None])+self.K*(J-1)[:,None]*self.B
        hW=hI/(2*D[:,None,None])+np.einsum('ni,nj->nij',dI,dI)/(2*JM*D[:,None,None]**2)+self.K*np.einsum('ni,nj->nij',self.B,self.B)
        a=q[0]**(1/3); b=(self.delta+self.end@q)**(1/3)
        Dcap=1/a-1/b
        dD=(-self.start/a**4+self.end/b**4)/3
        hD=4/9*(np.outer(self.start,self.start)/a**7-np.outer(self.end,self.end)/b**7)
        g=self.e/Dcap; dg=-self.e*dD/Dcap**2; hg=self.e*(2*np.outer(dD,dD)/Dcap**3-hD/Dcap**2)
        U=self.w@W-P*q[0]/3-.5*v*v*g
        grad=self.w@dW-P*self.start/3-.5*v*v*dg
        H=np.einsum('n,nij->ij',self.w,hW)-.5*v*v*hg
        dr=self.A/(3*r[:,None]**2); M=np.einsum('n,ni,nj->ij',self.w,dr,dr)
        return U,grad,H,M,J
    def solve(self,a):
        q0=np.r_[a**3,np.zeros(len(self.start)-1)]
        sol=root(lambda q:self.calc(q)[1],q0,jac=lambda q:self.calc(q)[2],tol=1e-10)
        U,g,H,M,J=self.calc(sol.x); residual=np.linalg.norm(g,np.inf); assert residual<2e-9,(sol.message,residual)
        eig=eigh(H,M,eigvals_only=True); return sol.x[0]**(1/3),eig[0],np.max(abs(J-1)),residual

def fmt(x): return f'{x:.16g}'
def values(rr,ww):
    # label roots by ordering if 3; if one root remains it is not silently called L.
    return [rr[0],rr[1],rr[2],np.sqrt(ww[0]),np.sqrt(ww[2])] if len(rr)==3 else None

def main():
    fem,fem_pp,fem_y=fem_refs()
    print('FINITE THICKNESS AUDIT | nondimensional energy 4*pi*mu*A^3*eta; time A*sqrt(rho/mu)')
    print('COMSOL right omega from actual Table 18:',fmt(fem[3]),'; prompt 1.6626 is inconsistent and not used.')
    print('FEM pp:',fmt(fem_pp),' (full export read)' if fem_y is not None else ' (recorded reference)')
    print('\nTASK 2: eta, roots L/s/R, omega L/R, saddle omega^2; all values from radial quadrature')
    rows=[]
    for e in ETAS:
        mod=Thick(e); rr,ww=mod.eq(); rr2,ww2=Thick(e,128).eq(); assert np.allclose(rr,rr2,rtol=0,atol=1e-12) and np.allclose(ww,ww2,rtol=0,atol=1e-11)
        val=values(rr,ww); rows.append(val)
        print(fmt(e),' roots=',','.join(map(fmt,rr)),' omega^2=',','.join(map(fmt,ww)), ' omega L/R=',','.join(map(fmt,[np.sqrt(ww[0]),np.sqrt(ww[-1])])) if len(rr)==3 else 'not three roots')
    base=np.array(rows[0]); thick=np.array(rows[4]); ids=[0,2,3,4]; x0=base[ids]; x1=thick[ids]
    print('\nquantity | membrane | thick | FEM | fraction FEM shift explained (%) | residual FEM-thick | residual % of FEM')
    for name,a,b,c in zip(['lambda_L','lambda_R','omega_L','omega_R'],x0,x1,fem): print(name,*map(fmt,[a,b,c,100*(b-a)/(c-a),c-b,100*(c-b)/c]),sep=' | ')
    print('\nTASK 1/4: geometry at exact finite thickness equilibrium (local stretch, capacitance, elastic force, mass)')
    m0=Thick(0); m2=Thick(.02)
    for a in thick[[0,1,2]]:
        E,G,m,mp=m2.parts(a); E0,G0,_,_=m0.parts(a); b=np.cbrt(a**3+1.02**3-1)
        print('a,b_outer_stretch,gradient%,g/a^4,first_order_g/a^4,gprime/(4a^3),elastic_force_ratio,m,mprime:',*[fmt(y) for y in [a,b/1.02,100*(b/1.02/a-1),G[0]/a**4,1+.02*(2/a**3-1),G[1]/G0[1],E[1]/E0[1],m,mp]])
    print('\nSequential ablation (order dependent): elastic geometry, then curvature, then inertia')
    for tag,mod in [('membrane',m0),('elastic only',Thick(.02,electric=False,inertia=False)),('elastic+electrical',Thick(.02,inertia=False)),('all',m2)]:
        rr,ww=mod.eq(); print(tag, *map(fmt,values(rr,ww)))
    print('\nTASK 3: 5 cycles from respective DC equilibria, sampled on COMSOL time grid')
    y0=m0.transient(base[0]); y2=m2.transient(thick[0]); y0b=m0.transient(base[0],1e-13,1e-15); y2b=m2.transient(thick[0],1e-13,1e-15)
    print('DOP853 refinement Linf:',fmt(np.max(abs(y0-y0b))),fmt(np.max(abs(y2-y2b))))
    lin0=m0.linear(base[0]); lin2=m2.linear(thick[0]); detuned=m0.linear(base[0],omega=fem[2]); det2=m2.linear(thick[0],omega=fem[2])
    for tag,y in [('membrane nonlinear',y0),('thick nonlinear',y2),('membrane linear',lin0),('thick linear',lin2),('membrane linear FEM omega only',detuned),('thick linear FEM omega only',det2)]:
        print(tag,'initial/min/max/final/pp:',*map(fmt,[y[0],y.min(),y.max(),y[-1],np.ptp(y)]))
    print('FEM pp, exact thick/membrane pp ratio, FEM/membrane pp ratio, FEM pp shift explained %:',*map(fmt,[fem_pp,np.ptp(y2)/np.ptp(y0),fem_pp/np.ptp(y0),100*(np.ptp(y2)-np.ptp(y0))/(fem_pp-np.ptp(y0))]))
    if fem_y is not None:
        for tag,y in [('membrane',y0),('thick',y2),('thick linear',lin2),('thick linear FEM omega',det2)]: print('centered RMSE',tag,fmt(np.sqrt(np.mean(((fem_y-fem_y[0])-(y-y[0]))**2))))
    print('\nTASK 4: radial compressible Ritz | split Gent (isochoric) and alternative full I1 + penalty')
    print('law K/mu branch lambda omega (signed omega^2 if unstable) max|J-1| residual grad degree-refinement max abs delta lambda/omega^2')
    comp=[]
    for iso in (True,False):
        for K in [100,1000,10000]:
            vals=[]
            for i,a in enumerate(thick[:3]):
                c=Compressible(.02,K,degree=5,iso=iso).solve(a); c2=Compressible(.02,K,degree=8,n=128,iso=iso).solve(a)
                err=max(abs(c[0]-c2[0]),abs(c[1]-c2[1])); assert err<2e-6,(K,i,err)
                print('iso' if iso else 'full',K,'LsR'[i],fmt(c2[0]),fmt(np.sqrt(c2[1]) if c2[1]>0 else c2[1]),fmt(c2[2]),fmt(c2[3]),fmt(err))
                vals.append(c2)
            if iso: comp.append(vals)
    pred=np.array([comp[1][0][0],comp[1][2][0],np.sqrt(comp[1][0][1]),np.sqrt(comp[1][2][1])]); print('split K=1000 prediction | FEM | FEM-minus-pred | percent FEM shift explained cumulatively')
    for tag,a,b,c in zip(['lambda_L','lambda_R','omega_L','omega_R'],x0,pred,fem): print(tag,*map(fmt,[b,c,c-b,100*(b-a)/(c-a)]))
    # Independent compressible linearized modal transient, exact mass matrix and force derivative.
    # Retain all radial Ritz eigenmodes, not only the breathing mode. No transient fit.
    c=Compressible(.02,1000,degree=8,n=128)
    q=root(lambda q:c.calc(q)[1],np.r_[pred[0]**3,np.zeros(len(c.start)-1)],jac=lambda q:c.calc(q)[2],tol=1e-10).x
    U,grad,H,M,J=c.calc(q); ev,S=eigh(H,M)
    F=-(c.calc(q,1.)[1]-c.calc(q,0.)[1])*2*VDC*VAC
    def modal_response(damping):
        w=np.sqrt(ev-damping**2/4); amp=S.T@F/(ev-1+1j*damping)
        modes=np.imag(amp[:,None]*np.exp(1j*TIMES))-np.exp(-damping*TIMES/2)*(np.imag(amp)[:,None]*np.cos(w[:,None]*TIMES)+(np.real(amp)+damping/2*np.imag(amp))[:,None]/w[:,None]*np.sin(w[:,None]*TIMES))
        return q[0]**(1/3)+(S@modes)[0]/(3*q[0]**(2/3))
    for zeta in [ZETA,0.]:
        yy=modal_response(zeta)
        print('compressible linear Ritz (K=1000), damping, pp, centered FEM RMSE:',fmt(zeta),fmt(np.ptp(yy)),fmt(np.sqrt(np.mean(((yy-yy[0])-(fem_y-fem_y[0]))**2))) if fem_y is not None else 'n/a')
    print('Nonlinear compressible transient not verified; attempted stiff integration exceeded execution budget. Linear diagnostic is not a substitute.')
    # Compare all pressure samples from the actual export when available.
    dat=load_export('comsol_equilibrium_mesh96.txt')
    if dat is not None:
        assert dat.shape==(53,6)
        for tag,mod in [('membrane',m0),('thick',m2)]: print('static pressure RMSE vs FEM (53 samples)',tag,fmt(np.sqrt(np.mean((np.array([mod.pressure(a) for a in dat[:,0]])-dat[:,-1])**2))))
        pressures=[]
        for a in dat[:,0]:
            q0=a**3; guess=np.zeros(len(c.start)-1)
            sol=root(lambda v:c.calc(np.r_[q0,v])[1][1:],guess,jac=lambda v:c.calc(np.r_[q0,v])[2][1:,1:],tol=1e-10)
            grad=c.calc(np.r_[q0,sol.x])[1]; assert np.linalg.norm(grad[1:],np.inf)<2e-9
            pressures.append(P+3*grad[0])
        diff=np.array(pressures)-dat[:,-1]
        print('static pressure RMSE vs FEM (53 samples) split K=1000',fmt(np.sqrt(np.mean(diff**2))), 'max abs',fmt(np.max(abs(diff))))
    print('No direct COMSOL K sweep, boundary/field data or solver quadrature audit is available; residual cannot be uniquely attributed.')
    # Figure (one multi-panel publication-oriented output).
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,ax=plt.subplots(2,2,figsize=(11,7.6),layout='constrained')
    for i,label in enumerate(['Left','Saddle','Right']):
        ax[0,0].plot(ETAS,[v[i] if v is not None else np.nan for v in rows],marker='o',label=label)
    ax[0,0].scatter([.02,.02],fem[:2],marker='x',s=65,c='k',label='COMSOL'); ax[0,0].set(xlabel=r'$H/A$',ylabel=r'Equilibrium $\lambda_a$',title='(a) Equilibrium branches'); ax[0,0].legend(fontsize=8)
    for i,label in zip([3,4],['Left','Right']): ax[0,1].plot(ETAS,[v[i] if v is not None else np.nan for v in rows],marker='o',label=label)
    ax[0,1].scatter([.02,.02],fem[2:],marker='x',s=65,c='k',label='COMSOL'); ax[0,1].axhline(1,ls=':',c='gray',label='Drive'); ax[0,1].set(xlabel=r'$H/A$',ylabel=r'$\omega$',title='(b) Undamped radial frequencies'); ax[0,1].legend(fontsize=8)
    ax[1,0].plot(TIMES,y0-y0[0],label='Membrane'); ax[1,0].plot(TIMES,y2-y2[0],label='Exact shell, H/A=0.02',ls='--')
    if fem_y is not None: ax[1,0].plot(TIMES,fem_y-fem_y[0],label='COMSOL',lw=1,alpha=.75)
    ylin=modal_response(ZETA); ax[1,0].plot(TIMES,ylin-ylin[0],label='Compressible Ritz (linear)',ls=':',lw=1.1)
    ax[1,0].set(xlabel=r'$\tau$',ylabel=r'$\lambda_a(\tau)-\lambda_a(0)$',title='(c) Five-cycle startup response'); ax[1,0].legend(fontsize=8)
    K=np.array([100,1000,10000]);
    for i,label in [(0,'Left'),(2,'Right')]:
        ref=np.sqrt(m2.eq()[1][i]); vals=np.array([np.sqrt(v[i][1]) for v in comp]); ax[1,1].semilogx(K,100*(vals/ref-1),marker='o',label=label)
    ax[1,1].axhline(0,c='gray',ls=':'); ax[1,1].set(xlabel=r'$\kappa/\mu$',ylabel='Frequency change from incompressible (%)',title='(d) Radial compressibility sensitivity'); ax[1,1].legend(fontsize=8)
    fig.savefig(OUT/'ws_fig5_thickness_audit.png',dpi=300); plt.close(fig)
    print('Figure saved: ws_fig5_thickness_audit.png')

if __name__=='__main__':
    import contextlib,sys
    class Tee:
        def __init__(self,*streams): self.streams=streams
        def write(self,s):
            for f in self.streams: f.write(s)
        def flush(self):
            for f in self.streams: f.flush()
    with open(OUT/'finite_thickness_audit_summary.txt','w',encoding='utf-8') as f, contextlib.redirect_stdout(Tee(sys.stdout,f)):
        main()
