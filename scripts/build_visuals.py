#!/usr/bin/env python3
"""Render the Gent showcase from the recovered scientific code and NPZ maps.
Breathing: illustrative conservative above-saddle orbit, not a perturbed homoclinic orbit.
Transport: original capture labels only, no new simulation or interpolated classifications.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'assets'; A.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'nonlinear_dynamics'))
from ws_upgrade_verify import Model, Orbit, reversal, zeros
BG='#0B0F19'; C='#38BDF8'; B='#F59E0B'; R='#F43F5E'; W='#EAF3FA'; D='#93A9BF'; G='#253449'
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,'text.color':W,'axes.labelcolor':W,'axes.edgecolor':G,'xtick.color':D,'ytick.color':D,'grid.color':G,'font.size':10})
m=Model(30.,1.2,.1); eq,turn=m.geom(); s=eq[1]; Es=m.U(s); os=[Orbit(m,s,x) for x in turn]
def heading(f,t,sub):
    f.text(.04,.96,t,fontsize=18,weight='bold',va='top'); f.text(.04,.88,sub,fontsize=10,color=D,va='top')
def shell(a,r,cut=False):
    b=np.cbrt(r**3+1.02**3-1); p,t=np.meshgrid(np.linspace(.25*np.pi,1.75*np.pi,60) if cut else np.linspace(0,2*np.pi,44),np.linspace(0,np.pi,32))
    for q,c,alpha in ([(r,B,.6),(b,C,.65)] if cut else [(b,C,.88)]):
        x,y,z=q*np.sin(t)*np.cos(p),q*np.sin(t)*np.sin(p),q*np.cos(t); a.plot_surface(x,y,z,color=c,alpha=alpha,linewidth=0,rstride=2,cstride=2); a.plot_wireframe(x,y,z,rstride=5,cstride=6,color=c,lw=.45,alpha=.8)
    if cut:
        tt=np.linspace(0,np.pi,80)
        for pp in (.25*np.pi,1.75*np.pi):
            for q,c in [(r,B),(b,C)]: a.plot(q*np.sin(tt)*np.cos(pp),q*np.sin(tt)*np.sin(pp),q*np.cos(tt),color=c,lw=2)
        for pp in (-.2,0,.2):
            for t0 in np.linspace(.6,2.5,5):
                n=np.array([np.sin(t0)*np.cos(pp),np.sin(t0)*np.sin(pp),np.cos(t0)]); a.quiver(*(r*n),*(.15*r*n),color=R,arrow_length_ratio=.35,lw=.9)
    a.set_axis_off(); a.set_box_aspect((1,1,1)); a.view_init(18,-12 if cut else -45); lim=1.2*(b if cut else turn[1]+.2); a.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim))
def axes3(a):
    for x in (a.xaxis,a.yaxis,a.zaxis): x.pane.set_facecolor(BG); x.pane.set_edgecolor(G)
    a.tick_params(labelsize=8)
def hero():
    f=plt.figure(figsize=(16,7),dpi=100); heading(f,'GENT BALLOON // NONLINEAR DYNAMICS','Homoclinic Splitting · Interwell Transport · Finite-Thickness Electromechanics'); a=f.add_axes([.03,.13,.44,.64],projection='3d'); shell(a,1.,True); f.text(.05,.79,'01 / ELECTROELASTIC SHELL',color=C,weight='bold'); f.text(.05,.08,'Reference H/A = 0.02 · radial field directions (arrows enlarged)',color=D)
    a=f.add_axes([.49,.14,.46,.64],projection='3d'); x=np.linspace(.98,3.23,150); v=np.linspace(-.7,.7,48); X,V=np.meshgrid(x,v); q=m.U(eq[2]); a.plot_surface(X,V,m.U(X)+.5*V**2-q,cmap='winter',alpha=.85,linewidth=0,rstride=2,cstride=2); a.plot(x,np.zeros_like(x),m.U(x)-q,c=W,lw=2); a.set(xlabel='stretch λ',ylabel='velocity',zlabel='shifted energy'); a.view_init(28,-65); axes3(a); f.text(.51,.79,'02 / ASYMMETRIC ENERGY LANDSCAPE',color=C,weight='bold')
    for i,(name,c) in enumerate(zip(['LEFT CENTER','SADDLE','RIGHT CENTER'],[C,R,B])): a.scatter(eq[i],0,m.U(eq[i])-q,c=c,s=35,depthshade=False); f.text(.51+i*.15,.065,f'{name}\nλ = {eq[i]:.3f}',color=c,weight='bold')
    f.savefig(A/'hero_3d_balloon.png'); plt.close(f)
def branches():
    for o,c in zip(os,(C,B)):
        x=np.linspace(min(s,o.turn),max(s,o.turn),400); v=np.sqrt(np.maximum(0,2*(Es-m.U(x)))); yield x,v,c
def manifold():
    f=plt.figure(figsize=(14,6.5),dpi=100); heading(f,'HOMOCLINIC GEOMETRY // CHANNEL REVERSAL','Phase-lifted conservative separatrix · first-order Melnikov predictions'); a=f.add_axes([.04,.15,.41,.64],projection='3d')
    for x,v,c in branches():
        for p in np.linspace(0,2*np.pi,12):
            for k in (-1,1): a.plot(x,k*v,np.full_like(x,p),c=c,lw=.8,alpha=.65)
    a.set(xlabel='stretch λ',ylabel='velocity',zlabel='forcing phase'); a.view_init(23,-60); axes3(a); f.text(.05,.07,'Reference tube, not a computed perturbed manifold.',color=D,fontsize=9)
    a=f.add_axes([.55,.19,.41,.58]); x=np.linspace(.08,4.,1200); wx=reversal(os,np.linspace(.05,1,200))[0]; wz=zeros(os[0],np.linspace(2.,3.,300))[0]
    for o,c,label in zip(os,(C,B),('Left loop','Right loop')):
        y=o.critical(x); y[np.abs(x-wz)<.008 if o is os[0] else np.zeros_like(x,dtype=bool)]=np.nan; a.plot(x,y,c=c,lw=6,alpha=.13); a.plot(x,y,c=c,lw=1.8,label=label)
    a.set_yscale('log'); a.set(xlabel='frequency Ω',ylabel='critical AC voltage',xlim=(.08,4),ylim=(.001,30)); a.grid(alpha=.22,which='both'); a.legend(facecolor=BG,edgecolor=G,labelcolor=W); a.axvline(wx,c=W,ls=':',lw=1); a.axvline(wz,c=R,ls='--',lw=1); a.scatter(wx,os[0].critical(wx)[0],c=W,s=25); a.text(wx+.07,.0023,f'Ω× = {wx:.6f}',fontsize=9); a.text(wz+.06,8,f'Ω₀ = {wz:.6f}\nforcing zero',color=R,fontsize=9); f.savefig(A/'separatrix_3d_manifold.png'); plt.close(f)
def frame(f):
    f.canvas.draw(); im=Image.fromarray(np.asarray(f.canvas.buffer_rgba()).copy()).convert('RGB'); plt.close(f); return im
def gif(frames,name,duration):
    p=A/name
    for scale,colors in [(1,96),(.85,80),(.7,64),(.55,48)]:
        fs=[im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS).quantize(colors=colors,dither=Image.Dither.NONE) for im in frames]; fs[0].save(p,save_all=True,append_images=fs[1:],duration=duration,loop=0,disposal=2,optimize=True)
        with Image.open(p) as im:
            if p.stat().st_size<4500000 and im.n_frames==len(frames): return
    raise RuntimeError(f'GIF constraint failed: {name}')
def breathing():
    E=Es+.035; lo=brentq(lambda x:m.U(x)-E,m.lock[0]+1e-7,turn[0]); hi=brentq(lambda x:m.U(x)-E,turn[1],m.lock[1]-1e-7)
    def event(t,y): return y[1]
    event.direction=-1; event.terminal=True; rhs=lambda t,y:[y[1],m.F(y[0])]
    sol=solve_ivp(rhs,(0,200),[lo,0.],events=event,rtol=1e-11,atol=1e-13,max_step=.08,method='DOP853'); assert sol.success and len(sol.t_events[0])==1
    T=2*sol.t_events[0][0]; y=solve_ivp(rhs,(0,T),[lo,0.],t_eval=np.linspace(0,T,60,endpoint=False),rtol=1e-11,atol=1e-13,max_step=.08,method='DOP853'); assert y.success and np.max(abs(.5*y.y[1]**2+m.U(y.y[0])-E))<1e-7
    fs=[]; xx=np.linspace(lo,hi,350); vv=np.sqrt(np.maximum(0,2*(E-m.U(xx))))
    for k,(x,v) in enumerate(y.y.T):
        f=plt.figure(figsize=(9,4.5),dpi=85); heading(f,'INTERWELL BREATHING','Conservative demonstration (AC and damping off) · exact DC Gent potential'); a=f.add_axes([.025,.09,.46,.70],projection='3d'); shell(a,x); f.text(.05,.10,f'λ = {x:.3f}  |  phase {k+1:02d}/60',color=C,weight='bold'); a=f.add_axes([.55,.18,.41,.61]);
        for xp,vp,c in branches():
            for sign in (-1,1): a.plot(xp,sign*vp,c=c,lw=5,alpha=.13); a.plot(xp,sign*vp,c=c,lw=1.4)
        a.plot(xx,vv,c=D,ls=':',lw=1); a.plot(xx,-vv,c=D,ls=':',lw=1); a.scatter(x,v,s=120,c=R,alpha=.25,zorder=8); a.scatter(x,v,s=35,c=R,edgecolor=W,zorder=9); a.set(xlabel='stretch λ',ylabel='velocity',xlim=(lo-.1,hi+.1),ylim=(-1.12*vv.max(),1.12*vv.max())); a.grid(alpha=.25); fs.append(frame(f))
    gif(fs,'breathing_3d_anim.gif',50)
def transport():
    data=[]
    for w in (.3,1.):
        with np.load(ROOT/'nonlinear_dynamics'/f'ws_maps_{w:g}.npz',allow_pickle=False) as d:
            l=d['labels'].copy(); assert l.shape==(3,2,32,32) and np.array_equal(d['horizons'],[12,48,96]) and np.isin(l,[-1,0,1]).all() and np.isclose(d['omega'],w); data.append((w,l))
    cm=ListedColormap(['#536176',C,B]); fs=[]
    for k in range(45):
        j=k//15; H=(12,48,96)[j]; f=plt.figure(figsize=(10,4.8),dpi=85); heading(f,'INTERWELL TRANSPORT // 4,096 LAUNCHES','Original capture classifications at sampled horizons; no intermediate labels inferred')
        for row,(w,l) in enumerate(data):
            for side in range(2):
                a=f.add_axes([.055+(row*2+side)*.235,.26,.20,.43]); lab=l[j,side]; a.imshow(lab,origin='lower',vmin=-1,vmax=1,cmap=cm,interpolation='nearest',extent=(0,1,0,1)); a.set_title(f'Ω={w:g} / {"L" if side==0 else "R"} start',fontsize=9); a.set_xticks([0,.5,1]); a.set_yticks([0,.5,1]); a.tick_params(labelsize=7); a.set_xlabel('phase / 2π',fontsize=8); a.set_ylabel('energy fraction' if row==side==0 else '',fontsize=8); n=[int((lab==v).sum()) for v in (-1,0,1)]; a.text(.5,-.35,f'U {n[0]}  L {n[1]}  R {n[2]}',transform=a.transAxes,ha='center',fontsize=8,color=D)
        f.text(.055,.78,f'HORIZON {H:02d} CYCLES',color=C,weight='bold'); f.text(.55,.78,'< 0.0033% static/modal continuum residual',color=B,fontsize=9); f.text(.055,.07,'■ unresolved',color=D); f.text(.26,.07,'■ left capture',color=C); f.text(.46,.07,'■ right capture',color=B); f.text(.71,.07,'finite-horizon labels only',color=D,fontsize=8); f.add_artist(plt.Rectangle((.055,.025),.89*(k+1)/45,.009,transform=f.transFigure,color=C)); fs.append(frame(f))
    gif(fs,'transport_basin_anim.gif',[70,70,60]*15)
def readme():
    p=ROOT/'README.md'; t=p.read_text(encoding='utf-8'); t=t.replace('<img src="assets/balloon-hero.svg" alt="Spherical dielectric shell and radial electric field, cinematic conceptual rendering" width="100%">','![Hero](assets/hero_3d_balloon.png)').replace('*Illustrative 3D-style rendering; not a COMSOL field solution.*','*Reference shell and DC energy landscape; field arrows enlarged, not a COMSOL field solution.*').replace('<img src="assets/radial-breathing.svg" alt="Conceptual animation of radial breathing" width="100%">','![Breathing](assets/breathing_3d_anim.gif)').replace('*Conceptual radial breathing, exaggerated for visibility; not a computed trajectory.*','*Conservative above-saddle interwell orbit (AC and damping off), synchronized shell and phase-space marker. Homoclinic curves are references.*\n\n![Separatrix](assets/separatrix_3d_manifold.png)\n\n*Phase-lifted conservative separatrix; first-order threshold curves, not computed perturbed manifolds.*\n\n![Transport](assets/transport_basin_anim.gif)\n\n*Original 4,096-launch capture labels at 12, 48 and 96 cycles; no interpolated classifications. Continuum residual refers only to four static/modal quantities.*')
    if not all(f'assets/{n}' in t for n in ['hero_3d_balloon.png','breathing_3d_anim.gif','separatrix_3d_manifold.png','transport_basin_anim.gif']): raise RuntimeError('README markers not found; existing README unchanged')
    t=t.replace('Archived Python datasets, console logs, figures, visualization assets and checksums remain pending.','The two archived trajectory-map NPZ files and four showcase assets are available. Other archived datasets, console logs, scientific figures and checksums remain pending.')
    if 'python scripts/build_visuals.py' not in t: t=t.replace('## Evidence index','To rebuild the showcase (requires Pillow): `python scripts/build_visuals.py`. No archived capture labels are recomputed.\n\n## Evidence index')
    p.write_text(t,encoding='utf-8'); p=ROOT/'requirements.txt'
    if p.exists():
        t=p.read_text(encoding='utf-8')
        if not any(l.lower().startswith('pillow') for l in t.splitlines()): p.write_text(t.rstrip()+'\nPillow\n',encoding='utf-8')
if __name__=='__main__':
    hero(); manifold(); breathing(); transport(); readme()
    for p in sorted(A.glob('*')):
        with Image.open(p) as im: print(p.name,im.size,im.n_frames,p.stat().st_size)
