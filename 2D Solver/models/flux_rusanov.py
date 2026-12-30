"""2D Euler Rusanov flux and FIVER-style two-material one-sided interface fluxes."""
import numpy as np
from models.eos_nasg import p_of_rho_e, e_of_rho_p, dpdrho_conste, dpde_constrho
from models.sound_speed import sound_speed


def _primitive(U,eos):
    U=np.asarray(U,dtype=float)
    if U.shape != (4,): raise ValueError("_primitive: U must have shape (4,).")
    rho=float(U[0]);
    if rho<=0: raise ValueError("_primitive: rho must be > 0.")
    u=float(U[1]/rho); v=float(U[2]/rho)
    e=float(U[3]/rho-0.5*(u*u+v*v)); p=float(p_of_rho_e(rho,e,eos)); c=float(sound_speed(rho,e,eos))
    return rho,u,v,e,p,c


def physical_flux(U,eos,direction):
    rho,u,v,e,p,c=_primitive(U,eos); Et=float(U[3])
    if direction=="x":
        return np.array([rho*u, rho*u*u+p, rho*u*v, u*(Et+p)],dtype=float)
    if direction=="y":
        return np.array([rho*v, rho*u*v, rho*v*v+p, v*(Et+p)],dtype=float)
    raise ValueError("physical_flux: direction must be 'x' or 'y'.")


def rusanov_same_material_face(UL,UR,eos,direction):
    rhoL,uL,vL,eL,pL,cL=_primitive(UL,eos); rhoR,uR,vR,eR,pR,cR=_primitive(UR,eos)
    FL=physical_flux(UL,eos,direction); FR=physical_flux(UR,eos,direction)
    unL=uL if direction=="x" else vL; unR=uR if direction=="x" else vR
    alpha=max(abs(unL)+cL,abs(unR)+cR)
    return 0.5*(FL+FR)-0.5*alpha*(np.asarray(UR)-np.asarray(UL))



def roe_same_material_face(UL, UR, eos, direction, entropy_delta=0.2):
    """2D generalized Roe-Pike flux (Hu et al.; M2C/1D formulas).

    The two transverse/normal momentum components are retained in every
    eigenvector. Fall back locally to Rusanov on a non-hyperbolic Roe average.
    """
    rhoL,uL,vL,eL,pL,cL = _primitive(UL, eos)
    rhoR,uR,vR,eR,pR,cR = _primitive(UR, eos)
    FL, FR = physical_flux(UL,eos,direction), physical_flux(UR,eos,direction)
    sL,sR = np.sqrt(rhoL),np.sqrt(rhoR)
    denom = sL+sR
    def avg(a,b): return (sL*a+sR*b)/denom
    rhoh = sL*sR
    uh,vh = avg(uL,uR),avg(vL,vR)
    Hh = avg((UL[3]+pL)/rhoL,(UR[3]+pR)/rhoR)
    eh = avg(eL,eR)
    drho,du,dv,de,dp = rhoR-rhoL,uR-uL,vR-vL,eR-eL,pR-pL
    gamma_avg = avg(dpde_constrho(rhoL,eL,eos)/rhoL,
                    dpde_constrho(rhoR,eR,eos)/rhoR)
    prho_avg = avg(dpdrho_conste(rhoL,eL,eos),dpdrho_conste(rhoR,eR,eos))
    q = float((eos["nasg"] if "nasg" in eos else eos)["q"])
    e_scale = max(abs(eh-q),abs(eL-q),abs(eR-q),1.e-30)
    wr = (drho/rhoh)**2
    we = (de/e_scale)**2
    eps = 1.e-10
    weight = wr+we+eps
    prho_h = ((we+eps)*prho_avg + (dp-gamma_avg*rhoh*de)*drho/rhoh**2)/weight
    gamma_h = ((wr+eps)*gamma_avg + (dp-prho_avg*drho)*de/(rhoh*e_scale**2))/weight
    dun = du if direction == "x" else dv
    unh = uh if direction == "x" else vh
    p_over_rho_h = avg(pL/rhoL,pR/rhoR)+0.5*(dun/denom)**2
    c2 = prho_h+gamma_h*p_over_rho_h
    if (not np.isfinite(c2) or c2<=0.0 or not np.isfinite(gamma_h)
            or abs(gamma_h)<1.e-12):
        return rusanov_same_material_face(UL,UR,eos,direction)
    ch=np.sqrt(c2)
    lam=np.array([unh-ch,unh,unh,unh+ch])
    lam_abs=np.abs(lam)
    tol=entropy_delta*max(lam_abs)
    if tol>0.0:
        small=lam_abs<tol
        lam_abs[small]=(lam[small]**2+tol**2)/(2.0*tol)
    a0=(dp-rhoh*ch*dun)/(2.0*c2)
    a1=drho-dp/c2
    a2=rhoh*(dv if direction=="x" else du)
    a3=(dp+rhoh*ch*dun)/(2.0*c2)
    Econtact=eh+0.5*(uh*uh+vh*vh)-prho_h/gamma_h
    if direction=="x":
        r0=np.array([1.0,uh-ch,vh,Hh-unh*ch])
        r1=np.array([1.0,uh,vh,Econtact])
        r2=np.array([0.0,0.0,1.0,vh])
        r3=np.array([1.0,uh+ch,vh,Hh+unh*ch])
    elif direction=="y":
        r0=np.array([1.0,uh,vh-ch,Hh-unh*ch])
        r1=np.array([1.0,uh,vh,Econtact])
        r2=np.array([0.0,1.0,0.0,uh])
        r3=np.array([1.0,uh,vh+ch,Hh+unh*ch])
    else:
        raise ValueError("roe_same_material_face: direction must be 'x' or 'y'.")
    dissip=lam_abs[0]*a0*r0+lam_abs[1]*a1*r1+lam_abs[2]*a2*r2+lam_abs[3]*a3*r3
    result=0.5*(FL+FR-dissip)
    return result if np.all(np.isfinite(result)) else rusanov_same_material_face(UL,UR,eos,direction)


def same_material_flux(UL, UR, eos, direction, method="Rusanov"):
    flux = str(method).strip().lower()
    if flux in ("rusanov", "llf"):
        return rusanov_same_material_face(UL,UR,eos,direction)
    if flux == "roe":
        return roe_same_material_face(UL,UR,eos,direction)
    raise ValueError("same_material_flux: select Rusanov or Roe.")

def _params(eos):
    d=eos["nasg"] if isinstance(eos,dict) and "nasg" in eos else eos
    return float(d["gamma"]),float(d["p_c"]),float(d["b"])


def _wave_curve(pstar,rho,p,c,eos):
    g,pc,b=_params(eos); V=1.0/rho; W=V-b; P=p+pc; Ps=pstar+pc
    if W<=0 or P<=0 or Ps<=0: raise ValueError("_wave_curve: inadmissible NASG state.")
    if pstar>p:
        den=(g+1)*Ps+(g-1)*P
        f=(pstar-p)*np.sqrt(2*W/den)
        Ws=W*((g+1)*P+(g-1)*Ps)/den
    else:
        ratio=Ps/P
        f=2*c*(1-b*rho)/(g-1)*(ratio**((g-1)/(2*g))-1)
        Ws=W*ratio**(-1/g)
    return float(f),float(1.0/(b+Ws))


def exact_star_data_2d(UL,UR,eosL,eosR,direction):
    rhoL,uL,vL,eL,pL,cL=_primitive(UL,eosL); rhoR,uR,vR,eR,pR,cR=_primitive(UR,eosR)
    unL,unR=(uL,uR) if direction=="x" else (vL,vR)
    utL,utR=(vL,vR) if direction=="x" else (uL,uR)
    _,pcL,_=_params(eosL); _,pcR,_=_params(eosR)
    scale=max(abs(pL),abs(pR),abs(pcL),abs(pcR),1.0); vscale=max(abs(unL),abs(unR),cL,cR,1.0)
    if abs(pL-pR)<=1e-12*scale and abs(unL-unR)<=1e-12*vscale:
        pstar=0.5*(pL+pR); unstar=0.5*(unL+unR); rLs=rhoL; rRs=rhoR
    else:
        floor=max(-pcL,-pcR)+1e-11*scale
        def res(pt): return _wave_curve(pt,rhoL,pL,cL,eosL)[0]+_wave_curve(pt,rhoR,pR,cR,eosR)[0]+unR-unL
        lo=floor; flo=res(lo)
        if flo>0: raise ValueError("exact_star_data_2d: no Riemann solution.")
        pv=0.5*(pL+pR)-0.125*(unR-unL)*(rhoL+rhoR)*(cL+cR)
        hi=max(pL,pR,pv,floor+scale); fhi=res(hi)
        for _ in range(100):
            if fhi>=0: break
            hi=floor+2*(hi-floor); fhi=res(hi)
        else: raise RuntimeError("exact_star_data_2d: failed to bracket p_star.")
        pstar=0.5*(lo+hi)
        for _ in range(100):
            pstar=0.5*(lo+hi); f=res(pstar)
            if abs(f)<=1e-12*vscale or hi-lo<=1e-11*max(abs(pstar),1.0): break
            if f>0: hi=pstar
            else: lo=pstar
        fL,rLs=_wave_curve(pstar,rhoL,pL,cL,eosL); fR,rRs=_wave_curve(pstar,rhoR,pR,cR,eosR)
        unstar=0.5*(unL+unR+fR-fL)
    def star(rho,ut,eos):
        e=float(e_of_rho_p(rho,pstar,eos))
        if direction=="x": u,v=unstar,ut
        else: u,v=ut,unstar
        return np.array([rho,rho*u,rho*v,rho*(e+0.5*(u*u+v*v))],dtype=float)
    return float(pstar),float(unstar),star(rLs,utL,eosL),star(rRs,utR,eosR)


def bimaterial_interface_fluxes(UL,UR,eosL,eosR,direction,return_star_data=False, flux_method="Rusanov"):
    pstar,unstar,UstarL,UstarR=exact_star_data_2d(UL,UR,eosL,eosR,direction)
    FL=same_material_flux(UL,UstarL,eosL,direction,flux_method)
    FR=same_material_flux(UstarR,UR,eosR,direction,flux_method)
    if return_star_data: return FL,FR,unstar,pstar,UstarL,UstarR
    return FL,FR
