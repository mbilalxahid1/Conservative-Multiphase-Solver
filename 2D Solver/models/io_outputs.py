"""2D rectilinear-grid VTK output for ParaView."""
import os
import numpy as np
from models.eos_nasg import p_of_rho_e,T_of_rho_e,c_of_rho_e


def write_snapshot(output_cfg,step,t,x_faces,y_faces,U,extras=None,materials=None,material_id=None,
                   volume_state=None):
    if "output" in output_cfg and "prefix" not in output_cfg: output_cfg=output_cfg["output"]
    extras={} if extras is None else extras
    U=np.asarray(U,dtype=float); mat=np.asarray(material_id,dtype=int)
    if U.ndim!=3 or U.shape[2]!=4 or mat.shape!=U.shape[:2]:
        raise ValueError("write_snapshot: U (ny,nx,4), material_id (ny,nx) required.")
    ny,nx,_=U.shape; xf=np.asarray(x_faces); yf=np.asarray(y_faces)
    if xf.shape!=(nx+1,) or yf.shape!=(ny+1,): raise ValueError("write_snapshot: face arrays have wrong shape.")
    rho=U[...,0]; u=U[...,1]/rho; v=U[...,2]/rho
    e=U[...,3]/rho-0.5*(u*u+v*v)
    p=np.zeros((ny,nx)); T=np.zeros_like(p); c=np.zeros_like(p)
    for j in range(ny):
        for i in range(nx):
            eos=materials[int(mat[j,i])]
            p[j,i]=p_of_rho_e(rho[j,i],e[j,i],eos)
            T[j,i]=T_of_rho_e(rho[j,i],e[j,i],eos)
            c[j,i]=c_of_rho_e(rho[j,i],e[j,i],eos)
    fc=output_cfg.get("fields",{})
    data={"rho_cons":rho,"rhou_cons":U[...,1],"rhov_cons":U[...,2],"rhoE_cons":U[...,3]}
    if fc.get("density",True): data["rho"]=rho
    if fc.get("velocity",True): data["velocity"]=np.stack([u,v,np.zeros_like(u)],axis=-1)
    if fc.get("pressure",True): data["p"]=p
    if fc.get("temperature",False): data["T"]=T
    if fc.get("sound_speed",False): data["c"]=c
    if fc.get("material_id",False): data["material_id"]=mat.astype(float)
    if volume_state is not None:
        Q0, Q1, geom = volume_state
        area = geom["area_0"] + geom["area_1"]
        if Q0.shape != U.shape or Q1.shape != U.shape:
            raise ValueError("write_snapshot: invalid extensive Volume state shape.")
        # These are the AUTHORITY for Volume conservation; the ordinary rho
        # and velocity fields above remain sharp single-material display data.
        for k, q in enumerate((Q0, Q1)):
            data[f"volume_area_{k}"] = geom[f"area_{k}"]
            data[f"volume_fraction_{k}"] = geom[f"area_{k}"]/area
            for c, field in enumerate(("mass", "momentum_x", "momentum_y", "energy")):
                data[f"Q{k}_{field}"] = q[..., c]
        mixed = (Q0 + Q1)/area[..., None]
        data["rho_cons"] = mixed[..., 0]
        data["rhou_cons"] = mixed[..., 1]
        data["rhov_cons"] = mixed[..., 2]
        data["rhoE_cons"] = mixed[..., 3]
    for k,val in extras.items():
        a=np.asarray(val)
        if a.shape!=(ny,nx): raise ValueError(f"write_snapshot: extras[{k}] must be (ny,nx).")
        data[k]=a
    out_dir=str(output_cfg.get("prefix",output_cfg.get("folder_name","results_2d/")))
    name=str(output_cfg.get("solution_name","solution")); os.makedirs(out_dir,exist_ok=True)
    fn=f"{name}_{int(step):07d}.vtr"; path=os.path.join(out_dir,fn)
    def flat(a): return np.asarray(a).reshape(-1,order="C")
    with open(path,"w",encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="RectilinearGrid" version="0.1" byte_order="LittleEndian">\n')
        f.write(f'  <RectilinearGrid WholeExtent="0 {nx} 0 {ny} 0 0">\n')
        f.write(f'    <Piece Extent="0 {nx} 0 {ny} 0 0">\n      <CellData>\n')
        for key,a in data.items():
            a=np.asarray(a)
            if a.ndim==3 and a.shape[-1]==3:
                f.write(f'        <DataArray type="Float64" Name="{key}" NumberOfComponents="3" format="ascii">\n')
                for q in a.reshape(-1,3): f.write(f'          {q[0]:.16e} {q[1]:.16e} {q[2]:.16e}\n')
            else:
                f.write(f'        <DataArray type="Float64" Name="{key}" NumberOfComponents="1" format="ascii">\n')
                for q in flat(a): f.write(f'          {float(q):.16e}\n')
            f.write('        </DataArray>\n')
        f.write('      </CellData>\n      <Coordinates>\n')
        for arr in (xf,yf,np.array([0.0])):
            f.write('        <DataArray type="Float64" NumberOfComponents="1" format="ascii">\n          ')
            f.write(' '.join(f'{float(q):.16e}' for q in arr)); f.write('\n        </DataArray>\n')
        f.write('      </Coordinates>\n    </Piece>\n  </RectilinearGrid>\n</VTKFile>\n')
    pvd=os.path.join(out_dir,f"{name}.pvd"); entries=[]
    if step!=0 and os.path.exists(pvd):
        with open(pvd,encoding="utf-8") as f:
            entries=[line.strip() for line in f if line.strip().startswith("<DataSet ")]
    entries.append(f'<DataSet timestep="{float(t):.16e}" group="" part="0" file="{fn}"/>')
    with open(pvd,"w",encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n  <Collection>\n')
        for e0 in entries: f.write('    '+e0+'\n')
        f.write('  </Collection>\n</VTKFile>\n')
