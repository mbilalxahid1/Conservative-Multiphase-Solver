# models/io_outputs.py
"""
Previous-style ParaView output writer for A/B testing.

Why this file exists
--------------------
This version intentionally writes finite-volume quantities as CELL DATA on
line segments between x-faces, matching the older Test_1_code.zip behavior.

Use this only for controlled comparison against the older output style.
It is written to be DROP-IN compatible with the current driver, so it accepts
`materials` and `material_id` even though the old writer did not.

Behavior
--------
- Geometry/output style: same as the older writer (CellData on x_faces)
- Thermodynamic fields p/T/c: if `materials` and `material_id` are provided,
  use the local EOS of each cell; otherwise fall back to the single `eos`
  argument.
"""

import os
import numpy as np
from models.eos_nasg import p_of_rho_e, T_of_rho_e, c_of_rho_e


def _get_material_eos(materials, mat_id):
    if materials is None:
        raise ValueError("_get_material_eos: materials cannot be None.")
    if mat_id in materials:
        return materials[mat_id]
    key = str(mat_id)
    if key in materials:
        return materials[key]
    raise ValueError(f"_get_material_eos: material id {mat_id} not found in materials.")


def write_snapshot(output_cfg, step, t, x_cells, U, eos=None, extras=None, materials=None, material_id=None):
    if isinstance(output_cfg, dict) and ("output" in output_cfg) and ("prefix" not in output_cfg):
        output_cfg = output_cfg["output"]
    if not isinstance(output_cfg, dict):
        raise ValueError("write_snapshot: output_cfg must be a dict (cfg['output'] or full cfg).")

    if extras is None:
        extras = {}
    if not isinstance(extras, dict):
        raise ValueError("write_snapshot: extras must be a dict or None.")

    U_a = np.asarray(U, dtype=float)
    x = np.asarray(x_cells, dtype=float).ravel()

    if U_a.ndim == 2 and U_a.shape[1] == 3 and (U_a.shape[0] == x.shape[0] + 2):
        U_a = U_a[1:-1, :]

    if U_a.ndim == 2 and U_a.shape[1] == 3 and (U_a.shape[0] + 1 == x.shape[0]):
        x = 0.5 * (x[:-1] + x[1:])

    if U_a.ndim != 2 or U_a.shape[1] != 3:
        raise ValueError("write_snapshot: U must have shape (N,3).")
    N = U_a.shape[0]
    if N < 1:
        raise ValueError("write_snapshot: N must be >= 1.")
    if x.ndim != 1 or x.shape[0] != N:
        raise ValueError(f"write_snapshot: x_cells must have shape (N,), got x={x.shape}, U={U_a.shape}")

    out_dir = str(output_cfg.get("prefix", "results"))
    sol_name = str(output_cfg.get("solution_name", "solution"))
    os.makedirs(out_dir, exist_ok=True)

    fields_cfg = output_cfg.get("fields", {})
    if not isinstance(fields_cfg, dict):
        fields_cfg = {}

    want_density = bool(fields_cfg.get("density", True))
    want_velocity = bool(fields_cfg.get("velocity", True))
    want_pressure = bool(fields_cfg.get("pressure", True))
    want_temperature = bool(fields_cfg.get("temperature", True))
    want_sound_speed = bool(fields_cfg.get("sound_speed", False))
    want_material_id = bool(fields_cfg.get("material_id", False))

    rho = U_a[:, 0]
    if np.any(rho <= 0.0):
        raise ValueError("write_snapshot: non-positive density in U.")

    u = U_a[:, 1] / rho
    E = U_a[:, 2] / rho
    e = E - 0.5 * u * u

    material_id_a = None
    using_local_eos = (materials is not None) and (material_id is not None)
    if using_local_eos:
        material_id_a = np.asarray(material_id, dtype=int).ravel()
        if material_id_a.shape[0] == N + 2:
            material_id_a = material_id_a[1:-1]
        if material_id_a.shape[0] != N:
            raise ValueError("write_snapshot: material_id must have length N when materials are provided.")
    elif (materials is None) ^ (material_id is None):
        raise ValueError("write_snapshot: pass both materials and material_id together, or neither.")

    cell_data = {
        "rho_cons": rho,
        "mom_cons": U_a[:, 1],
        "Et_cons": U_a[:, 2],
    }
    if want_density:
        cell_data["rho"] = rho
    if want_velocity:
        cell_data["u"] = u

    if using_local_eos:
        if want_pressure or want_temperature or want_sound_speed:
            p = np.zeros(N, dtype=float)
            T = np.zeros(N, dtype=float) if want_temperature else None
            c = np.zeros(N, dtype=float) if want_sound_speed else None
            for i in range(N):
                eos_i = _get_material_eos(materials, int(material_id_a[i]))
                if want_pressure:
                    p[i] = float(p_of_rho_e(rho[i], e[i], eos_i))
                if want_temperature:
                    T[i] = float(T_of_rho_e(rho[i], e[i], eos_i))
                if want_sound_speed:
                    c[i] = float(c_of_rho_e(rho[i], e[i], eos_i))
            if want_pressure:
                cell_data["p"] = p
            if want_temperature:
                cell_data["T"] = T
            if want_sound_speed:
                cell_data["c"] = c
        if want_material_id and ("material_id" not in extras):
            cell_data["material_id"] = material_id_a.astype(float)
    else:
        if (want_pressure or want_temperature or want_sound_speed) and (eos is None):
            raise ValueError("write_snapshot: eos must be provided for single-material output.")
        if want_pressure:
            cell_data["p"] = np.asarray(p_of_rho_e(rho, e, eos), dtype=float)
        if want_temperature:
            cell_data["T"] = np.asarray(T_of_rho_e(rho, e, eos), dtype=float)
        if want_sound_speed:
            cell_data["c"] = np.asarray(c_of_rho_e(rho, e, eos), dtype=float)

    for k, v in extras.items():
        vv = np.asarray(v).ravel()
        if vv.shape[0] != N:
            raise ValueError(f"write_snapshot: extras['{k}'] must have length N.")
        cell_data[str(k)] = vv.astype(float)

    # Convert cell centers to face coordinates for visualization.
    x_faces = np.empty(N + 1, dtype=float)
    if N == 1:
        dx0 = 1.0
        x_faces[0] = x[0] - 0.5 * dx0
        x_faces[1] = x[0] + 0.5 * dx0
    else:
        x_faces[1:-1] = 0.5 * (x[:-1] + x[1:])
        x_faces[0] = x[0] - 0.5 * (x[1] - x[0])
        x_faces[-1] = x[-1] + 0.5 * (x[-1] - x[-2])

    vtp_name = f"{sol_name}_{int(step):07d}.vtp"
    vtp_path = os.path.join(out_dir, vtp_name)

    connectivity = np.column_stack(
        [np.arange(N, dtype=np.int32), np.arange(1, N + 1, dtype=np.int32)]
    ).ravel()
    offsets = 2 * np.arange(1, N + 1, dtype=np.int32)

    with open(vtp_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <PolyData>\n')
        f.write(
            f'    <Piece NumberOfPoints="{N+1}" NumberOfVerts="0" NumberOfLines="{N}" '
            f'NumberOfStrips="0" NumberOfPolys="0">\n'
        )
        f.write('      <Points>\n')
        f.write('        <DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
        for xf in x_faces:
            f.write(f'          {float(xf):.16e} 0.0 0.0\n')
        f.write('        </DataArray>\n')
        f.write('      </Points>\n')

        f.write('      <Lines>\n')
        f.write('        <DataArray type="Int32" Name="connectivity" format="ascii">\n')
        f.write('          ' + ' '.join(str(int(i)) for i in connectivity) + '\n')
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Int32" Name="offsets" format="ascii">\n')
        f.write('          ' + ' '.join(str(int(i)) for i in offsets) + '\n')
        f.write('        </DataArray>\n')
        f.write('      </Lines>\n')

        f.write('      <CellData>\n')
        for name, arr in cell_data.items():
            a = np.asarray(arr, dtype=float).ravel()
            f.write(f'        <DataArray type="Float64" Name="{name}" NumberOfComponents="1" format="ascii">\n')
            for v in a:
                f.write(f'          {float(v):.16e}\n')
            f.write('        </DataArray>\n')
        f.write('      </CellData>\n')

        f.write('    </Piece>\n')
        f.write('  </PolyData>\n')
        f.write('</VTKFile>\n')

    pvd_path = os.path.join(out_dir, f"{sol_name}.pvd")
    rel_file = os.path.basename(vtp_path)
    datasets = []
    if step != 0 and os.path.exists(pvd_path):
        with open(pvd_path, "r", encoding="utf-8") as f:
            for line in f:
                line_s = line.strip()
                if line_s.startswith("<DataSet "):
                    datasets.append(line_s)
    datasets.append(f'<DataSet timestep="{float(t):.16e}" group="" part="0" file="{rel_file}"/>')

    with open(pvd_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <Collection>\n')
        for ds in datasets:
            f.write(f'    {ds}\n')
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')
