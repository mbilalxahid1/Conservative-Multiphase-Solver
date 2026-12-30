"""Text diagnostics for the 2D multiphase Euler solver.

Outputs are intentionally simple and parallel the useful diagnostics from the
original 1D Python solver:
1. line samples through the 2D field,
2. material-wise and total integral histories,
3. a readable run log with material changes,
4. optional x- and y-interface FIVER flux records,
5. extensive Q-based material integrals and Volume conservation history,
6. inlet/outlet-compensated conservation budgets for both methods,
7. cumulative external-boundary exchange per material and in total.
"""

import glob
import os
import numpy as np

from models.eos_nasg import p_of_rho_e, T_of_rho_e


class DiagnosticOutput2D:
    def __init__(self, output_cfg, x_cells, y_cells, dx, dy, materials):
        if not isinstance(output_cfg, dict):
            raise ValueError("DiagnosticOutput2D: output_cfg must be a dictionary.")

        self.output_cfg = output_cfg
        self.x_cells = np.asarray(x_cells, dtype=float)
        self.y_cells = np.asarray(y_cells, dtype=float)
        self.dx = np.asarray(dx, dtype=float)
        self.dy = np.asarray(dy, dtype=float)
        self.materials = materials

        if self.x_cells.ndim != 1 or self.dx.shape != self.x_cells.shape:
            raise ValueError("DiagnosticOutput2D: x_cells/dx must have shape (nx,).")
        if self.y_cells.ndim != 1 or self.dy.shape != self.y_cells.shape:
            raise ValueError("DiagnosticOutput2D: y_cells/dy must have shape (ny,).")

        self.nx = self.x_cells.size
        self.ny = self.y_cells.size
        self.area = self.dy[:, None] * self.dx[None, :]
        self.material_ids = sorted(int(key) for key in materials.keys())

        self.out_dir = str(
            output_cfg.get("folder_name", output_cfg.get("prefix", "results_2d")))
        os.makedirs(self.out_dir, exist_ok=True)

        self.line_plots = self._prepare_line_plots(
            output_cfg.get("line_plots", []))
        self.integrations = self._prepare_integrations(
            output_cfg.get("integrations", []))
        self.log_cfg = self._prepare_log(output_cfg.get("log", {}))

        self._conservation_initial = None
        self._boundary_flux = np.zeros((len(self.material_ids), 4))
        self._last_line_step = {}
        self._last_integration_step = {}
        self._clean_previous_diagnostics()

    def _prepare_line_plots(self, line_plots):
        if line_plots is None:
            return []
        if not isinstance(line_plots, list):
            raise ValueError("DiagnosticOutput2D: output['line_plots'] must be a list.")

        prepared = []
        for index, cfg in enumerate(line_plots):
            if not isinstance(cfg, dict):
                raise ValueError(
                    "DiagnosticOutput2D: each line-plot entry must be a dictionary.")

            item = dict(cfg)
            item["enabled"] = bool(item.get("enabled", True))
            item["file_name"] = str(item.get("file_name", f"line_{index}"))
            item["num_points"] = int(item.get("num_points", max(self.nx, self.ny)))
            item["x0"] = float(item.get("x0", self.x_cells[0]))
            item["xmax"] = float(item.get("xmax", self.x_cells[-1]))
            item["y0"] = float(item.get("y0", self.y_cells[0]))
            item["ymax"] = float(item.get("ymax", self.y_cells[-1]))

            interval = item.get("time_interval", None)
            if interval is None:
                item["time_interval"] = None
                item["next_time"] = None
            else:
                interval = float(interval)
                item["time_interval"] = interval if interval > 0.0 else None
                item["next_time"] = 0.0 if interval > 0.0 else None

            if item["num_points"] <= 0:
                raise ValueError("DiagnosticOutput2D: line-plot num_points must be positive.")
            prepared.append(item)

        return prepared

    def _prepare_integrations(self, integrations):
        if integrations is None:
            return []
        if not isinstance(integrations, list):
            raise ValueError("DiagnosticOutput2D: output['integrations'] must be a list.")

        prepared = []
        for index, cfg in enumerate(integrations):
            if not isinstance(cfg, dict):
                raise ValueError(
                    "DiagnosticOutput2D: each integration entry must be a dictionary.")

            item = dict(cfg)
            item["enabled"] = bool(item.get("enabled", True))
            item["every_time_step"] = bool(item.get("every_time_step", False))

            interval = item.get("time_interval", None)
            if interval is None:
                item["time_interval"] = None
            else:
                interval = float(interval)
                item["time_interval"] = interval if interval > 0.0 else None

            if item["every_time_step"] or item["time_interval"] is None:
                item["next_time"] = None
            else:
                item["next_time"] = 0.0

            item["volume_file"] = item.get("volume_file", "volume.txt")
            item["mass_file"] = item.get("mass_file", "mass.txt")
            item["momentum_file"] = item.get("momentum_file", "momentum.txt")
            item["total_energy_file"] = item.get(
                "total_energy_file", "totalenergy.txt")
            item["internal_energy_file"] = item.get(
                "internal_energy_file", "internalenergy.txt")
            item["conservation_file"] = item.get(
                "conservation_file", "conservation_budget.txt")
            item["mass_boundary_file"] = item.get(
                "mass_boundary_file", "mass_boundary.txt")
            item["momentum_x_boundary_file"] = item.get(
                "momentum_x_boundary_file", "momentum_x_boundary.txt")
            item["momentum_y_boundary_file"] = item.get(
                "momentum_y_boundary_file", "momentum_y_boundary.txt")
            item["total_energy_boundary_file"] = item.get(
                "total_energy_boundary_file", "totalenergy_boundary.txt")
            item["index"] = index
            prepared.append(item)

        return prepared

    def _prepare_log(self, log_cfg):
        if log_cfg is None:
            log_cfg = {}
        if not isinstance(log_cfg, dict):
            raise ValueError("DiagnosticOutput2D: output['log'] must be a dictionary.")

        cfg = dict(log_cfg)
        cfg["enabled"] = bool(cfg.get("enabled", True))
        cfg["file_name"] = str(cfg.get("file_name", "run.log"))
        cfg["log_every_step"] = bool(cfg.get("log_every_step", True))
        cfg["material_changes"] = bool(cfg.get("material_changes", True))
        cfg["material_change_states"] = bool(
            cfg.get("material_change_states", True))
        cfg["interface_fluxes"] = bool(cfg.get("interface_fluxes", False))

        stages = cfg.get("interface_flux_stages", ["RK1", "RK2"])
        if isinstance(stages, str):
            stages = [stages]
        cfg["interface_flux_stages"] = {
            str(stage).upper() for stage in stages}
        return cfg

    def _clean_previous_diagnostics(self):
        for item in self.line_plots:
            stem = os.path.splitext(os.path.basename(item["file_name"]))[0]
            for path in glob.glob(os.path.join(self.out_dir, f"{stem}_*.txt")):
                os.remove(path)

        for item in self.integrations:
            for key in (
                "volume_file", "mass_file", "momentum_file",
                "total_energy_file", "internal_energy_file",
                "conservation_file", "mass_boundary_file",
                "momentum_x_boundary_file", "momentum_y_boundary_file",
                "total_energy_boundary_file"):
                file_name = item.get(key)
                if file_name:
                    path = self._output_path(file_name)
                    if os.path.exists(path):
                        os.remove(path)

        if self.log_cfg["enabled"]:
            path = self._output_path(self.log_cfg["file_name"])
            if os.path.exists(path):
                os.remove(path)

    def _output_path(self, file_name):
        file_name = str(file_name)
        if os.path.isabs(file_name):
            return file_name
        return os.path.join(self.out_dir, file_name)

    def _get_eos(self, material_id):
        material_id = int(material_id)
        if material_id not in self.materials:
            raise ValueError(
                f"DiagnosticOutput2D: material ID {material_id} is not defined.")
        return self.materials[material_id]

    def _primitive_fields(self, U, material_id):
        U = np.asarray(U, dtype=float)
        material_id = np.asarray(material_id, dtype=int)

        if U.shape != (self.ny, self.nx, 4):
            raise ValueError("DiagnosticOutput2D: U must have shape (ny,nx,4).")
        if material_id.shape != (self.ny, self.nx):
            raise ValueError(
                "DiagnosticOutput2D: material_id must have shape (ny,nx).")

        rho = U[..., 0]
        if np.any(rho <= 0.0):
            raise ValueError("DiagnosticOutput2D: non-positive density encountered.")

        u = U[..., 1] / rho
        v = U[..., 2] / rho
        internal_specific_energy = (
            U[..., 3] / rho - 0.5 * (u * u + v * v))

        pressure = np.full((self.ny, self.nx), np.nan, dtype=float)
        temperature = np.full_like(pressure, np.nan)

        for mat_id in np.unique(material_id):
            mask = material_id == mat_id
            eos = self._get_eos(mat_id)
            pressure[mask] = np.asarray(
                p_of_rho_e(rho[mask], internal_specific_energy[mask], eos),
                dtype=float)
            try:
                temperature[mask] = np.asarray(
                    T_of_rho_e(
                        rho[mask], internal_specific_energy[mask], eos),
                    dtype=float)
            except (KeyError, TypeError, ValueError, NotImplementedError):
                temperature[mask] = np.nan

        return {
            "density": rho,
            "u": u,
            "v": v,
            "pressure": pressure,
            "temperature": temperature,
            "internal_specific_energy": internal_specific_energy,
        }

    def _nearest_cell(self, x, y):
        i = int(np.argmin(np.abs(self.x_cells - float(x))))
        j = int(np.argmin(np.abs(self.y_cells - float(y))))
        return j, i

    def _write_line_plot(self, item, step, t, U, material_id, phi=None, final=False):
        fields = self._primitive_fields(U, material_id)
        phi_array = None if phi is None else np.asarray(phi, dtype=float)
        if phi_array is not None and phi_array.shape != (self.ny, self.nx):
            raise ValueError("DiagnosticOutput2D: phi must have shape (ny,nx).")

        n = item["num_points"]
        sample_x = np.linspace(item["x0"], item["xmax"], n)
        sample_y = np.linspace(item["y0"], item["ymax"], n)
        ds = np.hypot(
            np.diff(sample_x, prepend=sample_x[0]),
            np.diff(sample_y, prepend=sample_y[0]))
        s_coord = np.cumsum(ds)

        stem = os.path.splitext(os.path.basename(item["file_name"]))[0]
        suffix = "final" if final else f"{int(step):07d}"
        path = os.path.join(self.out_dir, f"{stem}_{suffix}.txt")

        with open(path, "w", encoding="utf-8") as file:
            file.write(
                f"# step={int(step)} time={float(t):.16e}\n"
                "# s x y rho u v p material_id phi\n")
            for k in range(n):
                j, i = self._nearest_cell(sample_x[k], sample_y[k])
                phi_value = np.nan if phi_array is None else phi_array[j, i]
                file.write(
                    f"{s_coord[k]:.16e} {sample_x[k]:.16e} {sample_y[k]:.16e} "
                    f"{fields['density'][j,i]:.16e} {fields['u'][j,i]:.16e} "
                    f"{fields['v'][j,i]:.16e} {fields['pressure'][j,i]:.16e} "
                    f"{int(material_id[j,i])} {phi_value:.16e}\n")

        self._last_line_step[id(item)] = int(step)

    def _calculate_integrals(self, U, material_id, volume_state=None):
        if volume_state is not None:
            Q0, Q1, geometry = volume_state
            result = {}
            areas = (geometry["area_0"], geometry["area_1"])
            quantities = {}
            for name, col in (("mass", 0), ("momentum_x", 1),
                              ("momentum_y", 2), ("total_energy", 3)):
                quantities[name] = {m: float(np.sum(q[..., col]))
                                    for m, q in enumerate((Q0, Q1))}
            quantities["volume"] = {m: float(np.sum(areas[m])) for m in (0, 1)}
            internal = {}
            for m, q in enumerate((Q0, Q1)):
                mass = q[..., 0]
                mask = areas[m] > 0
                internal[m] = float(np.sum(
                    q[..., 3][mask] - 0.5*(q[..., 1][mask]**2
                        + q[..., 2][mask]**2)/mass[mask]))
            quantities["internal_energy"] = internal
            for name, per_material in quantities.items():
                result[name] = (sum(per_material.values()), per_material)
            return result

        U = np.asarray(U, dtype=float)
        material_id = np.asarray(material_id, dtype=int)
        fields = self._primitive_fields(U, material_id)

        rho = fields["density"]
        u = fields["u"]
        v = fields["v"]
        internal_energy_density = (
            rho * fields["internal_specific_energy"])

        quantities = {
            "volume": np.ones_like(rho),
            "mass": rho,
            "momentum_x": U[..., 1],
            "momentum_y": U[..., 2],
            "total_energy": U[..., 3],
            "internal_energy": internal_energy_density,
        }

        results = {}
        for name, density_field in quantities.items():
            total = float(np.sum(density_field * self.area))
            per_material = {}
            for mat_id in self.material_ids:
                mask = material_id == mat_id
                per_material[mat_id] = float(np.sum(
                    np.where(mask, density_field * self.area, 0.0)))
            results[name] = (total, per_material)

        return results

    def _append_scalar_integral(self, path, t, total, material_values):
        new_file = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as file:
            if new_file:
                headings = ["time", "total"] + [
                    f"material_{mat_id}" for mat_id in self.material_ids]
                file.write(" ".join(headings) + "\n")

            values = [float(t), float(total)] + [
                float(material_values[mat_id]) for mat_id in self.material_ids]
            file.write(" ".join(f"{value:.16e}" for value in values) + "\n")

    def _append_momentum_integral(self, path, t, results):
        total_x, material_x = results["momentum_x"]
        total_y, material_y = results["momentum_y"]
        new_file = not os.path.exists(path)

        with open(path, "a", encoding="utf-8") as file:
            if new_file:
                headings = ["time", "total_x", "total_y"]
                for mat_id in self.material_ids:
                    headings.extend([
                        f"material_{mat_id}_x",
                        f"material_{mat_id}_y",
                    ])
                file.write(" ".join(headings) + "\n")

            values = [float(t), float(total_x), float(total_y)]
            for mat_id in self.material_ids:
                values.extend([
                    float(material_x[mat_id]),
                    float(material_y[mat_id]),
                ])
            file.write(" ".join(f"{value:.16e}" for value in values) + "\n")

    def _append_boundary_integral(self, path, t, component):
        """Write cumulative outward boundary exchange by material and in total."""
        new_file = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as file:
            if new_file:
                headings = ["time"] + [
                    f"material_{mid}_boundary" for mid in self.material_ids]
                file.write(" ".join(headings + ["total_boundary"]) + "\n")

            material_values = self._boundary_flux[:, component]
            values = [float(t)] + material_values.tolist() + [
                float(np.sum(material_values))]
            file.write(" ".join(f"{value:.16e}" for value in values) + "\n")

    def add_boundary_flux(self, outward_flux):
        """Accumulate the outward flux integrated over one accepted time step."""
        outward_flux = np.asarray(outward_flux, dtype=float)
        if outward_flux.shape != self._boundary_flux.shape or not np.all(np.isfinite(outward_flux)):
            raise ValueError("DiagnosticOutput2D: invalid boundary flux array.")
        self._boundary_flux += outward_flux

    def boundary_flux_from_faces(self, Fx, Fy, mismatch_x, mismatch_y, material_id):
        """Outward FIVER boundary flux rates, one row per interior material.

        Fx/Fy contain the mean of the two one-sided fluxes. At a boundary
        with different ghost/interior materials, the mismatch restores the
        exact one-sided flux used to update the interior cell.
        """
        Fx = np.asarray(Fx, dtype=float)
        Fy = np.asarray(Fy, dtype=float)
        mismatch_x = np.asarray(mismatch_x, dtype=float)
        mismatch_y = np.asarray(mismatch_y, dtype=float)
        material_id = np.asarray(material_id, dtype=int)
        if (Fx.shape != (self.ny, self.nx + 1, 4)
                or Fy.shape != (self.ny + 1, self.nx, 4)
                or mismatch_x.shape != Fx.shape or mismatch_y.shape != Fy.shape
                or material_id.shape != (self.ny, self.nx)):
            raise ValueError("DiagnosticOutput2D: invalid FIVER boundary arrays.")

        # The mismatch is (minus-side - plus-side) flux * face length.
        # The interior cell receives the plus-side flux at x0/y0 and the
        # minus-side flux at xmax/ymax. All four arrays below are outward.
        sides = (
            (-Fx[:, 0] * self.dy[:, None] + 0.5 * mismatch_x[:, 0],
             material_id[:, 0]),
            (Fx[:, -1] * self.dy[:, None] + 0.5 * mismatch_x[:, -1],
             material_id[:, -1]),
            (-Fy[0] * self.dx[:, None] + 0.5 * mismatch_y[0],
             material_id[0]),
            (Fy[-1] * self.dx[:, None] + 0.5 * mismatch_y[-1],
             material_id[-1]),
        )
        outward = np.zeros_like(self._boundary_flux)
        for row, mat_id in enumerate(self.material_ids):
            for face_flux, face_ids in sides:
                outward[row] += face_flux[face_ids == mat_id].sum(axis=0)
        return outward

    def _write_conservation_budget(self, path, t, results):
        """Write raw integrals and their inlet/outlet-compensated balances."""
        names = ("mass", "momentum_x", "momentum_y", "total_energy")
        if self._conservation_initial is None:
            self._conservation_initial = np.array([
                [results[name][1][mid] for name in names]
                for mid in self.material_ids])
        initial = self._conservation_initial.sum(axis=0)
        boundary = self._boundary_flux.sum(axis=0)
        current = np.array([results[name][0] for name in names])
        compensated = current + boundary
        error = compensated - initial
        new_file = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as file:
            if new_file:
                headings = ["time"]
                for name in names:
                    headings.extend(f"{name}_{part}" for part in (
                        "raw", "boundary", "compensated", "error", "relative_error"))
                headings.extend(f"material_{mid}_mass_error" for mid in self.material_ids)
                file.write(" ".join(headings) + "\n")

            values = [float(t)]
            for k in range(4):
                reference = max(abs(initial[k]), abs(current[k]), abs(boundary[k]), 1.e-30)
                values.extend((current[k], boundary[k], compensated[k],
                               error[k], error[k] / reference))
            for row, mid in enumerate(self.material_ids):
                values.append(results["mass"][1][mid] + self._boundary_flux[row, 0]
                              - self._conservation_initial[row, 0])
            file.write(" ".join(f"{value:.16e}" for value in values) + "\n")

    def _write_integrations(self, item, step, t, U, material_id,
                            volume_state=None):
        if not item["enabled"]:
            return

        results = self._calculate_integrals(U, material_id, volume_state)
        scalar_map = {
            "volume": item.get("volume_file"),
            "mass": item.get("mass_file"),
            "total_energy": item.get("total_energy_file"),
            "internal_energy": item.get("internal_energy_file"),
        }

        for quantity, file_name in scalar_map.items():
            if not file_name:
                continue
            total, material_values = results[quantity]
            self._append_scalar_integral(
                self._output_path(file_name), t, total, material_values)

        momentum_file = item.get("momentum_file")
        if momentum_file:
            self._append_momentum_integral(
                self._output_path(momentum_file), t, results)

        conservation_file = item.get("conservation_file")
        if conservation_file:
            self._write_conservation_budget(
                self._output_path(conservation_file), t, results)

        boundary_files = (
            ("mass_boundary_file", 0),
            ("momentum_x_boundary_file", 1),
            ("momentum_y_boundary_file", 2),
            ("total_energy_boundary_file", 3),
        )
        for key, component in boundary_files:
            file_name = item.get(key)
            if file_name:
                self._append_boundary_integral(
                    self._output_path(file_name), t, component)

        self._last_integration_step[item["index"]] = int(step)

    def _write_log(self, text):
        if not self.log_cfg["enabled"]:
            return
        with open(
                self._output_path(self.log_cfg["file_name"]),
                "a", encoding="utf-8") as file:
            file.write(text)

    def _format_state(self, U_state, material_id):
        U_state = np.asarray(U_state, dtype=float)
        if U_state.shape != (4,):
            return "invalid_state_shape"

        rho = float(U_state[0])
        if rho <= 0.0:
            return f"U={U_state.tolist()}, primitive=invalid(non-positive density)"

        u = float(U_state[1] / rho)
        v = float(U_state[2] / rho)
        e = float(U_state[3] / rho - 0.5 * (u * u + v * v))
        eos = self._get_eos(material_id)
        p = float(p_of_rho_e(rho, e, eos))

        try:
            T = float(T_of_rho_e(rho, e, eos))
            T_text = f"{T:.16e}"
        except (KeyError, TypeError, ValueError, NotImplementedError):
            T_text = "not_available"

        return (
            f"U=[{U_state[0]:.16e}, {U_state[1]:.16e}, "
            f"{U_state[2]:.16e}, {U_state[3]:.16e}], "
            f"rho={rho:.16e}, u={u:.16e}, v={v:.16e}, "
            f"p={p:.16e}, e={e:.16e}, T={T_text}")

    def initialize(self, step, t, U, material_id, phi=None, volume_state=None):
        initial = self._calculate_integrals(U, material_id, volume_state)
        self._conservation_initial = np.array([
            [initial[name][1][mid] for name in
             ("mass", "momentum_x", "momentum_y", "total_energy")]
            for mid in self.material_ids])
        self._boundary_flux.fill(0.0)
        counts = {
            mat_id: int(np.count_nonzero(
                np.asarray(material_id, dtype=int) == mat_id))
            for mat_id in self.material_ids
        }
        self._write_log(
            "=== 2D solver diagnostic log ===\n"
            f"initial_step={int(step)}, initial_time={float(t):.16e}, "
            f"nx={self.nx}, ny={self.ny}\n"
            f"material_cell_counts={counts}\n")

        for item in self.line_plots:
            if item["enabled"] and item["time_interval"] is not None:
                self._write_line_plot(item, step, t, U, material_id, phi)
                item["next_time"] = item["time_interval"]

        for item in self.integrations:
            if not item["enabled"]:
                continue
            self._write_integrations(
                item, step, t, U, material_id, volume_state)
            if not item["every_time_step"] and item["time_interval"] is not None:
                item["next_time"] = item["time_interval"]

    def make_interface_callback(self, step, t, stage):
        if not self.log_cfg["enabled"] or not self.log_cfg["interface_fluxes"]:
            return None

        stage_upper = str(stage).upper()
        allowed = self.log_cfg["interface_flux_stages"]
        if "ALL" not in allowed and stage_upper not in allowed:
            return None

        def callback(record):
            id_minus = int(record["id_minus"])
            id_plus = int(record["id_plus"])
            if record["direction"] == "x":
                location = (
                    f"x_face={record['x_face']:.16e} "
                    f"y_cell={record['y_cell']:.16e}")
            else:
                location = (
                    f"x_cell={record['x_cell']:.16e} "
                    f"y_face={record['y_face']:.16e}")

            text = (
                f"INTERFACE_FLUX step={int(step)} time={float(t):.16e} "
                f"stage={stage_upper} direction={record['direction']} "
                f"face={int(record['face'])} {location} "
                f"id_minus={id_minus} id_plus={id_plus} "
                f"un_star={record['normal_star_velocity']:.16e} "
                f"p_star={record['star_pressure']:.16e}\n"
                f"  minus_state: {self._format_state(record['U_minus'], id_minus)}\n"
                f"  plus_state: {self._format_state(record['U_plus'], id_plus)}\n"
                f"  F_minus={record['F_minus'].tolist()}\n"
                f"  F_plus={record['F_plus'].tolist()}\n")
            self._write_log(text)

        return callback

    def record_step(
            self, step, t, dt, U_old, U_candidate, U_new,
            material_id_old, material_id_new, crossed_cells, phi=None,
            reinitialized=False, rk_mismatch_x=None, rk_mismatch_y=None,
            volume_state=None):
        material_id_old = np.asarray(material_id_old, dtype=int)
        material_id_new = np.asarray(material_id_new, dtype=int)
        crossed_cells = np.asarray(crossed_cells, dtype=bool)

        changed = np.argwhere(material_id_old != material_id_new)

        if self.log_cfg["log_every_step"]:
            fields = self._primitive_fields(U_new, material_id_new)
            counts = {
                mat_id: int(np.count_nonzero(material_id_new == mat_id))
                for mat_id in self.material_ids
            }

            mismatch_x_norm = 0.0
            mismatch_y_norm = 0.0
            if rk_mismatch_x is not None:
                mismatch_x_norm = float(np.sum(np.linalg.norm(
                    np.asarray(rk_mismatch_x, dtype=float), axis=-1)))
            if rk_mismatch_y is not None:
                mismatch_y_norm = float(np.sum(np.linalg.norm(
                    np.asarray(rk_mismatch_y, dtype=float), axis=-1)))

            self._write_log(
                f"STEP step={int(step)} time={float(t):.16e} "
                f"dt={float(dt):.16e} "
                f"rho_min={np.min(fields['density']):.16e} "
                f"rho_max={np.max(fields['density']):.16e} "
                f"p_min={np.min(fields['pressure']):.16e} "
                f"p_max={np.max(fields['pressure']):.16e} "
                f"u_min={np.min(fields['u']):.16e} "
                f"u_max={np.max(fields['u']):.16e} "
                f"v_min={np.min(fields['v']):.16e} "
                f"v_max={np.max(fields['v']):.16e} "
                f"material_changes={changed.shape[0]} "
                f"crossed_cells={int(np.count_nonzero(crossed_cells))} "
                f"reinitialized={bool(reinitialized)} "
                f"rk_mismatch_x_norm={mismatch_x_norm:.16e} "
                f"rk_mismatch_y_norm={mismatch_y_norm:.16e} "
                f"material_cell_counts={counts}\n")

        if self.log_cfg["material_changes"] and changed.size > 0:
            for j, i in changed:
                text = (
                    f"MATERIAL_CHANGE step={int(step)} time={float(t):.16e} "
                    f"j={int(j)} i={int(i)} "
                    f"x={self.x_cells[i]:.16e} y={self.y_cells[j]:.16e} "
                    f"old_id={int(material_id_old[j,i])} "
                    f"new_id={int(material_id_new[j,i])} "
                    f"crossed={bool(crossed_cells[j,i])}\n")

                if self.log_cfg["material_change_states"]:
                    text += (
                        f"  old_state: {self._format_state(U_old[j,i], material_id_old[j,i])}\n"
                        f"  candidate_before_repair: "
                        f"{self._format_state(U_candidate[j,i], material_id_old[j,i])}\n"
                        f"  new_state_after_repair: "
                        f"{self._format_state(U_new[j,i], material_id_new[j,i])}\n")
                self._write_log(text)

        for item in self.line_plots:
            if not item["enabled"] or item["time_interval"] is None:
                continue
            if t + 1.0e-15 >= item["next_time"]:
                self._write_line_plot(
                    item, step, t, U_new, material_id_new, phi)
                while item["next_time"] <= t + 1.0e-15:
                    item["next_time"] += item["time_interval"]

        for item in self.integrations:
            if not item["enabled"]:
                continue

            should_write = item["every_time_step"] or item["time_interval"] is None
            if not should_write and t + 1.0e-15 >= item["next_time"]:
                should_write = True

            if should_write:
                self._write_integrations(
                    item, step, t, U_new, material_id_new,
                    volume_state=volume_state)
                if not item["every_time_step"] and item["time_interval"] is not None:
                    while item["next_time"] <= t + 1.0e-15:
                        item["next_time"] += item["time_interval"]

    def write(self, step, t, U, material_id, volume_state=None):
        """Compatibility helper: write only enabled integration histories."""
        for item in self.integrations:
            if item["enabled"]:
                self._write_integrations(
                    item, step, t, U, material_id, volume_state)

    def record_volume_budget(self, step, t, dt, Q0, Q1, geometry, info=None):
        """Write TRUE Q-based conservation histories, not representative U sums."""
        totals = np.stack((Q0, Q1)).sum(axis=(1, 2))
        if self._conservation_initial is None:
            self._conservation_initial = totals.copy()
        if info is not None:
            self.add_boundary_flux(info["boundary_flux_integrated"])
        # Only each material's mass, and the SUM of momentum/energy, are
        # independently conserved in the absence of external fluxes.
        closed = totals - self._conservation_initial + self._boundary_flux
        merged = closed.sum(axis=0)
        areas = (float(geometry["area_0"].sum()),
                 float(geometry["area_1"].sum()))
        err = np.zeros((2, 4)) if info is None else info["conservation_error"]
        rk1 = {} if info is None else info["rk1_events"]
        rk2 = {} if info is None else info["rk2_events"]
        reinit = {} if info is None else info.get("reinit_events", {})
        entered = sum(ev.get("entered", 0) for ev in (rk1, rk2, reinit))
        left = sum(ev.get("left", 0) for ev in (rk1, rk2, reinit))
        merges = sum(ev.get("merged", 0) for ev in (rk1, rk2, reinit))
        path = self._output_path("volume_conservation.txt")
        header = ("step time dt mass_0 mass_1 mass_total momentum_x momentum_y "
                  "total_energy area_0 area_1 mass_error_0 mass_error_1 "
                  "momentum_x_error momentum_y_error energy_error "
                  "stage_budget_max entered left merged reinitialized "
                  "max_directional_pressure_difference")
        if step == 0:
            with open(path, "w", encoding="utf-8") as file:
                file.write(header + "\n")
        values = [
            step, t, dt, totals[0, 0], totals[1, 0], totals[:, 0].sum(),
            totals[:, 1].sum(), totals[:, 2].sum(), totals[:, 3].sum(),
            *areas, closed[0, 0], closed[1, 0],
            merged[1], merged[2], merged[3],
            float(np.max(np.abs(err))), entered, left, merges,
            int(info.get("reinitialized", False)) if info else 0,
            info.get("max_pressure_difference", 0.0) if info else 0.0,
        ]
        with open(path, "a", encoding="utf-8") as file:
            file.write(" ".join(f"{v:.16e}" for v in values) + "\n")

        # Built-in, non-conservative exception for fully disappeared,
        # donorless swept components. Record only ACCEPTED timestep events
        # here (never failed/retried provisional updates), including the
        # SSP-RK2 weight used in the stage conservation budget.
        orphan_path = self._output_path("volume_orphan_discards.txt")
        if step == 0:
            with open(orphan_path, "w", encoding="utf-8") as file:
                file.write("step time dt stage material first_i first_j cells "
                           "rk_weight raw_mass raw_mom_x raw_mom_y raw_energy "
                           "effective_mass effective_mom_x effective_mom_y "
                           "effective_energy abs_raw_mass abs_raw_mom_x "
                           "abs_raw_mom_y abs_raw_energy\n")
        elif info is not None:
            stage_reports = (("RK1", rk1, 0.5), ("RK2", rk2, 1.0),
                             ("Reinitialization", reinit, 1.0))
            with open(orphan_path, "a", encoding="utf-8") as file:
                for stage, report, weight in stage_reports:
                    for event in report.get("orphan_discarded_details", []):
                        removed = np.asarray(event["discarded_Q"], dtype=float)
                        absolute = np.asarray(event["discarded_abs_Q"], dtype=float)
                        i, j = event["first_cell"]
                        values = (step, t, dt, event["material"], i, j,
                                  event["cells"], weight, *removed,
                                  *(weight * removed), *absolute)
                        file.write(f"{step} {t:.16e} {dt:.16e} {stage} "
                                   + " ".join(f"{v:.16e}" for v in values[3:])
                                   + "\n")
        return {"mass_error": closed[:, 0].copy(),
                "total_budget_error": merged.copy(),
                "stage_error": err.copy(),
                "totals": totals.copy(), "areas": np.array(areas)}

    def finalize(self, step, t, U, material_id, phi=None, volume_state=None):
        for item in self.line_plots:
            if not item["enabled"]:
                continue
            if self._last_line_step.get(id(item)) != int(step):
                self._write_line_plot(
                    item, step, t, U, material_id, phi,
                    final=item["time_interval"] is None)

        for item in self.integrations:
            if not item["enabled"]:
                continue
            if self._last_integration_step.get(item["index"]) != int(step):
                self._write_integrations(
                    item, step, t, U, material_id, volume_state)

        self._write_log(
            f"=== NORMAL TERMINATION step={int(step)} "
            f"time={float(t):.16e} ===\n")
