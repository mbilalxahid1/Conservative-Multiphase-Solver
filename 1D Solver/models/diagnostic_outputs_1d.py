"""
Text diagnostics for the 1D multiphase Euler solver.

This module provides three independent outputs:
1. line-plot CSV files,
2. material-wise and total integral histories,
3. a readable run log, including material changes and optional interface fluxes.
"""

import csv
import glob
import os
import numpy as np

from models.eos_nasg import p_of_rho_e, T_of_rho_e
from models.level_set_solution import find_zero_crossings_1d


class DiagnosticOutput1D:
    def __init__(self, output_cfg, x_cells, dx, materials):
        if not isinstance(output_cfg, dict):
            raise ValueError("DiagnosticOutput1D: output_cfg must be a dictionary.")

        self.output_cfg = output_cfg
        self.x_cells = np.asarray(x_cells, dtype=float)
        self.dx = np.asarray(dx, dtype=float)
        self.materials = materials

        if self.x_cells.ndim != 1 or self.dx.ndim != 1:
            raise ValueError("DiagnosticOutput1D: x_cells and dx must be 1D.")
        if self.x_cells.shape[0] != self.dx.shape[0]:
            raise ValueError("DiagnosticOutput1D: x_cells and dx must have shape (N,).")

        self.N = self.x_cells.shape[0]
        self.out_dir = str(output_cfg.get("folder_name", output_cfg.get("prefix", "results")))
        os.makedirs(self.out_dir, exist_ok=True)

        self.material_ids = sorted(int(key) for key in materials.keys())
        self.line_plots = self._prepare_line_plots(output_cfg.get("line_plots", []))
        self.integrations = self._prepare_integrations(output_cfg.get("integrations", []))
        self.log_cfg = self._prepare_log(output_cfg.get("log", {}))

        self._last_line_step = {}
        self._last_integration_step = {}
        self._clean_previous_diagnostics()

    def _prepare_line_plots(self, line_plots):
        if line_plots is None:
            return []
        if not isinstance(line_plots, list):
            raise ValueError("DiagnosticOutput1D: output['line_plots'] must be a list.")

        prepared = []
        for index, cfg in enumerate(line_plots):
            if not isinstance(cfg, dict):
                raise ValueError("DiagnosticOutput1D: each line-plot entry must be a dictionary.")

            item = dict(cfg)
            item["enabled"] = bool(item.get("enabled", True))
            item["file_name"] = str(item.get("file_name", f"line_{index}"))
            item["num_points"] = int(item.get("num_points", self.N))
            item["x0"] = float(item.get("x0", self.x_cells[0]))
            item["xmax"] = float(item.get("xmax", self.x_cells[-1]))

            interval = item.get("time_interval", None)
            if interval is None:
                item["time_interval"] = None
                item["next_time"] = None
            else:
                interval = float(interval)
                item["time_interval"] = interval if interval > 0.0 else None
                item["next_time"] = 0.0 if interval > 0.0 else None

            if item["num_points"] <= 0:
                raise ValueError("DiagnosticOutput1D: line-plot num_points must be positive.")
            if item["xmax"] < item["x0"]:
                raise ValueError("DiagnosticOutput1D: line-plot xmax must be >= x0.")

            prepared.append(item)

        return prepared

    def _prepare_integrations(self, integrations):
        if integrations is None:
            return []
        if not isinstance(integrations, list):
            raise ValueError("DiagnosticOutput1D: output['integrations'] must be a list.")

        prepared = []
        for index, cfg in enumerate(integrations):
            if not isinstance(cfg, dict):
                raise ValueError("DiagnosticOutput1D: each integration entry must be a dictionary.")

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
            item["total_energy_file"] = item.get("total_energy_file", "totalenergy.txt")
            item["internal_energy_file"] = item.get("internal_energy_file", "internalenergy.txt")
            item["index"] = index
            prepared.append(item)

        return prepared

    def _prepare_log(self, log_cfg):
        if log_cfg is None:
            log_cfg = {}
        if not isinstance(log_cfg, dict):
            raise ValueError("DiagnosticOutput1D: output['log'] must be a dictionary.")

        cfg = dict(log_cfg)
        cfg["enabled"] = bool(cfg.get("enabled", True))
        cfg["file_name"] = str(cfg.get("file_name", "run.log"))
        cfg["log_every_step"] = bool(cfg.get("log_every_step", True))
        cfg["material_changes"] = bool(cfg.get("material_changes", True))
        cfg["material_change_states"] = bool(cfg.get("material_change_states", True))
        cfg["interface_fluxes"] = bool(cfg.get("interface_fluxes", False))

        stages = cfg.get("interface_flux_stages", ["RK1", "RK2"])
        if isinstance(stages, str):
            stages = [stages]
        cfg["interface_flux_stages"] = {str(stage).upper() for stage in stages}
        return cfg

    def _clean_previous_diagnostics(self):
        for item in self.line_plots:
            stem = os.path.splitext(os.path.basename(item["file_name"]))[0]
            pattern = os.path.join(self.out_dir, f"{stem}_*.txt")
            for path in glob.glob(pattern):
                os.remove(path)

        for item in self.integrations:
            for key in (
                "volume_file",
                "mass_file",
                "momentum_file",
                "total_energy_file",
                "internal_energy_file",
            ):
                file_name = item.get(key)
                if file_name:
                    path = self._output_path(file_name)
                    if os.path.exists(path):
                        os.remove(path)

        if self.log_cfg["enabled"]:
            log_path = self._output_path(self.log_cfg["file_name"])
            if os.path.exists(log_path):
                os.remove(log_path)

    def _output_path(self, file_name):
        file_name = str(file_name)
        if os.path.isabs(file_name):
            return file_name
        return os.path.join(self.out_dir, file_name)

    def _get_eos(self, material_id):
        material_id = int(material_id)
        if material_id in self.materials:
            return self.materials[material_id]
        key = str(material_id)
        if key in self.materials:
            return self.materials[key]
        raise ValueError(f"DiagnosticOutput1D: material id {material_id} is not defined.")

    def _primitive_fields(self, U, material_id):
        U_a = np.asarray(U, dtype=float)
        material_id_a = np.asarray(material_id, dtype=int)

        if U_a.shape != (self.N, 3):
            raise ValueError("DiagnosticOutput1D: U must have shape (N,3).")
        if material_id_a.shape != (self.N,):
            raise ValueError("DiagnosticOutput1D: material_id must have shape (N,).")

        rho = U_a[:, 0]
        if np.any(rho <= 0.0):
            raise ValueError("DiagnosticOutput1D: non-positive density encountered.")

        velocity = U_a[:, 1] / rho
        total_specific_energy = U_a[:, 2] / rho
        internal_specific_energy = total_specific_energy - 0.5 * velocity * velocity

        pressure = np.full(self.N, np.nan, dtype=float)
        temperature = np.full(self.N, np.nan, dtype=float)

        for mat_id in np.unique(material_id_a):
            mask = material_id_a == mat_id
            eos = self._get_eos(mat_id)
            pressure[mask] = np.asarray(
                p_of_rho_e(rho[mask], internal_specific_energy[mask], eos), dtype=float)
            try:
                temperature[mask] = np.asarray(
                    T_of_rho_e(rho[mask], internal_specific_energy[mask], eos), dtype=float)
            except (KeyError, TypeError, ValueError, NotImplementedError):
                temperature[mask] = np.nan

        return {
            "density": rho,
            "velocity": velocity,
            "pressure": pressure,
            "temperature": temperature,
            "internal_specific_energy": internal_specific_energy,
        }

    def _nearest_material_ids(self, sample_x, material_id):
        if self.N == 1:
            return np.full(sample_x.shape, int(np.asarray(material_id, dtype=int)[0]), dtype=int)

        indices = np.searchsorted(self.x_cells, sample_x)
        indices = np.clip(indices, 1, self.N - 1)
        left = indices - 1
        right = indices
        choose_right = np.abs(sample_x - self.x_cells[right]) < np.abs(sample_x - self.x_cells[left])
        nearest = np.where(choose_right, right, left)

        nearest[sample_x <= self.x_cells[0]] = 0
        nearest[sample_x >= self.x_cells[-1]] = self.N - 1
        return np.asarray(material_id, dtype=int)[nearest]

    def _material_aware_interpolation(self, sample_x, values, material_id):
        values = np.asarray(values, dtype=float)
        material_id = np.asarray(material_id, dtype=int)

        if self.N == 1:
            return np.full(sample_x.shape, values[0], dtype=float)

        indices = np.searchsorted(self.x_cells, sample_x)
        indices = np.clip(indices, 1, self.N - 1)
        left = indices - 1
        right = indices

        x_left = self.x_cells[left]
        x_right = self.x_cells[right]
        weight = (sample_x - x_left) / (x_right - x_left)
        weight = np.clip(weight, 0.0, 1.0)

        interpolated = (1.0 - weight) * values[left] + weight * values[right]

        different_material = material_id[left] != material_id[right]
        choose_right = np.abs(sample_x - x_right) < np.abs(sample_x - x_left)
        nearest_values = np.where(choose_right, values[right], values[left])
        interpolated[different_material] = nearest_values[different_material]

        interpolated[sample_x <= self.x_cells[0]] = values[0]
        interpolated[sample_x >= self.x_cells[-1]] = values[-1]
        return interpolated

    def _levelset_interpolation(self, sample_x, phi):
        """Interpolate the continuous level-set field on the requested line points."""
        if phi is None:
            return np.full(np.asarray(sample_x).shape, np.nan, dtype=float)

        phi = np.asarray(phi, dtype=float)
        sample_x = np.asarray(sample_x, dtype=float)
        if phi.shape != (self.N,):
            raise ValueError(
                "DiagnosticOutput1D: phi must have shape (N,) for line-plot output.")

        if self.N == 1:
            return np.full(sample_x.shape, phi[0], dtype=float)

        return np.interp(sample_x, self.x_cells, phi)

    def _material_0_to_1_interfaces(self, material_id, phi, x0, xmax):
        """Return native 0->1 interface locations for the extra material-1 plot point."""
        material_id = np.asarray(material_id, dtype=int)
        phi = None if phi is None else np.asarray(phi, dtype=float)

        interfaces = []
        for i in range(self.N - 1):
            if material_id[i] != 0 or material_id[i + 1] != 1:
                continue

            x_left = self.x_cells[i]
            x_right = self.x_cells[i + 1]
            x_interface = 0.5 * (x_left + x_right)

            if phi is not None:
                phi_left = phi[i]
                phi_right = phi[i + 1]
                denominator = phi_right - phi_left
                if (
                    np.isfinite(phi_left)
                    and np.isfinite(phi_right)
                    and abs(denominator) > 1.0e-300
                    and phi_left * phi_right <= 0.0
                ):
                    x_interface = (
                        x_left
                        - phi_left * (x_right - x_left) / denominator)

            if x0 <= x_interface <= xmax:
                interfaces.append((i, float(x_interface)))

        return interfaces

    def _material_1_one_sided_value(self, values, material_id, interface_cell, x_interface):
        """Evaluate a material-1 value at a 0->1 interface without crossing materials."""
        values = np.asarray(values, dtype=float)
        material_id = np.asarray(material_id, dtype=int)

        first = int(interface_cell) + 1
        if first >= self.N or material_id[first] != 1:
            raise ValueError(
                "DiagnosticOutput1D: expected material 1 immediately after material 0.")

        second = first + 1
        if second < self.N and material_id[second] == 1:
            x1 = self.x_cells[first]
            x2 = self.x_cells[second]
            if x2 != x1:
                weight = (x_interface - x1) / (x2 - x1)
                return float(values[first] + weight * (values[second] - values[first]))

        # If the material-1 region contains only one native cell, use that value.
        return float(values[first])

    def _append_material_1_interface_points(
            self, sample_x, pressure, density, velocity, temperature,
            sampled_material_id, levelset0, fields, material_id, phi, x0, xmax):
        """Insert one extra material-1 point at every native 0->1 interface.

        The original requested sample points are left untouched.  Only the extra
        material-1 row is added, using a one-sided material-1 reconstruction.
        """
        interfaces = self._material_0_to_1_interfaces(
            material_id, phi, x0, xmax)
        if not interfaces:
            return (
                sample_x, pressure, density, velocity, temperature,
                sampled_material_id, levelset0)

        rows = []
        for i in range(sample_x.shape[0]):
            rows.append((
                float(sample_x[i]), float(pressure[i]), float(density[i]),
                float(velocity[i]), float(temperature[i]),
                int(sampled_material_id[i]), float(levelset0[i]), 0))

        for interface_cell, x_interface in interfaces:
            rows.append((
                float(x_interface),
                self._material_1_one_sided_value(
                    fields["pressure"], material_id, interface_cell, x_interface),
                self._material_1_one_sided_value(
                    fields["density"], material_id, interface_cell, x_interface),
                self._material_1_one_sided_value(
                    fields["velocity"], material_id, interface_cell, x_interface),
                self._material_1_one_sided_value(
                    fields["temperature"], material_id, interface_cell, x_interface),
                1,
                0.0,
                1))

        # At the same x, keep the original material-0/sample row first and the
        # added material-1 interface row second.
        rows.sort(key=lambda row: (row[0], row[7]))

        sample_x = np.array([row[0] for row in rows], dtype=float)
        pressure = np.array([row[1] for row in rows], dtype=float)
        density = np.array([row[2] for row in rows], dtype=float)
        velocity = np.array([row[3] for row in rows], dtype=float)
        temperature = np.array([row[4] for row in rows], dtype=float)
        sampled_material_id = np.array([row[5] for row in rows], dtype=int)
        levelset0 = np.array([row[6] for row in rows], dtype=float)

        return (
            sample_x, pressure, density, velocity, temperature,
            sampled_material_id, levelset0)

    def _write_line_plot(self, item, step, t, U, material_id, phi=None, final=False):
        if not item["enabled"]:
            return

        fields = self._primitive_fields(U, material_id)
        sample_x = np.linspace(item["x0"], item["xmax"], item["num_points"])

        pressure = self._material_aware_interpolation(
            sample_x, fields["pressure"], material_id)
        density = self._material_aware_interpolation(
            sample_x, fields["density"], material_id)
        velocity = self._material_aware_interpolation(
            sample_x, fields["velocity"], material_id)
        temperature = self._material_aware_interpolation(
            sample_x, fields["temperature"], material_id)
        sampled_material_id = self._nearest_material_ids(sample_x, material_id)
        levelset0 = self._levelset_interpolation(sample_x, phi)

        (
            sample_x, pressure, density, velocity, temperature,
            sampled_material_id, levelset0
        ) = self._append_material_1_interface_points(
            sample_x, pressure, density, velocity, temperature,
            sampled_material_id, levelset0, fields, material_id, phi,
            item["x0"], item["xmax"])

        stem = os.path.splitext(os.path.basename(item["file_name"]))[0]
        if final and item["time_interval"] is None:
            file_name = f"{stem}_final.txt"
        else:
            file_name = f"{stem}_{int(step):07d}.txt"
        path = os.path.join(self.out_dir, file_name)

        with open(path, "w", newline="", encoding="utf-8") as file:
            file.write(f"# step={int(step)}\n")
            file.write(f"# time={float(t):.16e}\n")
            writer = csv.writer(file)
            writer.writerow([
                "x",
                "pressure",
                "density",
                "velocity",
                "temperature",
                "material_id",
                "levelset0",
            ])
            for i in range(sample_x.shape[0]):
                writer.writerow([
                    f"{sample_x[i]:.16e}",
                    f"{pressure[i]:.16e}",
                    f"{density[i]:.16e}",
                    f"{velocity[i]:.16e}",
                    f"{temperature[i]:.16e}",
                    int(sampled_material_id[i]),
                    f"{levelset0[i]:.16e}",
                ])

        self._last_line_step[id(item)] = int(step)

    def _calculate_integrals(
            self, U, material_id, phi=None,
            left_volumetric_var=None, right_volumetric_var=None):
        U_a = np.asarray(U, dtype=float)
        material_id_a = np.asarray(material_id, dtype=int)

        if U_a.shape != (self.N, 3):
            raise ValueError("DiagnosticOutput1D: U must have shape (N,3).")
        if material_id_a.shape != (self.N,):
            raise ValueError("DiagnosticOutput1D: material_id must have shape (N,).")

        rho = U_a[:, 0]
        momentum_density = U_a[:, 1]
        total_energy_density = U_a[:, 2]
        if np.any(rho <= 0.0):
            raise ValueError("DiagnosticOutput1D: non-positive density encountered.")

        internal_energy_density = (
            total_energy_density
            - 0.5 * momentum_density * momentum_density / rho)

        density_by_quantity = {
            "volume": np.ones(self.N, dtype=float),
            "mass": rho,
            "momentum": momentum_density,
            "total_energy": total_energy_density,
            "internal_energy": internal_energy_density,
        }

        results = {}
        for quantity, density in density_by_quantity.items():
            material_values = {}
            for mat_id in self.material_ids:
                mask = material_id_a == mat_id
                material_values[mat_id] = float(
                    np.sum(density[mask] * self.dx[mask]))
            total = float(np.sum(density * self.dx))
            results[quantity] = (total, material_values)

        volume_data_given = (
            left_volumetric_var is not None
            or right_volumetric_var is not None)

        if not volume_data_given:
            return results

        if phi is None or left_volumetric_var is None or right_volumetric_var is None:
            raise ValueError(
                "DiagnosticOutput1D: phi and both volumetric arrays are required "
                "for Volume integration.")

        return self._calculate_volume_integrals(
            results, U_a, material_id_a, phi,
            left_volumetric_var, right_volumetric_var)

    def _calculate_volume_integrals(
            self, results, U, material_id, phi,
            left_volumetric_var, right_volumetric_var):
        """Replace each cut-cell integral by its left/right subcell quantities."""
        phi = np.asarray(phi, dtype=float)
        left_volumetric_var = np.asarray(left_volumetric_var, dtype=float)
        right_volumetric_var = np.asarray(right_volumetric_var, dtype=float)

        if phi.shape != (self.N,):
            raise ValueError(
                "DiagnosticOutput1D: phi must have shape (N,) for Volume integration.")
        if left_volumetric_var.shape != (self.N, 3):
            raise ValueError(
                "DiagnosticOutput1D: left_volumetric_var must have shape (N,3).")
        if right_volumetric_var.shape != (self.N, 3):
            raise ValueError(
                "DiagnosticOutput1D: right_volumetric_var must have shape (N,3).")

        x_faces = np.zeros(self.N + 1, dtype=float)
        x_faces[:-1] = self.x_cells - 0.5 * self.dx
        x_faces[-1] = self.x_cells[-1] + 0.5 * self.dx[-1]

        interface_positions = find_zero_crossings_1d(self.x_cells, phi)
        active_cut_cells = np.zeros(self.N, dtype=bool)
        tolerance = 1.0e-8

        for x_gamma in interface_positions:

            # If the interface is on a cell face, there is no cut cell.
            if np.min(np.abs(x_faces - x_gamma)) <= tolerance:
                continue

            i = int(np.searchsorted(
                x_faces, x_gamma, side="right") - 1)

            if i < 0 or i >= self.N:
                continue

            if active_cut_cells[i]:
                raise ValueError(
                    "DiagnosticOutput1D: more than one interface lies inside one cell.")
            active_cut_cells[i] = True

            left_cells = np.where(self.x_cells < x_gamma)[0]
            right_cells = np.where(self.x_cells > x_gamma)[0]

            if left_cells.size == 0 or right_cells.size == 0:
                raise ValueError(
                    "DiagnosticOutput1D: Volume integration needs a material "
                    "cell on both sides of the interface.")

            left_material_id = int(material_id[left_cells[-1]])
            right_material_id = int(material_id[right_cells[0]])

            left_volume = x_gamma - x_faces[i]
            right_volume = x_faces[i + 1] - x_gamma

            Q_left = left_volumetric_var[i, :].copy()
            Q_right = right_volumetric_var[i, :].copy()

            if Q_left[0] <= 0.0 or Q_right[0] <= 0.0:
                raise ValueError(
                    "DiagnosticOutput1D: both subcell volumetric quantities "
                    "must be available in a cut cell.")

            # First remove the old whole-cell contribution. The global U[i]
            # represents only one selected side of the cut cell.
            old_material_id = int(material_id[i])
            old_mass = U[i, 0] * self.dx[i]
            old_momentum = U[i, 1] * self.dx[i]
            old_total_energy = U[i, 2] * self.dx[i]
            old_internal_energy = (
                U[i, 2]
                - 0.5 * U[i, 1] * U[i, 1] / U[i, 0]) * self.dx[i]

            old_values = {
                "volume": self.dx[i],
                "mass": old_mass,
                "momentum": old_momentum,
                "total_energy": old_total_energy,
                "internal_energy": old_internal_energy,
            }

            for quantity, old_value in old_values.items():
                total, material_values = results[quantity]
                total -= old_value
                material_values[old_material_id] -= old_value
                results[quantity] = (total, material_values)

            # The stored volumetric arrays are already conservative quantities:
            # Q = [mass, momentum, total energy].
            left_internal_energy = (
                Q_left[2]
                - 0.5 * Q_left[1] * Q_left[1] / Q_left[0])
            right_internal_energy = (
                Q_right[2]
                - 0.5 * Q_right[1] * Q_right[1] / Q_right[0])

            left_values = {
                "volume": left_volume,
                "mass": Q_left[0],
                "momentum": Q_left[1],
                "total_energy": Q_left[2],
                "internal_energy": left_internal_energy,
            }

            right_values = {
                "volume": right_volume,
                "mass": Q_right[0],
                "momentum": Q_right[1],
                "total_energy": Q_right[2],
                "internal_energy": right_internal_energy,
            }

            for quantity in results:
                total, material_values = results[quantity]

                total += left_values[quantity] + right_values[quantity]
                material_values[left_material_id] += left_values[quantity]
                material_values[right_material_id] += right_values[quantity]

                results[quantity] = (total, material_values)

        return results

    def _append_integral_row(self, path, t, total, material_values):
        new_file = not os.path.exists(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        with open(path, "a", encoding="utf-8") as file:
            if new_file:
                headings = ["time", "total"] + [f"material_{mat_id}" for mat_id in self.material_ids]
                file.write(" ".join(headings) + "\n")

            values = [float(t), float(total)]
            values.extend(float(material_values[mat_id]) for mat_id in self.material_ids)
            file.write(" ".join(f"{value:.16e}" for value in values) + "\n")

    def _write_integrations(
            self, item, step, t, U, material_id, phi=None,
            left_volumetric_var=None, right_volumetric_var=None):
        if not item["enabled"]:
            return

        results = self._calculate_integrals(
            U, material_id, phi,
            left_volumetric_var, right_volumetric_var)
        file_map = {
            "volume": item.get("volume_file"),
            "mass": item.get("mass_file"),
            "momentum": item.get("momentum_file"),
            "total_energy": item.get("total_energy_file"),
            "internal_energy": item.get("internal_energy_file"),
        }

        for quantity, file_name in file_map.items():
            if not file_name:
                continue
            total, material_values = results[quantity]
            self._append_integral_row(
                self._output_path(file_name), t, total, material_values)

        self._last_integration_step[item["index"]] = int(step)

    def _write_log(self, text):
        if not self.log_cfg["enabled"]:
            return
        path = self._output_path(self.log_cfg["file_name"])
        with open(path, "a", encoding="utf-8") as file:
            file.write(text)

    def _format_state(self, U, material_id):
        U = np.asarray(U, dtype=float)
        rho = float(U[0])
        mom = float(U[1])
        total_energy_density = float(U[2])

        if rho <= 0.0:
            return (
                f"U=[{rho:.16e}, {mom:.16e}, {total_energy_density:.16e}], "
                "primitive=invalid(non-positive density)"
            )

        velocity = mom / rho
        total_specific_energy = total_energy_density / rho
        internal_specific_energy = total_specific_energy - 0.5 * velocity * velocity
        eos = self._get_eos(material_id)

        pressure = float(p_of_rho_e(rho, internal_specific_energy, eos))
        try:
            temperature = float(T_of_rho_e(rho, internal_specific_energy, eos))
            temperature_text = f"{temperature:.16e}"
        except (KeyError, TypeError, ValueError, NotImplementedError):
            temperature_text = "not_available"

        return (
            f"U=[{rho:.16e}, {mom:.16e}, {total_energy_density:.16e}], "
            f"rho={rho:.16e}, u={velocity:.16e}, p={pressure:.16e}, "
            f"e={internal_specific_energy:.16e}, T={temperature_text}"
        )

    def initialize(
            self, step, t, U, material_id, phi=None,
            left_volumetric_var=None, right_volumetric_var=None):
        counts = {
            mat_id: int(np.count_nonzero(np.asarray(material_id, dtype=int) == mat_id))
            for mat_id in self.material_ids
        }
        self._write_log(
            "=== 1D solver diagnostic log ===\n"
            f"initial_step={int(step)}, initial_time={float(t):.16e}, N={self.N}\n"
            f"material_cell_counts={counts}\n"
        )

        for item in self.line_plots:
            if item["enabled"] and item["time_interval"] is not None:
                self._write_line_plot(item, step, t, U, material_id, phi=phi)
                item["next_time"] = item["time_interval"]

        for item in self.integrations:
            if not item["enabled"]:
                continue
            self._write_integrations(
                item, step, t, U, material_id, phi,
                left_volumetric_var, right_volumetric_var)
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
            id_left = int(record["idL"])
            id_right = int(record["idR"])
            text = (
                f"INTERFACE_FLUX step={int(step)} time={float(t):.16e} stage={stage_upper} "
                f"face={int(record['face'])} x_face={float(record['x_face']):.16e} "
                f"idL={id_left} idR={id_right}\n"
                f"  UL: {self._format_state(record['UL'], id_left)}\n"
                f"  UR: {self._format_state(record['UR'], id_right)}\n"
                f"  FL=[{record['FL'][0]:.16e}, {record['FL'][1]:.16e}, {record['FL'][2]:.16e}]\n"
                f"  FR=[{record['FR'][0]:.16e}, {record['FR'][1]:.16e}, {record['FR'][2]:.16e}]\n"
            )
            self._write_log(text)

        return callback

    def record_step(
            self, step, t, dt, U_old, U_candidate, U_new,
            material_id_old, material_id_new, crossed_cells, phi=None,
            left_volumetric_var=None, right_volumetric_var=None):
        material_id_old = np.asarray(material_id_old, dtype=int)
        material_id_new = np.asarray(material_id_new, dtype=int)
        crossed_cells = np.asarray(crossed_cells, dtype=bool)

        changed = np.flatnonzero(material_id_old != material_id_new)
        if self.log_cfg["log_every_step"]:
            fields = self._primitive_fields(U_new, material_id_new)
            counts = {
                mat_id: int(np.count_nonzero(material_id_new == mat_id))
                for mat_id in self.material_ids
            }
            self._write_log(
                f"STEP step={int(step)} time={float(t):.16e} dt={float(dt):.16e} "
                f"rho_min={np.min(fields['density']):.16e} rho_max={np.max(fields['density']):.16e} "
                f"p_min={np.min(fields['pressure']):.16e} p_max={np.max(fields['pressure']):.16e} "
                f"u_min={np.min(fields['velocity']):.16e} u_max={np.max(fields['velocity']):.16e} "
                f"material_changes={changed.size} crossed_cells={int(np.count_nonzero(crossed_cells))} "
                f"material_cell_counts={counts}\n"
            )

        if self.log_cfg["material_changes"] and changed.size > 0:
            for cell in changed:
                text = (
                    f"MATERIAL_CHANGE step={int(step)} time={float(t):.16e} cell={int(cell)} "
                    f"x={self.x_cells[cell]:.16e} old_id={int(material_id_old[cell])} "
                    f"new_id={int(material_id_new[cell])} crossed={bool(crossed_cells[cell])}\n"
                )
                if self.log_cfg["material_change_states"]:
                    text += (
                        f"  old_state: {self._format_state(U_old[cell], material_id_old[cell])}\n"
                        f"  candidate_before_repair: {self._format_state(U_candidate[cell], material_id_old[cell])}\n"
                        f"  new_state_after_repair: {self._format_state(U_new[cell], material_id_new[cell])}\n"
                    )
                self._write_log(text)

        for item in self.line_plots:
            if not item["enabled"] or item["time_interval"] is None:
                continue
            if t + 1.0e-15 >= item["next_time"]:
                self._write_line_plot(
                    item, step, t, U_new, material_id_new, phi=phi)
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
                    item, step, t, U_new, material_id_new, phi,
                    left_volumetric_var, right_volumetric_var)
                if not item["every_time_step"] and item["time_interval"] is not None:
                    while item["next_time"] <= t + 1.0e-15:
                        item["next_time"] += item["time_interval"]

    def finalize(
            self, step, t, U, material_id, phi=None,
            left_volumetric_var=None, right_volumetric_var=None):
        for item in self.line_plots:
            if not item["enabled"]:
                continue
            if self._last_line_step.get(id(item)) != int(step):
                self._write_line_plot(
                    item,
                    step,
                    t,
                    U,
                    material_id,
                    phi=phi,
                    final=item["time_interval"] is None,
                )

        for item in self.integrations:
            if not item["enabled"]:
                continue
            if self._last_integration_step.get(item["index"]) != int(step):
                self._write_integrations(
                    item, step, t, U, material_id, phi,
                    left_volumetric_var, right_volumetric_var)

        self._write_log(
            f"=== NORMAL TERMINATION step={int(step)} time={float(t):.16e} ===\n"
        )