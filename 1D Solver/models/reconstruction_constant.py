"""
Piecewise-constant or limited piecewise-linear reconstruction for 1D Euler.

UL and UR contain the left and right conservative states at N+1 cell faces.
"""
import numpy as np
from models.eos_nasg import (conservative_to_primitive_1d,
                             primitive_to_conservative_1d,
                             dpdrho_conste, dpde_constrho)
from models.sound_speed import sound_speed


def reconstruct_constant(U): # First-order reconstruction
    U_a = np.asarray(U, dtype=float)

    if U_a.ndim != 2 or U_a.shape[1] != 3:
        raise ValueError("reconstruct_constant: U must have shape (N,3).")
    N = U_a.shape[0]
    if N < 1:
        raise ValueError("reconstruct_constant: N must be >= 1.")

    UL = np.zeros((N + 1, 3), dtype=float)
    UR = np.zeros((N + 1, 3), dtype=float)

    UL[1:N, :] = U_a[0:N - 1, :]
    UR[1:N, :] = U_a[1:N, :]
    UL[0, :] = U_a[0, :]
    UR[0, :] = U_a[0, :]
    UL[N, :] = U_a[N - 1, :]
    UR[N, :] = U_a[N - 1, :]
    return UL, UR


def _minmod_limiter(dq_left, dq_right, A, B, alpha, limiter):
    """M2C generalized minmod, applied to one cell's three state variables."""
    if limiter == 'none':
        return B / (A + 1.0) * (dq_left + dq_right)

    result = np.zeros(3, dtype=float)
    same_sign = dq_left * dq_right > 0.0
    middle = B / (A + 1.0) * (dq_left + dq_right)
    for k in range(3):
        if same_sign[k]:
            values = (alpha * dq_left[k], middle[k], alpha * dq_right[k])
            result[k] = min(values) if dq_left[k] > 0.0 else max(values)
    return result


def _characteristic_differences(dU, rho, u, e, p, c, eos, primitive):
    """Project one state difference into the local 1D Euler characteristics."""
    drho = dU[0]
    if primitive:
        du, dp = dU[1], dU[2]
    else:
        gamma_eos = float(dpde_constrho(rho, e, eos)) / rho
        dpdrho = float(dpdrho_conste(rho, e, eos))
        du = (dU[1] - u * drho) / rho
        dp = (dpdrho + gamma_eos * (0.5 * u * u - e)) * drho
        dp += gamma_eos * (dU[2] - u * dU[1])
    c2 = c * c
    return np.array([(dp - rho * c * du) / (2.0 * c2),
                     drho - dp / c2,
                     (dp + rho * c * du) / (2.0 * c2)])


def reconstruct_linear(U, dx, materials, material_id, reconstruction_cfg,
                       phi=None, x_cells=None, x_faces=None):
    """MUSCL linear reconstruction with M2C generalized minmod slopes.

    Reconstruction is kept constant across material changes and around cut
    cells in the Volume method, where U may represent a mixed-cell state.
    """
    U = np.asarray(U, dtype=float)
    dx = np.asarray(dx, dtype=float)
    material_id = np.asarray(material_id, dtype=int)
    N = len(U)
    if U.shape != (N, 3) or dx.shape != (N,) or material_id.shape != (N,):
        raise ValueError('reconstruct_linear: invalid U, dx or material_id shape.')
    if np.any(dx <= 0.0):
        raise ValueError('reconstruct_linear: cell widths must be positive.')

    variable_type = str(reconstruction_cfg.get('variable_type', 'Conservative')).lower()
    primitive = variable_type in ('primitive', 'primitivecharacteristic')
    characteristic = variable_type in ('primitivecharacteristic', 'conservativecharacteristic')
    if variable_type not in ('primitive', 'conservative',
                             'primitivecharacteristic', 'conservativecharacteristic'):
        raise ValueError('reconstruct_linear: unknown variable_type ' + variable_type)

    limiter = str(reconstruction_cfg.get('limiter', 'GeneralizedMinMod')).lower()
    if limiter not in ('generalizedminmod', 'minmod', 'none'):
        raise ValueError('reconstruct_linear: supported limiters are GeneralizedMinMod and None.')
    alpha = float(reconstruction_cfg.get('generalized_minmod_coefficient', 1.2))
    if not 1.0 <= alpha <= 2.0:
        raise ValueError('reconstruct_linear: generalized_minmod_coefficient must be 1..2.')

    values = U.copy()
    if primitive:
        for i in range(N):
            rho, u, p, _e, _T = conservative_to_primitive_1d(U[i], materials[int(material_id[i])])
            values[i, :] = (rho, u, p)

    # A cut cell's stored U can mix the two material states. Keep the cut
    # cell and its two immediate neighbors constant for stable Volume updates.
    blocked = np.zeros(N, dtype=bool)
    if phi is not None and x_cells is not None and x_faces is not None:
        from models.level_set_solution import find_zero_crossings_1d
        for xi in find_zero_crossings_1d(np.asarray(x_cells), np.asarray(phi)):
            if np.min(np.abs(np.asarray(x_faces) - xi)) > 1.0e-8:
                j = int(np.searchsorted(x_faces, xi, side='right') - 1)
                blocked[max(0, j - 2): min(N, j + 3)] = True

    left_state = values.copy()
    right_state = values.copy()
    for i in range(1, N - 1):
        if blocked[i] or material_id[i - 1] != material_id[i] or material_id[i + 1] != material_id[i]:
            continue

        dql = values[i, :] - values[i - 1, :]
        dqr = values[i + 1, :] - values[i, :]
        A = (dx[i - 1] + dx[i]) / (dx[i] + dx[i + 1])
        B = 2.0 * dx[i] / (dx[i] + dx[i + 1])

        if characteristic:
            eos = materials[int(material_id[i])]
            if primitive:
                rho, u, p = values[i, :]
                e = float(conservative_to_primitive_1d(U[i, :], eos)[3])
            else:
                rho, u, p, e, _T = conservative_to_primitive_1d(U[i, :], eos)
            c = float(sound_speed(rho, e, eos))
            if c <= 0.0:
                raise ValueError('reconstruct_linear: characteristic sound speed must be positive.')
            dql = _characteristic_differences(dql, rho, u, e, p, c, eos, primitive)
            dqr = _characteristic_differences(dqr, rho, u, e, p, c, eos, primitive)

        slope = _minmod_limiter(dql, dqr, A, B, alpha, limiter)
        if characteristic:
            a0, a1, a2 = slope
            if primitive:
                slope = np.array([a0 + a1 + a2,
                                  c * (a2 - a0) / rho,
                                  c * c * (a0 + a2)])
            else:
                gamma_eos = float(dpde_constrho(rho, e, eos)) / rho
                p_rho = float(dpdrho_conste(rho, e, eos))
                H = (U[i, 2] + p) / rho
                contact_e = e + 0.5 * u * u - p_rho / gamma_eos
                slope = (a0 * np.array([1.0, u - c, H - u * c])
                         + a1 * np.array([1.0, u, contact_e])
                         + a2 * np.array([1.0, u + c, H + u * c]))

        minus = values[i, :] - 0.5 * slope
        plus = values[i, :] + 0.5 * slope

        eos = materials[int(material_id[i])]
        if primitive:
            # A nonphysical reconstructed face is replaced by the cell state.
            gamma, pc, b = (float(eos['nasg'][key]) for key in ('gamma', 'p_c', 'b'))
            if (min(minus[0], plus[0]) <= 0.0
                    or min(minus[2] + pc, plus[2] + pc) <= 0.0
                    or b * max(minus[0], plus[0]) >= 1.0):
                continue
        else:
            if min(minus[0], plus[0]) <= 0.0:
                continue
            try:
                for face in (minus, plus):
                    rho_f, u_f, p_f, e_f, _T = conservative_to_primitive_1d(face, eos)
                    if p_f + float(eos['nasg']['p_c']) <= 0.0:
                        raise ValueError('nonphysical face pressure')
            except ValueError:
                continue
        left_state[i, :] = minus
        right_state[i, :] = plus

    if primitive:
        for i in range(N):
            eos = materials[int(material_id[i])]
            left_state[i, :] = primitive_to_conservative_1d(*left_state[i, :], eos)
            right_state[i, :] = primitive_to_conservative_1d(*right_state[i, :], eos)

    UL, UR = reconstruct_constant(U)
    UL[1:N, :] = right_state[:-1, :]
    UR[1:N, :] = left_state[1:, :]
    UL[N, :] = right_state[N - 1, :]
    UR[0, :] = left_state[0, :]
    return UL, UR
