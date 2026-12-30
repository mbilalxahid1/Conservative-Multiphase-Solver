"""
Numerical fluxes for 1D Euler.

Same-material faces use Rusanov (LLF) or generalized Roe flux.
Different-material faces keep the FIVER one-sided interface treatment:
1. solve the exact two-material NASG Riemann problem,
2. build one star state on each material side,
3. compute the selected one-sided fluxes using each material EOS.
"""
import numpy as np
from models.eos_nasg import (p_of_rho_e, primitive_to_conservative_1d,
                             dpdrho_conste, dpde_constrho)
from models.sound_speed import sound_speed


def _primitive_from_U(U, eos):
    U = np.asarray(U, dtype=float)
    if U.shape != (3,):
        raise ValueError('_primitive_from_U: U must have shape (3,).')
    rho = float(U[0]); mom = float(U[1]); Et = float(U[2])
    if rho <= 0.0:
        raise ValueError('_primitive_from_U: rho must be > 0.')
    u = mom / rho
    E = Et / rho
    e = E - 0.5*u*u
    p = float(p_of_rho_e(rho, e, eos))
    c = float(sound_speed(rho, e, eos))
    return rho, u, Et, e, p, c


def _physical_flux_from_state(rho, u, Et, p):
    F = np.zeros(3, dtype=float)
    F[0] = rho*u
    F[1] = rho*u*u + p
    F[2] = u*(Et + p)
    return F


def _rusanov_same_material_face(UL, UR, eosL, eosR):
    rhoL, uL, EtL, _eL, pL, cL = _primitive_from_U(UL, eosL)
    rhoR, uR, EtR, _eR, pR, cR = _primitive_from_U(UR, eosR)
    FL = _physical_flux_from_state(rhoL, uL, EtL, pL)
    FR = _physical_flux_from_state(rhoR, uR, EtR, pR)
    alpha = max(abs(uL)+cL, abs(uR)+cR)
    return 0.5*(FL+FR) - 0.5*alpha*(UR-UL)


def _nasg_parameters(eos):
    eos_params = eos['nasg'] if isinstance(eos, dict) and 'nasg' in eos else eos
    gamma = float(eos_params['gamma'])
    p_c = float(eos_params['p_c'])
    b = float(eos_params['b'])

    if gamma <= 1.0:
        raise ValueError('_nasg_parameters: gamma must be > 1.')

    return gamma, p_c, b


def _wave_curve(p_star, rho, p, c, eos):
    gamma, p_c, b = _nasg_parameters(eos)
    V = 1.0 / rho
    V_minus_b = V - b
    P = p + p_c
    P_star = p_star + p_c

    if V_minus_b <= 0.0:
        raise ValueError('_wave_curve: (1/rho - b) must be > 0.')
    if P <= 0.0 or P_star <= 0.0:
        raise ValueError('_wave_curve: p + p_c and p_star + p_c must be > 0.')

    if p_star > p:
        denominator = (gamma + 1.0) * P_star + (gamma - 1.0) * P
        velocity_change = (p_star - p) * np.sqrt(2.0 * V_minus_b / denominator)
        V_minus_b_star = V_minus_b * (((gamma + 1.0) * P + (gamma - 1.0) * P_star) / denominator)
    else:
        pressure_ratio = P_star / P
        exponent = (gamma - 1.0) / (2.0 * gamma)
        velocity_change = (2.0 * c * (1.0 - b * rho) / (gamma - 1.0)
            * (pressure_ratio ** exponent - 1.0))
        V_minus_b_star = V_minus_b * pressure_ratio ** (-1.0 / gamma)

    rho_star = 1.0 / (b + V_minus_b_star)

    if not np.isfinite(velocity_change) or not np.isfinite(rho_star):
        raise ValueError('_wave_curve: non-finite star state encountered.')
    if rho_star <= 0.0:
        raise ValueError('_wave_curve: star density must be > 0.')

    return float(velocity_change), float(rho_star)


def _exact_star_pressure_velocity_density(UL, UR, eosL, eosR):
    rhoL, uL, _EtL, _eL, pL, cL = _primitive_from_U(UL, eosL)
    rhoR, uR, _EtR, _eR, pR, cR = _primitive_from_U(UR, eosR)
    _gammaL, p_cL, _bL = _nasg_parameters(eosL)
    _gammaR, p_cR, _bR = _nasg_parameters(eosR)

    if not np.isfinite(cL) or not np.isfinite(cR) or cL <= 0.0 or cR <= 0.0:
        raise ValueError(
            '_exact_star_pressure_velocity_density: sound speeds must be finite and > 0.') #checking p+pc​>0

    pressure_scale = max(abs(pL), abs(pR), abs(p_cL), abs(p_cR), 1.0)
    velocity_scale = max(abs(uL), abs(uR), cL, cR, 1.0)

    if (abs(pL - pR) <= 1.0e-12 * pressure_scale # checking if initial pressure and velocity are already equal
        and abs(uL - uR) <= 1.0e-12 * velocity_scale):
        return 0.5 * (pL + pR), 0.5 * (uL + uR), rhoL, rhoR #it is returning the average p and v

    pressure_floor = max(-p_cL, -p_cR) + 1.0e-11 * pressure_scale

    def residual(p_trial): # local helper function
        fL, _rho_starL = _wave_curve(p_trial, rhoL, pL, cL, eosL) # velocity changes across the left wave
        fR, _rho_starR = _wave_curve(p_trial, rhoR, pR, cR, eosR)
        return fL + fR + uR - uL

    p_low = pressure_floor # minimum physically admissible pressure
    f_low = residual(p_low) # for residual convergence of Rieman sol

    if f_low > 0.0: # basically means left and right states are separating very strongly
        raise ValueError(
            '_exact_star_pressure_velocity_density: no Riemann solution.')

    p_pv = 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rhoL + rhoR) * (cL + cR) # approximates the star initial pressure
    p_high = max(pL, pR, p_pv, pressure_floor + pressure_scale)
    f_high = residual(p_high)

    for _ in range(100):
        if f_high >= 0.0:
            break
        p_high = pressure_floor + 2.0 * (p_high - pressure_floor) # doubles the pressure search region
        f_high = residual(p_high)
    else:
        raise RuntimeError(
            '_exact_star_pressure_velocity_density: failed to bracket p_star.')

    p_star = 0.5 * (p_low + p_high)

    for _ in range(100): #bisection method for converging the pressures
        p_star = 0.5 * (p_low + p_high)
        f_star = residual(p_star)

        if abs(f_star) <= 1.0e-12 * velocity_scale: # exact solution should satisfy F_star=0
            break
        if (p_high - p_low) <= 1.0e-11 * max(abs(p_star), 1.0):
            break

        if f_star > 0.0:
            p_high = p_star
        else:
            p_low = p_star
    else:
        raise RuntimeError(
            '_exact_star_pressure_velocity_density: p_star iteration did not converge.')

    fL, rho_starL = _wave_curve(p_star, rhoL, pL, cL, eosL)
    fR, rho_starR = _wave_curve(p_star, rhoR, pR, cR, eosR)
    u_star = 0.5 * (uL + uR + fR - fL) # just to average at the end to remove small differences

    if not np.isfinite(p_star) or not np.isfinite(u_star):
        raise ValueError(
            '_exact_star_pressure_velocity_density: non-finite p_star or u_star.')

    return p_star, u_star, rho_starL, rho_starR


def bimaterial_interface_fluxes(UL, UR, eosL, eosR,
        return_star_velocity=False, return_star_data=False, flux_method="Rusanov"):
    p_star, u_star, rho_starL, rho_starR = (
        _exact_star_pressure_velocity_density(UL, UR, eosL, eosR))

    UstarL = primitive_to_conservative_1d(
        rho_starL, u_star, p_star, eosL)
    UstarR = primitive_to_conservative_1d(
        rho_starR, u_star, p_star, eosR)

    F_left = _same_material_flux(UL, UstarL, eosL, flux_method)
    F_right = _same_material_flux(UstarR, UR, eosR, flux_method)

    if return_star_data:
        return F_left, F_right, u_star, p_star, UstarL, UstarR

    if return_star_velocity:
        return F_left, F_right, u_star

    return F_left, F_right


def rusanov_flux(UL, UR, materials, mat_id_L, mat_id_R, interface_flux='shared'):
    UL_a = np.asarray(UL, dtype=float)
    UR_a = np.asarray(UR, dtype=float)
    one_face = False
    if UL_a.ndim == 1:
        UL_a = UL_a.reshape(1,3); UR_a = UR_a.reshape(1,3); one_face=True
    M = UL_a.shape[0]
    matL = np.asarray(mat_id_L, dtype=int); matR = np.asarray(mat_id_R, dtype=int)
    if matL.ndim == 0: matL = np.full(M, int(matL), dtype=int)
    if matR.ndim == 0: matR = np.full(M, int(matR), dtype=int)
    Fhat = np.zeros_like(UL_a)
    for i in range(M):
        eosL = materials[int(matL[i])]
        eosR = materials[int(matR[i])]
        Fhat[i,:] = _rusanov_same_material_face(UL_a[i,:], UR_a[i,:], eosL, eosR)
    if one_face: return Fhat.reshape(3,)
    return Fhat

# Roe flux (Hu et al. general-EOS Roe averaging, as in M2C FluxFcnGenRoe.h).
def _roe_same_material_face(UL, UR, eos, entropy_delta=0.2):
    rhoL, uL, EtL, eL, pL, cL = _primitive_from_U(UL, eos)
    rhoR, uR, EtR, eR, pR, cR = _primitive_from_U(UR, eos)
    FL = _physical_flux_from_state(rhoL, uL, EtL, pL)
    FR = _physical_flux_from_state(rhoR, uR, EtR, pR)

    sqL, sqR = np.sqrt(rhoL), np.sqrt(rhoR)
    rho_hat = sqL * sqR
    denom = sqL + sqR

    def average(a, b):
        return (sqL * a + sqR * b) / denom

    u_hat = average(uL, uR)
    H_hat = average((EtL + pL) / rhoL, (EtR + pR) / rhoR)
    e_hat = average(eL, eR)
    delta_rho = rhoR - rhoL
    delta_u = uR - uL
    delta_e = eR - eL
    delta_p = pR - pL

    # Follow M2C generalized Roe EOS derivative averaging.
    GammaL = float(dpde_constrho(rhoL, eL, eos)) / rhoL
    GammaR = float(dpde_constrho(rhoR, eR, eos)) / rhoR
    gamma_avg = average(GammaL, GammaR)
    prho_avg = average(float(dpdrho_conste(rhoL, eL, eos)),
                       float(dpdrho_conste(rhoR, eR, eos)))

    w_rho = (delta_rho / rho_hat) ** 2
    # Avoid division by zero if internal energies are zero or shifted by q.
    # NASG's reference energy q is arbitrary; Roe flux should not depend on it.
    q = float(eos['nasg']['q'])
    e_scale = max(abs(e_hat - q), abs(eL - q), abs(eR - q), 1.0e-30)
    w_e = (delta_e / e_scale) ** 2
    eps = 1.0e-10
    weight = w_rho + w_e + eps
    prho_hat = ((w_e + eps) * prho_avg
                + (delta_p - gamma_avg * rho_hat * delta_e)
                * delta_rho / (rho_hat * rho_hat)) / weight
    gamma_hat = ((w_rho + eps) * gamma_avg
                 + (delta_p - prho_avg * delta_rho)
                 * delta_e / (rho_hat * e_scale * e_scale)) / weight
    p_rho_hat = average(pL / rhoL, pR / rhoR) + 0.5 * (delta_u / denom) ** 2
    c2_hat = prho_hat + gamma_hat * p_rho_hat

    if (not np.isfinite(c2_hat) or c2_hat <= 0.0 or
            not np.isfinite(gamma_hat) or abs(gamma_hat) < 1.0e-12):
        return _rusanov_same_material_face(UL, UR, eos, eos)

    c_hat = np.sqrt(c2_hat)
    # Harten entropy fix, with the same default coefficient (0.2) as M2C.
    lam = np.array([u_hat - c_hat, u_hat, u_hat + c_hat], dtype=float)
    entropy_tol = entropy_delta * max(abs(lam))
    lam_abs = np.abs(lam)
    if entropy_tol > 0.0:
        small = lam_abs < entropy_tol
        lam_abs[small] = (lam[small] ** 2 + entropy_tol ** 2) / (2.0 * entropy_tol)

    a_minus = (delta_p - rho_hat * c_hat * delta_u) / (2.0 * c2_hat)
    a_contact = delta_rho - delta_p / c2_hat
    a_plus = (delta_p + rho_hat * c_hat * delta_u) / (2.0 * c2_hat)
    E_contact = e_hat + 0.5 * u_hat * u_hat - prho_hat / gamma_hat
    r_minus = np.array([1.0, u_hat - c_hat, H_hat - u_hat * c_hat])
    r_contact = np.array([1.0, u_hat, E_contact])
    r_plus = np.array([1.0, u_hat + c_hat, H_hat + u_hat * c_hat])

    dissipation = (lam_abs[0] * a_minus * r_minus
                   + lam_abs[1] * a_contact * r_contact
                   + lam_abs[2] * a_plus * r_plus)
    result = 0.5 * (FL + FR - dissipation)
    if not np.all(np.isfinite(result)):
        return _rusanov_same_material_face(UL, UR, eos, eos)
    return result


def _same_material_flux(UL, UR, eos, method):
    kind = str(method).strip().lower()
    if kind in ('rusanov', 'llf'):
        return _rusanov_same_material_face(UL, UR, eos, eos)
    if kind == 'roe':
        return _roe_same_material_face(UL, UR, eos)
    raise ValueError('Numerical flux must be Rusanov/LLF or Roe: ' + str(method))


def numerical_flux(UL, UR, materials, mat_id_L, mat_id_R, method='Rusanov'):
    """Select either Rusanov or Roe for same-material faces."""
    if str(method).strip().lower() in ('rusanov', 'llf'):
        return rusanov_flux(UL, UR, materials, mat_id_L, mat_id_R)

    if str(method).strip().lower() != 'roe':
        raise ValueError('numerical_flux: flux must be Rusanov/LLF or Roe.')

    UL_a, UR_a = np.asarray(UL, dtype=float), np.asarray(UR, dtype=float)
    if UL_a.ndim == 1:
        matL, matR = int(mat_id_L), int(mat_id_R)
        if matL != matR:
            raise ValueError('numerical_flux: Roe requires a single material EOS.')
        return _roe_same_material_face(UL_a, UR_a, materials[matL])

    M = UL_a.shape[0]
    matL = np.broadcast_to(mat_id_L, (M,))
    matR = np.broadcast_to(mat_id_R, (M,))
    fluxes = np.zeros_like(UL_a)
    for i in range(M):
        if int(matL[i]) != int(matR[i]):
            raise ValueError('numerical_flux: Roe requires a single material EOS.')
        fluxes[i, :] = _roe_same_material_face(
            UL_a[i, :], UR_a[i, :], materials[int(matL[i])])
    return fluxes


def roe_flux(UL, UR, materials, mat_id_L, mat_id_R):
    """Roe flux with the same calling convention as rusanov_flux."""
    return numerical_flux(UL, UR, materials, mat_id_L, mat_id_R, method='Roe')
