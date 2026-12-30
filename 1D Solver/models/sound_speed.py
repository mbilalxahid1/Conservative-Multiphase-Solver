"""
Sound speed wrapper for the NASG EOS utilities.
"""

from models.eos_nasg import c_of_rho_e


def sound_speed(rho, e, eos):
    """
    Return sound speed c(rho,e) using the EOS utility file.
    """
    return c_of_rho_e(rho, e, eos)
