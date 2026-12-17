"""PVT & Fluid Property helper functions for WELLOPTIMA AI."""
import math


def oil_sg_from_api(api: float) -> float:
    return 141.5 / (131.5 + max(5.0, float(api)))


def papay_z_factor(p_psia: float, temp_f: float, gas_sg: float) -> float:
    """Papay explicit gas compressibility factor Z with Standing pseudo-critical correlations."""
    t_r = float(temp_f) + 459.67
    sg = max(0.55, min(1.5, float(gas_sg)))
    p_pc = 756.8 - 131.0 * sg - 3.6 * (sg ** 2)
    t_pc = 169.2 + 349.5 * sg - 74.0 * (sg ** 2)
    p_pr = max(0.02, float(p_psia) / max(120.0, p_pc))
    t_pr = max(1.05, t_r / max(120.0, t_pc))
    z = 1.0 - (3.52 * p_pr / (10.0 ** (0.9813 * t_pr))) + (0.274 * (p_pr ** 2) / (10.0 ** (0.8157 * t_pr)))
    return max(0.35, min(1.30, z))


def local_gas_fvf_cf_scf(p_psia: float, temp_f: float, z: float) -> float:
    t_r = float(temp_f) + 459.67
    return 0.02827 * z * t_r / max(14.7, float(p_psia))


def local_gas_density_lb_ft3(p_psia: float, temp_f: float, gas_sg: float, z: float) -> float:
    t_r = float(temp_f) + 459.67
    return (28.97 * float(gas_sg) * float(p_psia)) / (10.73 * t_r * z)


def haaland_friction_factor(reynolds: float, rel_roughness: float) -> float:
    """Explicit Haaland approximation to Colebrook-White Darcy friction factor."""
    if reynolds <= 2100.0:
        return 64.0 / max(1.0, reynolds)
    inner = (max(1e-7, rel_roughness) / 3.7) ** 1.11 + (6.9 / reynolds)
    return 1.0 / ((-1.8 * math.log10(max(1e-12, inner))) ** 2)
