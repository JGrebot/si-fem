r"""S-matrix helpers: reference-plane shifts, physical-consistency metrics, Touchstone I/O.

Conventions: e^{+j w t} (the convention Touchstone files and scikit-rf assume), S arrays of shape
(F, P, P) or (P, P), S[m, q] = outgoing wave at port m for a unit incident wave at port q.

Reference-plane shift (de-embedding). A port mode travels along a uniform feed as exp(-j beta z).
Moving the reference plane of port m by a distance d_m towards the device (removing a length d_m of
feed line) multiplies the incident and the outgoing wave at that port by exp(+j beta_m d_m) each, so

    S'_mq = S_mq exp(+j beta_m d_m) exp(+j beta_q d_q)

(d < 0 adds line). Example: an empty guide of length L with S21 = exp(-j beta L) de-embedded by
d = (L/2, L/2) gives S'21 = 1. For a lossy feed use the complex beta (Im beta <= 0).

Metrics. For a lossless structure S is unitary, S^H S = I (power conservation, derived in
``sifem.fem3d`` section 6); for a reciprocal one (any linear isotropic medium, lossy or not)
S = S^T; a passive structure has largest singular value sigma_max(S) <= 1 (the outgoing power never
exceeds the incoming power, for any combination of incident waves).

Reference impedance. ``fem3d`` gives power-wave S-parameters on 1 W modes, i.e. referenced to each
port mode's own impedance Z_m (any real scalar impedance consistent with that power normalisation
gives the same S). For a TEM or quasi-TEM line with a defined Z_m (e.g. Z_pi of a microstrip),
``renormalize`` changes the reference to, say, 50 Ohm (power-wave definition, scikit-rf
``s_def="power"``). Waveguide S-parameters are normally left on the modal reference.
"""
import numpy as np


def deembed(S, beta, d):
    """Shift reference planes: S'_mq = S_mq exp(j beta_m d_m) exp(j beta_q d_q).

    S : (P, P) or (F, P, P); beta : (P,) or (F, P) (1/m, complex allowed); d : (P,) (m, positive
    moves the reference plane into the device)."""
    S = np.asarray(S, complex)
    ph = np.exp(1j * np.asarray(beta, complex) * np.asarray(d, float))
    return S * ph[..., :, None] * ph[..., None, :]


def reciprocity_error(S):
    """max |S - S^T| (per frequency if S is (F, P, P))."""
    S = np.asarray(S)
    return np.abs(S - np.swapaxes(S, -1, -2)).max(axis=(-2, -1))


def unitarity_error(S):
    """max |S^H S - I| (per frequency): 0 for a lossless structure."""
    S = np.asarray(S)
    G = np.conj(np.swapaxes(S, -1, -2)) @ S
    return np.abs(G - np.eye(S.shape[-1])).max(axis=(-2, -1))


def sigma_max(S):
    """Largest singular value of S (per frequency): <= 1 for a passive structure."""
    return np.linalg.svd(np.asarray(S), compute_uv=False)[..., 0]


def passivity_violation(S):
    """max(sigma_max(S) - 1, 0) per frequency."""
    return np.maximum(sigma_max(S) - 1.0, 0.0)


def absorbed_power(S):
    """1 - sum_m |S_mq|^2 for each excitation q (per frequency): the fraction of the incident power
    at port q that is absorbed (walls, lossy media) instead of leaving through a port. 0 for every q
    if lossless; equals ``fem3d.Solution.wall_loss`` for impedance walls (fem3d section 9)."""
    S = np.asarray(S)
    return 1.0 - (np.abs(S) ** 2).sum(axis=-2)


def to_network(freqs, S, z0=50.0, name="sifem"):
    """scikit-rf Network from frequencies (Hz) and S (F, P, P). z0: scalar or (P,) or (F, P)."""
    import skrf
    freq = skrf.Frequency.from_f(np.asarray(freqs, float), unit="hz")
    return skrf.Network(frequency=freq, s=np.asarray(S, complex), z0=z0, name=name)


def write_touchstone(path, freqs, S, z0=50.0, comments=""):
    """Write a Touchstone file (.sNp, N = number of ports; the extension is added by scikit-rf).

    ``path`` without extension. ``z0`` is written as the reference impedance; for modal (waveguide)
    S-parameters say so in ``comments``, since Touchstone has no notion of a modal reference. Returns
    the file name written."""
    net = to_network(freqs, S, z0=z0, name=str(path).split("/")[-1])
    net.comments = comments
    P = np.asarray(S).shape[-1]
    stem = str(path)
    net.write_touchstone(filename=stem, skrf_comment=False, form="ri")
    return f"{stem}.s{P}p"


def read_touchstone(path):
    """(freqs Hz, S (F, P, P), z0 (F, P)) from a Touchstone file."""
    import skrf
    net = skrf.Network(str(path))
    return net.f, net.s, net.z0


def renormalize(S, z_from, z_to=50.0):
    """Change the reference impedance of power-wave S-parameters (real or complex z, per port).

    z_from, z_to : scalar, (P,) or (F, P). Uses scikit-rf's power-wave renormalisation."""
    import skrf
    S = np.asarray(S, complex)
    squeeze = S.ndim == 2
    S3 = S[None] if squeeze else S
    out = skrf.network.renormalize_s(S3, np.broadcast_to(z_from, S3.shape[:2]).astype(complex),
                                     np.broadcast_to(z_to, S3.shape[:2]).astype(complex),
                                     s_def="power")
    return out[0] if squeeze else out
