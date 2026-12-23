import math

import torch


def softsign_surrogate(delta, advantages, c):
    s = 1.0 + c * torch.abs(delta)
    surrogate = advantages * delta / s
    grad = advantages / (s * s)
    hess = -2.0 * advantages * c * torch.sign(delta) / (s * s * s)
    return surrogate, grad, hess


def arctan_surrogate(delta, advantages, c):
    k = (math.pi / 2.0) * c          # matches slope A at 0 and saturation A/c
    z = k * delta
    denom = 1.0 + z * z
    surrogate = advantages * torch.atan(z) / k
    grad = advantages / denom
    hess = -2.0 * advantages * k * z / (denom * denom)
    return surrogate, grad, hess


def _softsign_response(delta, c):
    s = 1.0 + c * torch.abs(delta)
    return 1.0 / (s * s)


def _arctan_response(delta, c):
    z = (math.pi / 2.0) * c * delta
    return 1.0 / (1.0 + z * z)


ALT_SURROGATES = {
    "softsign": softsign_surrogate,
    "arctan": arctan_surrogate,
}

# gradient survival fraction  (dl/dD) / A  as a function of (delta, c)
ALT_GATE_RESPONSE = {
    "softsign": _softsign_response,
    "arctan": _arctan_response,
}