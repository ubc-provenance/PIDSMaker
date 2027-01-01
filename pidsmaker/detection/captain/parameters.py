"""The parameters learned by CAPTAIN, and their update after each epoch."""

import re

import numpy as np

from .stream import FILE, NETFLOW

NUM_THRESHOLDS = 8  # of the subject then of the object, each for the tags TAG_NAMES
TAG_NAMES = ("code_integrity", "environment", "integrity", "confidentiality")
DEFAULT_THRESHOLD = 0.5
DEFAULT_THRESHOLDS = (DEFAULT_THRESHOLD,) * NUM_THRESHOLDS

# Files whose content is confidential
SECRET_FILES = re.compile(
    r"(.*passwd)|(.*/var/log/.*)|(.*shadow)|(.*\.(pdf|doc|docx|xml|xlsx|cpp|rtf|xlsm))"
)


def default_tags(kind, name):
    """(integrity, confidentiality) of a new object: addresses are untrusted, secrets private."""
    if kind == NETFLOW:
        return 0.0, 1.0
    if kind == FILE and name and SECRET_FILES.match(name):
        return 1.0, 0.0
    return 1.0, 1.0


class Gradients:
    """Gradients of the loss of an epoch, the sum over its alarms of (1 - (tag - threshold))^2."""

    def __init__(self):
        self.nodes = {}  # {node position: [gradients w.r.t. its initial integrity]}
        self.lam = {}  # {event key: gradient}
        self.tau = {}  # {event key: [gradient of each threshold]}
        self.loss = 0.0
        self.num_alarms = 0


class Parameters:
    """`alpha`: {(kind, name): initial integrity}, `lam`: {event key: share of the tag kept},
    `tau`: {event key: thresholds}. Those that are absent have their default value."""

    def __init__(self, alpha=None, lam=None, tau=None):
        self.alpha = alpha or {}
        self.lam = lam or {}
        self.tau = tau or {}

    def initial_tags(self, kind, name):
        alpha = self.alpha.get((kind, name))
        # As in the original, a file whose integrity was learned is not confidential anymore
        return default_tags(kind, name) if alpha is None else (alpha, 1.0)

    def update(self, gradients, stream, lr, alpha_reg, gamma_reg, tau_reg):
        """A step of gradient descent, then one towards the default values (L2 regularization).
        Returns the total loss."""
        loss = gradients.loss
        if gradients.lam:  # Original: without gradient, `lam` is not regularized either
            loss += self._update_lam(gradients, stream.keys, lr, gamma_reg)
        loss += self._update_alpha(gradients, stream, lr, alpha_reg)
        loss += self._update_tau(gradients, stream.keys, lr, tau_reg)
        return loss

    def _update_lam(self, gradients, keys, lr, reg):
        lam, loss = self.lam, 0.0
        for key_id, gradient in gradients.lam.items():
            key = keys[key_id]
            lam[key] = _clip(lam.get(key, 0) - lr * gradient)
        for key in list(lam):
            value = lam[key] - lr * reg * lam[key]
            loss += reg * value * value
            lam[key] = _clip(value)
            if lam[key] <= 1e-6:
                del lam[key]
        return loss

    def _update_alpha(self, gradients, stream, lr, reg):
        alpha, loss = self.alpha, 0.0
        by_name = {}
        for node, values in gradients.nodes.items():
            kind = stream.node_kind[node]
            if kind in (FILE, NETFLOW):  # processes start with the tags of their parent
                by_name.setdefault((kind, stream.node_name[node]), []).extend(values)
        for key, values in by_name.items():
            value = alpha[key] if key in alpha else default_tags(*key)[0]
            alpha[key] = _clip(value - lr * sum(values))
        for key in list(alpha):
            default = default_tags(*key)[0]
            alpha[key] = _clip(alpha[key] - lr * reg * (alpha[key] - default))
            loss += reg * (alpha[key] - default) * (alpha[key] - default)
            if abs(alpha[key] - default) <= 1e-6:
                del alpha[key]
        return loss

    def _update_tau(self, gradients, keys, lr, reg):
        tau, loss = self.tau, 0.0
        for key_id, values in gradients.tau.items():
            key = keys[key_id]
            thresholds = tau.get(key, DEFAULT_THRESHOLDS)
            tau[key] = [max(0, t - lr * g) for t, g in zip(thresholds, values)]
        for key in list(tau):
            tau[key] = [
                min(t + lr * reg * (DEFAULT_THRESHOLD - t), DEFAULT_THRESHOLD) for t in tau[key]
            ]
            loss += reg * float(np.linalg.norm(np.array(tau[key]) - DEFAULT_THRESHOLD))
            if np.allclose(tau[key], DEFAULT_THRESHOLD):
                del tau[key]
        return loss


def _clip(value):
    return min(max(value, 0.0), 1.0)
