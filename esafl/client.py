"""
Local training on a CV (Section III-B, Eq. (4); Section IV-C, Eqs. (17)-(18)).

Baselines (FedAvg / FedCS) use plain local SGD, Eq. (4):
    w_k <- w_k - eta * grad f(w_k)

ESAFL uses the regularised local loss, Eq. (17):
    P_k(w) = (1/|D_k|) sum_j f(w, x_kj, y_kj) + xi * r(w)
with the update rule of Eq. (18):
    w_k^{t+1} = w_k^t - eta_t * ( grad f(w_k^t) + xi * grad r(w^t) )

Note that Eq. (18) evaluates grad r at w^t (the GLOBAL model the CV received),
not at the local iterate w_k^t. We follow that literally by default; the
switch REG_GRAD_AT=local in config.env evaluates it at the local iterate instead.

r(w) is "a deterministic penalty function [29]". Ref. [29] is Zhang (2010),
"Nearly unbiased variable selection under minimax concave penalty", i.e. the
MCP penalty. MCP (per scalar weight w, with parameters mu>0, gamma>1):

    r(w) = mu*|w| - w^2 / (2*gamma)     if |w| <= gamma*mu
         = gamma * mu^2 / 2              otherwise

    r'(w) = sign(w) * (mu - |w|/gamma)  if |w| <= gamma*mu
          = 0                           otherwise

mu and gamma are not given in the paper -> ASSUMPTIONS in config.env.
"""

import copy

import torch
import torch.nn.functional as F


def mcp_grad(w: torch.Tensor, mu: float, gamma: float) -> torch.Tensor:
    """Element-wise (sub)gradient of the MCP penalty (see module docstring)."""
    inside = w.abs() <= gamma * mu
    return torch.where(inside, torch.sign(w) * (mu - w.abs() / gamma), torch.zeros_like(w))


def regulariser_grad(w: torch.Tensor, cfg) -> torch.Tensor:
    """grad r(w) for the penalty selected by cfg.REG_TYPE."""
    if cfg.REG_TYPE == "mcp":
        return mcp_grad(w, cfg.MCP_MU, cfg.MCP_GAMMA)
    if cfg.REG_TYPE == "l2":                 # r(w) = 0.5*||w||^2  -> grad = w
        return w
    raise ValueError(f"Unknown REG_TYPE '{cfg.REG_TYPE}'")


def local_train(model: torch.nn.Module, start_state: dict, X: torch.Tensor,
                Y: torch.Tensor, lr: float, cfg, use_regulariser: bool,
                gen: torch.Generator) -> dict:
    """Run local SGD on one CV and return its new parameters (a state_dict).

    Args:
      model           : a model object used as a scratch buffer (re-loaded here)
      start_state     : the global model this CV last received (w^t / w^{s_k(t)})
      X, Y            : this CV's local dataset D_k
      lr              : learning rate eta_t for this round
      use_regulariser : True for ESAFL (Eq. 18), False for FedAvg/FedCS (Eq. 4)
      gen             : torch RNG for reproducible mini-batch shuffling
    """
    model.load_state_dict(start_state)
    model.train()
    device = next(model.parameters()).device

    # Pre-compute xi * grad r(w^t) once, at the received global model (Eq. 18).
    reg_fixed = None
    if use_regulariser and cfg.XI > 0 and cfg.REG_GRAD_AT == "global":
        reg_fixed = [cfg.XI * regulariser_grad(p.detach().clone(), cfg)
                     for p in model.parameters()]

    n = len(Y)
    for _ in range(cfg.LOCAL_EPOCHS):                       # E local epochs
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, cfg.BATCH_SIZE):
            b = order[start:start + cfg.BATCH_SIZE]
            xb, yb = X[b].to(device), Y[b].to(device)

            model.zero_grad()
            loss = F.cross_entropy(model(xb), yb)           # f(w, x, y)
            loss.backward()

            with torch.no_grad():
                for i, p in enumerate(model.parameters()):
                    g = p.grad
                    if use_regulariser and cfg.XI > 0:
                        if reg_fixed is not None:            # grad r at w^t
                            g = g + reg_fixed[i]
                        else:                                # grad r at w_k
                            g = g + cfg.XI * regulariser_grad(p, cfg)
                    p -= lr * g                              # SGD step

    return copy.deepcopy(model.state_dict())


@torch.no_grad()
def evaluate(model: torch.nn.Module, state: dict, X: torch.Tensor, Y: torch.Tensor,
             batch_size: int = 1000):
    """Return (average cross-entropy loss, accuracy) of `state` on (X, Y)."""
    model.load_state_dict(state)
    model.eval()
    device = next(model.parameters()).device
    total_loss, correct = 0.0, 0
    for s in range(0, len(Y), batch_size):
        xb, yb = X[s:s + batch_size].to(device), Y[s:s + batch_size].to(device)
        out = model(xb)
        total_loss += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return total_loss / len(Y), correct / len(Y)
