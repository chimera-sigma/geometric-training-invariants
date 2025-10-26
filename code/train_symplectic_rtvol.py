#!/usr/bin/env python3
# train_symplectic_rtvol.py — PATCHED: Phase-space probes + BN momentum + probe mode + DETERMINISTIC REPLAY
from __future__ import annotations

import os, sys, json, math, argparse, random, hashlib
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Sampler, Dataset
try:
    import torchvision
    from torchvision import transforms
except Exception as e:
    raise RuntimeError("torchvision is required for CIFAR-10 loader") from e
from torchvision import models as tv_models

# Optimizer (patched) — falls back to user module path if available
try:
    from symplectic_opt.optim import SymplecticLeapfrog
except Exception:
    from optim_patched import SymplecticLeapfrog  # local fallback

# ---------------- Deterministic Replay Infrastructure ----------------
class ProvidedBatchSampler(Sampler):
    """
    Yields a precomputed sequence of batches (list of lists of indices).
    Designed for exact replay, including reversed order.
    """
    def __init__(self, batch_seq: List[List[int]], drop_last: bool = False):
        self.batch_seq = [list(b) for b in batch_seq]
        self.drop_last = drop_last

    def __iter__(self):
        for b in self.batch_seq:
            if self.drop_last and len(b) == 0:
                continue
            yield b

    def __len__(self):
        return len(self.batch_seq)


class BatchTracer:
    """
    Records the exact sample indices used in each batch.
    """
    def __init__(self):
        self._seq = []

    def record(self, batch_indices):
        # batch_indices: 1D tensor/list of sample indices used for this minibatch
        if torch.is_tensor(batch_indices):
            batch_indices = batch_indices.cpu().tolist()
        self._seq.append(list(map(int, batch_indices)))

    @property
    def trace(self):
        return list(self._seq)

    def save(self, path: Path):
        path.write_text(json.dumps(self.trace, indent=0))


class WithIndex(Dataset):
    """Wrapper that returns (x, y, idx) instead of just (x, y)."""
    def __init__(self, base: Dataset):
        self.base = base
    
    def __len__(self):
        return len(self.base)
    
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, y, idx


def _seed_worker(worker_id):
    """Make DataLoader workers deterministic."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_deterministic_loader(dataset: Dataset, batch_size: int, workers: int, *,
                              batch_seq: Optional[List[List[int]]] = None,
                              shuffle: bool = True, drop_last: bool = True, 
                              pin_memory: bool = True, seed: int = 1,
                              with_indices: bool = False) -> DataLoader:
    """
    Build a deterministic DataLoader with optional exact batch replay.
    
    Args:
        dataset: The dataset to load from
        batch_size: Batch size (ignored if batch_seq is provided)
        workers: Number of workers
        batch_seq: If provided, use ProvidedBatchSampler with these exact batches
        shuffle: Whether to shuffle (ignored if batch_seq is provided)
        drop_last: Drop incomplete final batch
        pin_memory: Pin memory for faster GPU transfer
        seed: Random seed for shuffling
        with_indices: If True, wrap dataset to return (x, y, idx)
    """
    if with_indices and not isinstance(dataset, WithIndex):
        dataset = WithIndex(dataset)
    
    if batch_seq is not None:
        # Exact replay mode
        sampler = ProvidedBatchSampler(batch_seq, drop_last=drop_last)
        return DataLoader(dataset,
                         batch_sampler=sampler,
                         num_workers=workers,
                         pin_memory=pin_memory,
                         worker_init_fn=_seed_worker,
                         persistent_workers=(workers > 0))
    else:
        # Standard mode with deterministic shuffling
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(dataset,
                         batch_size=batch_size,
                         shuffle=shuffle,
                         drop_last=drop_last,
                         num_workers=workers,
                         pin_memory=pin_memory,
                         worker_init_fn=_seed_worker,
                         generator=g,
                         persistent_workers=(workers > 0))

# ---------------- Models ----------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10, add_bn: bool = False):
        super().__init__()
        C1, C2, C3 = 64, 128, 256
        self.conv1 = nn.Conv2d(3, C1, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(C1) if add_bn else nn.Identity()
        self.conv2 = nn.Conv2d(C1, C2, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(C2) if add_bn else nn.Identity()
        self.conv3 = nn.Conv2d(C2, C3, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(C3) if add_bn else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(C3*4*4, 256), nn.ReLU(inplace=True), nn.Linear(256, num_classes))
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        return self.head(x)

# ---------------- Utils ----------------
def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def jsonl_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    def write(obj: Dict[str, Any]):
        f.write(json.dumps(obj) + "\n"); f.flush()
    return write, f

def make_probe_loader(data_root: str, batch_size: int, workers: int, download: bool=False):
    # IMPORTANT: default download=False to avoid slow MD5 re-checks on Windows.
    tf = transforms.ToTensor()
    ds = torchvision.datasets.CIFAR10(root=data_root, train=True, download=download, transform=tf)
    g = torch.Generator(); g.manual_seed(0)  # fixed seed
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True, drop_last=False, generator=g)

def replace_bn_with_gn(model: nn.Module, groups: int = 32) -> None:
    def _convert(module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                dev = child.running_mean.device; dt = child.running_mean.dtype
                gn = nn.GroupNorm(groups, child.num_features, affine=child.affine).to(device=dev, dtype=dt)
                if child.affine:
                    with torch.no_grad():
                        gn.weight.copy_(child.weight.detach().to(device=dev, dtype=dt))
                        gn.bias.copy_(child.bias.detach().to(device=dev, dtype=dt))
                setattr(module, name, gn)
            else: _convert(child)
    _convert(model)

def is_bn(m): 
    return isinstance(m, torch.nn.modules.batchnorm._BatchNorm)

def has_bn_layers(model: nn.Module) -> bool:
    return any(is_bn(m) for m in model.modules())

def calibrate_bn(model: nn.Module, loader: DataLoader, device: torch.device, max_samples: int | None, channels_last: bool=False):
    if not has_bn_layers(model): return {"bn_calibrated": False, "samples": 0}
    if max_samples is not None and max_samples <= 0: return {"bn_calibrated": False, "samples": 0}
    saved_dropout = []
    for m in model.modules():
        if isinstance(m, nn.Dropout): saved_dropout.append((m, m.training)); m.eval()
    model.train(); seen = 0
    with torch.no_grad():
        for batch in loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            if channels_last: x = x.contiguous(memory_format=torch.channels_last)
            x = x.to(device, non_blocking=True)
            bs = x.size(0); take = bs if max_samples is None else min(bs, max_samples - seen)
            _ = model(x[:take]); seen += take
            if max_samples is not None and seen >= max_samples: break
    for m, flag in saved_dropout: m.train(flag)
    return {"bn_calibrated": True, "samples": seen}

def freeze_bn(model: nn.Module, mode: str):
    if mode == "none": return {"bn_freeze_mode": "none", "layers": 0}
    n = 0
    for m in model.modules():
        if is_bn(m):
            n += 1
            if mode in ("stats","both"): m.eval()
            if mode in ("affine","both"):
                if getattr(m, "affine", False):
                    if m.weight is not None: m.weight.requires_grad = False
                    if m.bias   is not None: m.bias.requires_grad   = False
    return {"bn_freeze_mode": mode, "layers": n}

def set_bn_momentum_all(model: nn.Module, torch_momentum: float) -> int:
    """Set PyTorch BN momentum (EMA batch weight) on all BN layers. Returns layers touched."""
    touched = 0
    for m in model.modules():
        if is_bn(m):
            m.momentum = float(torch_momentum)
            touched += 1
    return touched

@contextmanager
def probe_module_modes(model: nn.Module, bn_mode: str = "eval", freeze_dropout: bool = True):
    """
    Temporarily set BN and Dropout modes during probes.
    
    Args:
        model: The model to modify
        bn_mode: "eval" (frozen stats) or "train" (live batch stats)
        freeze_dropout: If True, force Dropout to eval regardless of bn_mode
    """
    saved = []
    try:
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) or isinstance(m, nn.Dropout):
                saved.append((m, m.training))
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.train(bn_mode == "train")
                elif isinstance(m, nn.Dropout) and freeze_dropout:
                    m.eval()
        yield
    finally:
        for m, was_train in saved:
            m.train(was_train)

def snapshot_bn_state(model: nn.Module):
    snaps = []
    for m in model.modules():
        if is_bn(m) and getattr(m, "track_running_stats", False):
            snaps.append((m.running_mean.detach().cpu().clone(), m.running_var.detach().cpu().clone()))
    return snaps

def bn_state_equal(a, b, atol: float = 1e-12) -> bool:
    if len(a) != len(b): return False
    for (rm1, rv1), (rm2, rv2) in zip(a, b):
        if not torch.allclose(rm1, rm2, atol=atol): return False
        if not torch.allclose(rv1, rv2, atol=atol): return False
    return True

@contextmanager
def bn_drift_sentry(model: nn.Module, mode: str = "warn", logger_fn=print, atol: float = 1e-12):
    before = snapshot_bn_state(model); yield; after = snapshot_bn_state(model)
    if not bn_state_equal(before, after, atol=atol):
        msg = "[BN-SENTRY] BN running stats changed while expected frozen."
        logger_fn(msg); 
        if mode == "enforce": raise RuntimeError(msg)

def bn_state_delta(model: nn.Module, cache: Dict[int, tuple]) -> float:
    delta = 0.0; i = 0
    with torch.no_grad():
        for m in model.modules():
            if is_bn(m):
                mu = m.running_mean.detach(); vr = m.running_var.detach()
                if i not in cache: cache[i] = (mu.clone(), vr.clone())
                om, ov = cache[i]
                delta += (mu - om).abs().sum().item() + (vr - ov).abs().sum().item()
                cache[i] = (mu.clone(), vr.clone()); i += 1
    return float(delta)

def bn_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    with torch.no_grad():
        for m in model.modules():
            if is_bn(m) and getattr(m, "track_running_stats", False):
                h.update(m.running_mean.detach().cpu().numpy().astype(np.float32).tobytes())
                h.update(m.running_var.detach().cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()

def snapshot_bn_state_dict(model: nn.Module) -> Dict[str, Any]:
    """Save BN state as JSON-serializable dict for trajectory analysis."""
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            out[name] = {
                "running_mean": (m.running_mean.detach().cpu().float().tolist()
                                if m.running_mean is not None else None),
                "running_var": (m.running_var.detach().cpu().float().tolist()
                               if m.running_var is not None else None)
            }
    return out

# --------- Probes: PHASE-SPACE round-trip & local volume ----------
def _flat_params(model: nn.Module) -> torch.Tensor:
    """Flatten all trainable parameters into a single vector."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad])

def _load_flat_params_(model: nn.Module, vec: torch.Tensor) -> None:
    """Load flattened parameter vector back into model."""
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            if not p.requires_grad: continue
            n = p.numel(); p.copy_(vec[i:i+n].view_as(p)); i += n

def _flat_mom(opt: Optimizer) -> torch.Tensor:
    """Flatten all momentum vectors from optimizer state into a single vector."""
    parts = []
    device_hint = None
    for g in opt.param_groups:
        for p in g["params"]:
            if device_hint is None:
                device_hint = p.device
            st = opt.state.get(p, {})
            if "mom" in st:
                parts.append(st["mom"].detach().reshape(-1))
            else:
                parts.append(torch.zeros_like(p).reshape(-1))
    return torch.cat(parts) if parts else torch.empty(0, device=device_hint if device_hint else torch.device('cpu'))

@torch.no_grad()
def _load_mom_(opt: Optimizer, vec: torch.Tensor) -> None:
    """Load flattened momentum vector back into optimizer state."""
    i = 0
    for g in opt.param_groups:
        for p in g["params"]:
            st = opt.state.setdefault(p, {})
            n = p.numel()
            if "mom" not in st:
                st["mom"] = torch.zeros_like(p)
            st["mom"].copy_(vec[i:i+n].view_as(p))
            i += n

def _flat_state(model: nn.Module, opt: Optimizer) -> torch.Tensor:
    """Flatten full phase-space state (θ, p) into a single vector."""
    return torch.cat([_flat_params(model), _flat_mom(opt)])

@torch.no_grad()
def _load_state_(model: nn.Module, opt: Optimizer, vec: torch.Tensor) -> None:
    """Load flattened phase-space state (θ, p) back into model and optimizer."""
    nθ = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _load_flat_params_(model, vec[:nθ])
    _load_mom_(opt, vec[nθ:])

def _save_states(model: nn.Module, opt: Optimizer) -> tuple:
    """Save model and optimizer states for restoration."""
    model_state = {k: v.clone() if torch.is_tensor(v) else v for k, v in model.state_dict().items()}
    opt_state = opt.state_dict()
    return model_state, opt_state

def _restore_states(model: nn.Module, opt: Optimizer, model_state: dict, opt_state: dict) -> None:
    """Restore model and optimizer states."""
    model.load_state_dict(model_state)
    opt.load_state_dict(opt_state)

def _probe_diagnostics(opt: Optimizer) -> Dict[str, Any]:
    """
    Check if reversible test mode is actually active.
    Returns flags indicating whether adaptive elements are disabled.
    """
    diag = {}
    if isinstance(opt, SymplecticLeapfrog):
        diag["probe_cap_enabled"] = bool(getattr(opt, "_cap_enabled", True))
        diag["probe_mass_updates"] = bool(getattr(opt, "_mass_update_enabled", True))
        gamma_vals = [float(g.get("gamma", 0.0)) for g in getattr(opt, "param_groups", [])]
        diag["probe_gamma_max"] = max(gamma_vals) if gamma_vals else 0.0
    return diag


def _ctx(opt: Optimizer):
    """Return a fresh reversible probe context or a no-op context."""
    return (opt.reversible_test_mode()
            if hasattr(opt, "reversible_test_mode") and callable(getattr(opt, "reversible_test_mode"))
            else nullcontext())

def round_trip_error_once(model: nn.Module, opt: Optimizer, x: torch.Tensor, y: torch.Tensor, K: int, *, 
                          bn_mode: str = "eval", freeze_dropout: bool = True) -> Dict[str, float]:
    """Forward-then-reverse round-trip test for a symplectic integrator."""
    if not isinstance(opt, SymplecticLeapfrog) or K <= 0:
        return {"round_trip_error": float('nan'), "round_trip_error_negdt": float('nan')}

    ms0, os0 = _save_states(model, opt)
    theta0 = _flat_params(model)

    with _ctx(opt):
        diag = _probe_diagnostics(opt)
        print(f"[RTEST] engaged: cap={diag.get('probe_cap_enabled', None)} "
              f"mass={diag.get('probe_mass_updates', None)} "
              f"gamma_max={diag.get('probe_gamma_max', None)} bn_mode={bn_mode}", flush=True)

        with probe_module_modes(model, bn_mode, freeze_dropout):
            for _ in range(K):
                def fwd():
                    if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
                    logits = model(x); loss = F.cross_entropy(logits, y); loss.backward(); return loss
                opt.step(fwd)

    msA, osA = _save_states(model, opt)
    if hasattr(opt, "flip_momenta"): opt.flip_momenta()
    if hasattr(opt, "step_reverse"):
        with _ctx(opt):
            with probe_module_modes(model, bn_mode, freeze_dropout):
                for _ in range(K):
                    def rev():
                        if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
                        logits = model(x); loss = F.cross_entropy(logits, y); loss.backward(); return loss
                    opt.step_reverse(rev)
    theta_rt_A = _flat_params(model)
    _restore_states(model, opt, msA, osA)

    msB, osB = _save_states(model, opt)
    if hasattr(opt, "flip_momenta"): opt.flip_momenta()
    old_dt = getattr(opt, "dt", None)
    if old_dt is not None: opt.dt = -abs(old_dt)
    with _ctx(opt):
        with probe_module_modes(model, bn_mode, freeze_dropout):
            for _ in range(K):
                def rev2():
                    if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
                    logits = model(x); loss = F.cross_entropy(logits, y); loss.backward(); return loss
                opt.step(rev2)
    if old_dt is not None: opt.dt = abs(old_dt)
    theta_rt_B = _flat_params(model)
    _restore_states(model, opt, msB, osB)

    _restore_states(model, opt, ms0, os0)

    denom = (torch.norm(theta0) + 1e-12)
    rt_reverse = float(torch.norm(theta_rt_A - theta0) / denom)
    rt_negdt  = float(torch.norm(theta_rt_B - theta0) / denom)

    out = {
        "round_trip_error": rt_reverse,
        "round_trip_error_negdt": rt_negdt,
    }
    out.update({f"rt_{k}": v for k, v in diag.items()})
    return out

def volume_probe_once(model: nn.Module, opt: Optimizer, x: torch.Tensor, y: torch.Tensor, q: int, eps: float, *,
                      bn_mode: str = "eval", freeze_dropout: bool = True) -> Dict[str, float]:
    """Local volume preservation probe in PHASE SPACE using paired (θ_i, p_i) basis."""
    if q <= 0:
        return {"volume_logdet_ratio": float('nan'), "symplectic_form_error": float('nan')}

    ms_base, os_base = _save_states(model, opt)
    state_base = _flat_state(model, opt)
    dim = int(state_base.numel())
    n_theta = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert dim == 2 * n_theta, f"Phase-space state expected size 2*n_theta, got dim={dim}, n_theta={n_theta}"

    def step_once():
        def closure():
            if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
            logits = model(x); loss = F.cross_entropy(logits, y); loss.backward(); return loss
        opt.step(closure)

    with _ctx(opt):
        diag = _probe_diagnostics(opt)
        print(f"[VTEST] engaged: cap={diag.get('probe_cap_enabled', None)} "
              f"mass={diag.get('probe_mass_updates', None)} "
              f"gamma_max={diag.get('probe_gamma_max', None)} bn_mode={bn_mode}", flush=True)
        
        with probe_module_modes(model, bn_mode, freeze_dropout):
            step_once()

    state_after = _flat_state(model, opt)

    q_eff = 2 * max(1, q // 2)
    if q_eff != q:
        print(f"[VTEST] adjusted q from {q} to {q_eff} for paired (θ,p) basis", flush=True)
    q = q_eff
    k = q // 2

    idx = torch.randperm(n_theta, device=state_base.device)[:k]
    V = torch.zeros(dim, 2 * k, device=state_base.device, dtype=state_base.dtype)
    for j, i in enumerate(idx):
        V[i, 2*j] = 1.0
        V[n_theta + i, 2*j + 1] = 1.0

    state_scale = torch.norm(state_base) / math.sqrt(state_base.numel())
    eps_eff = eps * max(1.0, state_scale.item())
    print(f"[VTEST] FD epsilon: base={eps:.3e}, scaled={eps_eff:.3e}", flush=True)

    Jv = torch.empty(dim, 2 * k, device=state_base.device, dtype=state_base.dtype)
    for c in range(2 * k):
        _restore_states(model, opt, ms_base, os_base)
        _load_state_(model, opt, state_base + eps_eff * V[:, c])

        with _ctx(opt):
            with probe_module_modes(model, bn_mode, freeze_dropout):
                step_once()

        state_c = _flat_state(model, opt)
        Jv[:, c] = (state_c - state_after) / eps_eff

    G = Jv.T @ Jv
    ridge = 1e-12
    try:
        LG = torch.linalg.cholesky(G + ridge * torch.eye(G.shape[0], device=G.device, dtype=G.dtype))
        logdetG = 2.0 * torch.sum(torch.log(torch.diag(LG)))
        log_vol_ratio = 0.5 * (logdetG - 0.0)
    except RuntimeError:
        log_vol_ratio = torch.tensor(float('nan'), device=G.device, dtype=G.dtype)

    I_k = torch.eye(k, device=state_base.device, dtype=state_base.dtype)
    Omega_sub = torch.zeros(2*k, 2*k, device=state_base.device, dtype=state_base.dtype)
    Omega_sub[:k, k:] = I_k
    Omega_sub[k:, :k] = -I_k

    J_sub = V.T @ Jv
    Delta_sub = J_sub.T @ Omega_sub @ J_sub - Omega_sub
    symp_err = float(torch.linalg.norm(Delta_sub, ord='fro') / (torch.linalg.norm(Omega_sub, ord='fro') + 1e-12))

    _restore_states(model, opt, ms_base, os_base)

    out = {
        "volume_logdet_ratio": float(log_vol_ratio.item()),
        "symplectic_form_error": symp_err,
    }
    out.update({f"vol_{k}": v for k, v in diag.items()})
    return out

# ------------- Training / Eval --------------
def train_one_epoch(model, opt, train_loader, device, scaler, args, log, state, batch_tracer=None) -> int:
    model.train()
    if state["bn_freeze_mode"] in ("stats","both"):
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()

    cap_hits = 0; bn_cache: Dict[int, tuple] = {}; iters_completed = 0
    for it, batch in enumerate(train_loader, 1):
        # Handle (x, y) or (x, y, idx) depending on WithIndex wrapper
        if isinstance(batch, (tuple, list)) and len(batch) == 3:
            x, y, idx = batch
            if batch_tracer is not None:
                batch_tracer.record(idx)
        else:
            x, y = batch
        
        iters_completed = it; state["global_step"] += 1
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if args.channels_last: x = x.contiguous(memory_format=torch.channels_last)

        if isinstance(opt, SymplecticLeapfrog):
            def closure():
                if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
                logits = model(x); loss = F.cross_entropy(logits, y); loss.backward(); return loss
            loss_tensor = opt.step(closure); loss_val = float(loss_tensor.item()) if loss_tensor is not None else 0.0
            if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
            logits_detached = model(x).detach()
        else:
            if hasattr(opt, "zero_grad"): opt.zero_grad(set_to_none=True)
            else: model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                logits = model(x); loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_val = float(loss.detach().item()); logits_detached = logits.detach()

        g2 = 0.0
        for p in model.parameters():
            if p.grad is not None: g2 += float((p.grad.detach()**2).sum().item())
        grad_norm_val = math.sqrt(g2) if g2 > 0 else 0.0

        with torch.no_grad():
            correct = int((logits_detached.argmax(1) == y).sum().item()); total = y.numel()

        rec = {"split":"train","iter":it,"loss":loss_val,"acc":float(correct/total),"grad_norm":float(grad_norm_val),
               "optimizer": args.optimizer, "dt": args.dt, "gamma": args.gamma, "mass_scale": args.mass_scale,
               "batch_size": args.batch_size, "bn_freeze_mode": state["bn_freeze_mode"]}

        if isinstance(opt, SymplecticLeapfrog):
            cap_trig = bool(getattr(opt, "cap_triggered", False))
            if cap_trig: cap_hits += 1
            if getattr(opt, "last_energy", None) is not None:
                rec.update({"energy_H": float(opt.last_energy), "energy_drift": float(getattr(opt, "last_energy_drift", 0.0) or 0.0),
                            "energy_ema": float(getattr(opt, "last_energy_ema", 0.0) or 0.0),
                            "delta_theta_l2": float(getattr(opt, "last_delta_theta_l2", 0.0) or 0.0),
                            "delta_theta_mean_abs": float(getattr(opt, "last_delta_theta_mean_abs", 0.0) or 0.0),
                            "cap_triggered": cap_trig, "cap_hits_so_far": int(cap_hits)})

        rec["bn_state_delta"] = bn_state_delta(model, bn_cache); log(rec)
    return iters_completed

def evaluate(model, loader, device) -> Dict[str, float]:
    model.eval(); tot, cor, loss_sum = 0, 0, 0.0
    with torch.inference_mode():
        for batch in loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            y = batch[1] if isinstance(batch, (tuple, list)) and len(batch) >= 2 else None
            if y is None: continue
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x); loss_sum += float(F.cross_entropy(logits, y).item())
            cor += int((logits.argmax(1) == y).sum().item()); tot += y.numel()
    return {"loss": loss_sum / max(1, len(loader)), "acc": (cor / tot) if tot else 0.0}

# ------------- Main --------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", type=str, default="leapfrog", choices=["leapfrog","adamw"])
    ap.add_argument("--dt", type=float, default=0.0025)
    ap.add_argument("--gamma", type=float, default=1e-3)
    ap.add_argument("--mass-mode", type=str, default="layerwise", choices=["layerwise","diag","fixed"])
    ap.add_argument("--mass-scale", type=float, default=float(os.getenv("SYMPOPT_MASS_SCALE","1.0")))
    ap.add_argument("--mass-warmup", type=int, default=100)
    ap.add_argument("--cap-multiplier", type=float, default=50.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr-adamw", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--arch", type=str, required=True, choices=["simplecnn","resnet18","resnet50"])
    ap.add_argument("--norm", type=str, default="bn", choices=["bn","gn"])
    ap.add_argument("--gn-groups", type=int, default=32)
    ap.add_argument("--add-bn", action="store_true")
    ap.add_argument("--bn-calibrate", type=int, default=0)
    ap.add_argument("--bn-calib-aug", action="store_true")
    ap.add_argument("--bn-freeze", type=str, default="none", choices=["none","stats","affine","both"])
    ap.add_argument("--bn-sentry", type=str, default="warn", choices=["warn","enforce"])
    # BN momentum overrides:
    ap.add_argument("--bn-momentum", type=float, default=None,
                    help="PyTorch BN 'momentum' (batch weight in EMA). Higher = faster running stats. "
                         "PyTorch update: running = (1 - m)*running + m*batch.")
    ap.add_argument("--bn-momentum-decay", type=float, default=None,
                    help="EMA decay ∈ [0,1] (higher = slower stats). Converted to PyTorch momentum via torch_momentum = 1 - decay.")
    # Probes
    ap.add_argument("--rt-check", type=int, default=0, help="K steps forward/backward; 0=off.")
    ap.add_argument("--vol-probe", type=int, default=0, help="q tangent vectors; 0=off.")
    ap.add_argument("--vol-eps", type=float, default=1e-3, help="FD epsilon for volume probe.")
    ap.add_argument("--probe-bn-mode", type=str, default="eval", choices=["eval","train","auto"],
                    help="BN mode during probes: 'eval' uses frozen stats (default, for acceptance), "
                         "'train' uses live BN (for dose-response), 'auto' uses eval for GN/BN-freeze and train for BN(train).")
    # Replay infrastructure
    ap.add_argument("--log-batches", action="store_true",
                    help="Record minibatch index lists to batch_trace.json for deterministic replay")
    ap.add_argument("--batch-trace-json", type=str, default="",
                    help="Path to JSON file with list[list[int]] of batches to replay")
    # Data & I/O
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-drop-last", action="store_true")
    ap.add_argument("--out", type=str, default="outputs/run")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Build model
    arch = args.arch.lower()
    if arch == "simplecnn":
        model = SimpleCNN(add_bn=args.add_bn); norm_used = "bn" if args.add_bn else "none"
    elif arch == "resnet18":
        model = tv_models.resnet18(weights=None)
        if args.norm == "gn":
            replace_bn_with_gn(model, groups=args.gn_groups); norm_used = f"gn{args.gn_groups}"
        else: norm_used = "bn"
        model.fc = nn.Linear(model.fc.in_features, 10)
    elif arch == "resnet50":
        model = tv_models.resnet50(weights=None)
        if args.norm == "gn":
            replace_bn_with_gn(model, groups=args.gn_groups); norm_used = f"gn{args.gn_groups}"
        else: norm_used = "bn"
        model.fc = nn.Linear(model.fc.in_features, 10)
    else:
        raise ValueError(f"Unknown --arch {arch}")

    model = model.to(device)
    if args.channels_last: model = model.to(memory_format=torch.channels_last)

    # ----- BN momentum override (do this BEFORE any BN calibration) -----
    bn_momentum_effective = None
    if has_bn_layers(model):
        if args.bn_momentum is not None:
            bn_momentum_effective = float(args.bn_momentum)
        elif args.bn_momentum_decay is not None:
            bn_momentum_effective = float(max(0.0, min(1.0, 1.0 - args.bn_momentum_decay)))
        if bn_momentum_effective is not None:
            nset = set_bn_momentum_all(model, bn_momentum_effective)
            print(f"[BN] Overriding BN momentum on {nset} layers "
                  f"(PyTorch momentum = {bn_momentum_effective:.4f})", flush=True)

    # ----- Resolve probe BN mode -----
    probe_bn_mode = args.probe_bn_mode
    if probe_bn_mode == "auto":
        is_stationary = (args.norm == "gn") or (args.bn_freeze in ("stats","both"))
        probe_bn_mode = "eval" if is_stationary else "train"
        print(f"[PROBE] Auto-resolved BN mode to '{probe_bn_mode}' (stationary={is_stationary})", flush=True)
    else:
        print(f"[PROBE] Using explicit BN mode: '{probe_bn_mode}'", flush=True)

    print(f"[RUN] arch={args.arch} norm={norm_used} add_bn={args.add_bn} opt={args.optimizer} "
          f"dt={args.dt} gamma={args.gamma} M={args.mass_scale} cap={args.cap_multiplier} | "
          f"batch={args.batch_size} epochs={args.epochs} seed={args.seed}", flush=True)

    # ----- Build datasets -----
    tf_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    tf_test = transforms.Compose([transforms.ToTensor()])
    train_set = torchvision.datasets.CIFAR10(root=args.data, train=True, download=args.download, transform=tf_train)
    test_set = torchvision.datasets.CIFAR10(root=args.data, train=False, download=args.download, transform=tf_test)

    # ----- Replay infrastructure -----
    batch_tracer = BatchTracer() if args.log_batches else None
    batch_seq = None
    if args.batch_trace_json:
        print(f"[REPLAY] Loading batch trace from {args.batch_trace_json}", flush=True)
        batch_seq = json.loads(Path(args.batch_trace_json).read_text())
        print(f"[REPLAY] Loaded {len(batch_seq)} batches", flush=True)

    # ----- Build loaders -----
    train_loader = make_deterministic_loader(
        train_set,
        batch_size=args.batch_size,
        workers=args.workers,
        batch_seq=batch_seq,
        shuffle=(batch_seq is None),
        drop_last=not args.no_drop_last,
        pin_memory=True,
        seed=args.seed,
        with_indices=(batch_tracer is not None)
    )
    
    test_loader = make_deterministic_loader(
        test_set,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        seed=args.seed,
        with_indices=False
    )

    # Probe loader
    probe_loader = make_probe_loader(args.data, batch_size=min(32, args.batch_size), workers=0, download=False)
    x_probe, y_probe = next(iter(probe_loader))
    x_probe = x_probe.to(device, non_blocking=True); y_probe = y_probe.to(device, non_blocking=True)
    if args.channels_last: x_probe = x_probe.contiguous(memory_format=torch.channels_last)

    # BN calibration & freeze
    bn_calib_info = {"bn_calibrated": False, "samples": 0}; bn_calib_loader_kind="none"
    if args.bn_calibrate > 0 and has_bn_layers(model):
        calib_loader = train_loader if args.bn_calib_aug else make_probe_loader(args.data, args.batch_size, args.workers, download=False)
        bn_calib_loader_kind = "trainaug" if args.bn_calib_aug else "noaug"
        print(f"[BN-CALIB] Starting calibration: samples≤{args.bn_calibrate} ({bn_calib_loader_kind})", flush=True)
        bn_calib_info = calibrate_bn(model, calib_loader, device, max_samples=args.bn_calibrate, channels_last=args.channels_last)
        print(f"[BN-CALIB] Done: samples={bn_calib_info['samples']}", flush=True)

    bn_freeze_info = freeze_bn(model, args.bn_freeze)
    if bn_freeze_info["layers"] > 0:
        print(f"[BN-FREEZE] Mode={args.bn_freeze}, layers={bn_freeze_info['layers']}", flush=True)

    # Optimizer
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer.lower() == "leapfrog":
        opt = SymplecticLeapfrog(trainable, dt=args.dt, mass_mode=args.mass_mode, mass_scale=args.mass_scale,
                                 gamma=args.gamma, energy_cap_multiplier=args.cap_multiplier, ema_beta=0.99,
                                 mass_warmup=args.mass_warmup, eps=1e-7)
        import inspect
        print(f"[DBG] trainer: {__file__}", flush=True)
        print(f"[DBG] leapfrog from: {inspect.getsourcefile(type(opt))}", flush=True)
        print(f"[DBG] has reversible_test_mode: {hasattr(opt, 'reversible_test_mode')}", flush=True)
    elif args.optimizer.lower() == "adamw":
        opt = torch.optim.AdamW(trainable, lr=args.lr_adamw, weight_decay=args.weight_decay)
    else:
        raise ValueError("Unknown optimizer")

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp and args.optimizer.lower() == "adamw"))

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    log_fn, log_file = jsonl_logger(out_dir / f"metrics_{args.optimizer}_seed{args.seed}.jsonl")
    state = {"global_step": 0, "bn_freeze_mode": args.bn_freeze}

    steps_completed = 0
    if args.bn_freeze in ("stats","both"):
        with bn_drift_sentry(model, mode=args.bn_sentry, logger_fn=lambda s: print(s, flush=True)):
            for ep in range(args.epochs):
                it_done = train_one_epoch(model, opt, train_loader, device, scaler, args, log_fn, state, batch_tracer)
                steps_completed += int(it_done)
                eval_rec = evaluate(model, test_loader, device)
                
                probe_metrics = {}
                if args.rt_check > 0:
                    rt_result = round_trip_error_once(model, opt, x_probe, y_probe, args.rt_check,
                                                     bn_mode=probe_bn_mode, freeze_dropout=True)
                    probe_metrics.update(rt_result)
                if args.vol_probe > 0:
                    vol_result = volume_probe_once(model, opt, x_probe, y_probe, args.vol_probe, args.vol_eps,
                                                   bn_mode=probe_bn_mode, freeze_dropout=True)
                    probe_metrics.update(vol_result)
                
                log_fn({"split":"test","epoch": ep, **eval_rec, **probe_metrics})
    else:
        for ep in range(args.epochs):
            it_done = train_one_epoch(model, opt, train_loader, device, scaler, args, log_fn, state, batch_tracer)
            steps_completed += int(it_done)
            eval_rec = evaluate(model, test_loader, device)
            
            probe_metrics = {}
            if args.rt_check > 0:
                rt_result = round_trip_error_once(model, opt, x_probe, y_probe, args.rt_check,
                                                 bn_mode=probe_bn_mode, freeze_dropout=True)
                probe_metrics.update(rt_result)
            if args.vol_probe > 0:
                vol_result = volume_probe_once(model, opt, x_probe, y_probe, args.vol_probe, args.vol_eps,
                                               bn_mode=probe_bn_mode, freeze_dropout=True)
                probe_metrics.update(vol_result)
            
            log_fn({"split":"test","epoch": ep, **eval_rec, **probe_metrics})

    # Save batch trace if logging
    if batch_tracer is not None:
        trace_path = out_dir / "batch_trace.json"
        batch_tracer.save(trace_path)
        print(f"[REPLAY] Saved batch trace to {trace_path} ({len(batch_tracer.trace)} batches)", flush=True)

    expected_steps = len(train_loader) * args.epochs
    stubby = steps_completed < int(0.95 * expected_steps)
    if norm_used.startswith("gn"): norm_type, norm_groups = "gn", args.gn_groups
    elif norm_used == "bn":       norm_type, norm_groups = "bn", None
    else:                         norm_type, norm_groups = "none", None
    manifest = {
        "optimizer": args.optimizer, "dt": args.dt, "gamma": args.gamma, "mass_scale": args.mass_scale,
        "cap_multiplier": args.cap_multiplier, "epochs": args.epochs, "batch_size": args.batch_size, "amp": args.amp,
        "channels_last": args.channels_last, "grad_accum": args.grad_accum, "arch": args.arch, "norm": norm_type,
        "add_bn": bool(args.add_bn), "bn_calibrate": int(args.bn_calibrate),
        "bn_calibrated": bool(bn_calib_info.get("bn_calibrated", False)),
        "bn_calib_samples": int(bn_calib_info.get("samples", 0)),
        "bn_calib_loader": bn_calib_loader_kind,
        "bn_calib_shuffle": (bn_calib_loader_kind == "trainaug"), "bn_freeze": args.bn_freeze,
        "bn_freeze_layers": int(bn_freeze_info.get("layers", 0)), "bn_sentry": args.bn_sentry,
        "seed": args.seed, "num_params": count_params(model),
        "metrics_file": f"metrics_{args.optimizer}_seed{args.seed}.jsonl",
        "expected_steps": expected_steps, "steps_completed": steps_completed, "stubby": stubby,
        "rt_check": int(args.rt_check),
        "vol_probe": int(args.vol_probe),
        "vol_eps": float(args.vol_eps),
        "probe_bn_mode": probe_bn_mode,
        "log_batches": bool(args.log_batches),
        "batch_trace_used": bool(batch_seq is not None),
        "loader_generator_seed": args.seed,
    }
    manifest["bn_momentum"] = bn_momentum_effective
    manifest["bn_momentum_arg"] = args.bn_momentum
    manifest["bn_momentum_decay_arg"] = args.bn_momentum_decay

    if norm_groups is not None: manifest["gn_groups"] = norm_groups
    manifest["bn_digest"] = bn_digest(model) if has_bn_layers(model) else ""

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    log_file.close()

if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()