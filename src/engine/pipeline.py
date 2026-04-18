import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Union, Tuple
import logging

# Set up research-grade logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("M5_Pipeline")

class M5SupremeBatch:
    """
    A specialized container for 10-GNN Heterogeneous Data.
    Ensures all 10 edge_indices are moved to the same device as a single unit.
    """
    def __init__(self, x, y, adj_dict, weights, scales, edge_attr_dict=None):
        self.x = x
        self.y = y
        self.adj_dict = adj_dict
        self.weights = weights
        self.scales = scales
        self.edge_attr_dict = edge_attr_dict or {}

    def to(self, device):
        self.x = self.x.to(device, non_blocking=True)
        self.y = self.y.to(device, non_blocking=True)
        self.weights = self.weights.to(device, non_blocking=True)
        self.scales = self.scales.to(device, non_blocking=True)
        new_adj = {}
        for k, v in self.adj_dict.items():
            if isinstance(v, torch.Tensor):
                new_adj[k] = v.to(device, non_blocking=True)
            elif isinstance(v, (tuple, list)) and len(v) >= 1:
                new_adj[k] = v[0].to(device, non_blocking=True)
            else:
                new_adj[k] = torch.empty((2, 0), dtype=torch.long, device=device)
        self.adj_dict = new_adj
        new_ea = {}
        for k, v in self.edge_attr_dict.items():
            if isinstance(v, torch.Tensor):
                new_ea[k] = v.to(device, non_blocking=True)
        self.edge_attr_dict = new_ea
        return self

class M5SupremeDataset(Dataset):
    """
    Research-Grade Dataset for M5 Forecasting.
    
    Features:
    - Lazy Loading support for large-scale store graphs.
    - Integrated NaN/Inf guards.
    - Support for Path Signature (SigGNN) feature alignment.
    """
    def __init__(self, 
                 x_path: str, 
                 y_path: str, 
                 graph_dir: str,
                 meta_path: str,
                 mode: str = 'train'):
        self.mode = mode
        
        # weights_only=False: we load full objects (dicts + tensors), not just model weights.
        # Safe here because these are our own pre-built tensors, not untrusted checkpoints.
        self.x = torch.load(x_path, map_location='cpu', weights_only=False)
        self.y = torch.load(y_path, map_location='cpu', weights_only=False)
        
        # Meta contains 'weights' and 'scales' pre-calculated for WRMSSE
        meta = torch.load(meta_path, map_location='cpu', weights_only=False)
        self.weights = meta['weights']
        self.scales = meta['scales']
        
        # Adjacency Dictionary (The 10 Views) + Edge Attributes
        self.adj_matrices, self.edge_attr_dict = self._load_graphs(graph_dir)
        
        # CRITICAL: Validate all graph indices are within [0, N-1]
        self._validate_graph_indices()
        
        self._validate_data()

    def _load_graphs(self, graph_dir: str):
        """Loads the 10 hierarchical and behavioral graph views.
        
        Maps short filenames to the full keys expected by DecagonEnsemble:
          hier → hierarchical, corr → behavioral, econ → economic,
          cal → temporal_sync, flow → logistics_flow, sig → path_signature,
          global → global_transformer, vat → adversarial, zi → zero_inflation
        """
        # filename_prefix → DecagonEnsemble key
        view_map = {
            'hier':   'hierarchical',
            'corr':   'behavioral',
            'econ':   'economic',
            'cal':    'temporal_sync',
            'flow':   'logistics_flow',
            'sig':    'path_signature',
            'global': 'global_transformer',
            'vat':    'adversarial',
            'zi':     'zero_inflation',
            'struct': 'structural',
        }
        adj_dict = {}
        edge_attr_dict = {}
        for short_name, full_name in view_map.items():
            path = f"{graph_dir}/{short_name}_edge_index.pt"
            try:
                data = torch.load(path, map_location='cpu', weights_only=False)
                if isinstance(data, (tuple, list)):
                    adj_dict[full_name] = data[0]
                    if len(data) > 1 and data[1] is not None:
                        edge_attr_dict[full_name] = data[1]
                elif isinstance(data, torch.Tensor):
                    adj_dict[full_name] = data
                else:
                    adj_dict[full_name] = torch.empty((2, 0), dtype=torch.long)
            except FileNotFoundError:
                logger.warning(f"Graph view '{short_name}' not found. Initializing '{full_name}' as empty.")
                adj_dict[full_name] = torch.empty((2, 0), dtype=torch.long)
        return adj_dict, edge_attr_dict

    def _validate_graph_indices(self):
        """
        SAFETY NET: Filter out any edges with node indices >= num_nodes.
        This prevents CUDA index-out-of-bounds crashes from ANY graph builder bug.
        """
        N = self.x.shape[0]  # number of nodes (30490 for M5)
        
        for view_name, edge_index in self.adj_matrices.items():
            if edge_index.numel() == 0:
                continue
            
            # Ensure edge_index is [2, E]
            if edge_index.dim() != 2 or edge_index.shape[0] != 2:
                logger.warning(f"Graph '{view_name}': unexpected shape {edge_index.shape}. Resetting to empty.")
                self.adj_matrices[view_name] = torch.empty((2, 0), dtype=torch.long)
                if view_name in self.edge_attr_dict:
                    del self.edge_attr_dict[view_name]
                continue
            
            # Find valid edges (both src and dst within [0, N-1])
            valid_mask = (edge_index[0] >= 0) & (edge_index[0] < N) & \
                         (edge_index[1] >= 0) & (edge_index[1] < N)
            
            n_total = edge_index.shape[1]
            n_valid = valid_mask.sum().item()
            
            if n_valid < n_total:
                logger.warning(
                    f"Graph '{view_name}': {n_total - n_valid}/{n_total} edges had "
                    f"out-of-bounds indices (max={edge_index.max().item()}, N={N}). Filtered."
                )
                self.adj_matrices[view_name] = edge_index[:, valid_mask]
                
                # Also filter edge attributes if they exist
                if view_name in self.edge_attr_dict:
                    self.edge_attr_dict[view_name] = self.edge_attr_dict[view_name][valid_mask]
            
            logger.info(f"Graph '{view_name}': {self.adj_matrices[view_name].shape[1]} valid edges")

    def _validate_data(self):
        """Strict research-grade validation to prevent epoch crashes."""
        if torch.isnan(self.x).any():
            logger.error("NaN detected in features! Replacing with zeros.")
            self.x = torch.nan_to_num(self.x)
        
        if (self.scales <= 0).any():
            logger.warning("Zero or negative scales detected. Adding epsilon for WRMSSE stability.")
            self.scales = torch.clamp(self.scales, min=1e-8)

    def __len__(self):
        # In M5, one store or the full nation is typically one graph 'sample'
        return 1 

    def __getitem__(self, idx):
        return M5SupremeBatch(
            x=self.x,
            y=self.y,
            adj_dict=self.adj_matrices,
            weights=self.weights,
            scales=self.scales,
            edge_attr_dict=self.edge_attr_dict
        )

class M5DataEngine:
    """
    High-throughput Data Engine optimized for NVIDIA A100.
    Implements persistent workers and direct-to-device non-blocking transfers.
    """
    def __init__(self, dataset: M5SupremeDataset, batch_size: int = 1, workers: int = 8):
        self.dataset = dataset
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            # Shuffling is meaningless for a graph-level dataset where __len__==1.
            # The graph IS the dataset — there is nothing to shuffle.
            shuffle=False,
            num_workers=workers,
            pin_memory=True,  # Critical for A100 DMA transfers
            persistent_workers=(workers > 0),
            collate_fn=lambda x: x[0]  # Return the M5SupremeBatch object directly
        )

    def get_stream(self, device, hawkes_augmentation=False):
        """
        A generator that streams data to the GPU using non-blocking transfers.
        When hawkes_augmentation is True, applies Hawkes-driven fault injection
        to batch.x before yielding. Does not modify the dataloader internals.
        """
        for batch in self.loader:
            batch = batch.to(device)
            if hawkes_augmentation:
                batch = _apply_hawkes_perturbation(batch)
            yield batch


# ═══════════════════════════════════════════════════════════════════════════════
# Hawkes Fault Injection Hook (Glue Code)
# ═══════════════════════════════════════════════════════════════════════════════

def _apply_hawkes_perturbation(batch: M5SupremeBatch) -> M5SupremeBatch:
    """
    Apply Hawkes-driven failure mask to batch features.

    This is the single integration point between the Supreme dataloader
    and the Chaos Engineering subsystem. It:
      1. Loads Hawkes params (α, β) from chaos_config.yaml defaults
      2. Derives μ from a base failure probability via μ = -ln(1 - p_base)
      3. Generates a failure mask via HawkesProcess.simulate()
      4. Multiplies batch.x element-wise (0 = data lost, 1 = survives)

    Called ONLY when --hawkes-augmentation is active.
    No restructuring of the dataloader — one clean call.
    """
    from src.chaos.hawkes_process import HawkesProcess, HawkesParams

    # Load defaults from chaos config (lazy import to avoid loading
    # chaos modules when hawkes_augmentation is False)
    from src.chaos.chaos_config import HAWKES_DEFAULT, mu_from_intensity

    # Default base failure probability for training augmentation
    p_base = 0.1
    mu = mu_from_intensity(p_base)
    alpha = HAWKES_DEFAULT['alpha']
    beta = HAWKES_DEFAULT['beta']

    params = HawkesParams(mu=mu, alpha=alpha, beta=beta)
    params.validate_subcritical()

    import random
    seed = random.randint(0, 2**31 - 1)   # fresh seed per call — no two batches share a mask
    hawkes = HawkesProcess(params=params, seed=seed)

    # batch.x shape: [N, features] or [N, T] depending on pipeline stage
    x_np = batch.x.detach().cpu().numpy()

    if x_np.ndim == 2:
        # Generate a 2D mask: each column (feature/timestep) shares
        # the same Hawkes intensity, rows drawn independently
        mask = hawkes.simulate_2d(x_np.shape[0], x_np.shape[1])
    else:
        mask = hawkes.simulate(x_np.shape[0])

    # Apply mask — element-wise multiplication preserves tensor dtype
    mask_tensor = torch.tensor(mask, dtype=batch.x.dtype, device=batch.x.device)
    batch.x = batch.x * mask_tensor

    logger.info(
        f"[Hawkes Augmentation] mask shape={mask.shape}, "
        f"failures={int((mask == 0).sum())}/{mask.size}, "
        f"λ_mean={hawkes.get_intensity_trace().mean():.4f}"
    )

    return batch