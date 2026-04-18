"""
Expert Trust Weight Analysis Script
====================================
Loads a trained DecagonEnsemble checkpoint and analyzes the trust weights
(attention scores) that the MetaBlender assigns to each of the 9 GNN experts.

Usage:
    python scripts/analyze_experts.py

Output:
    - Per-expert mean/min/max trust weight
    - Expert ranking by contribution
    - Identifies dormant experts (weight < 1%)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import yaml
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ExpertAnalyzer")

EXPERT_NAMES = [
    "1_Hierarchical (H-GNN)",
    "2_Behavioral (C-GNN)",
    "3_Global Transformer (Graphormer)",
    "4_Path Signature (SigGNN)",
    "5_Zero-Inflation (ZI-GNN)",
    "6_Economic Elasticity (E-GNN)",
    "7_Calendar/Event (CalGNN)",
    "8_Logistics Flow (FlowGNN)",
    "9_Adversarial Robust (VAT-GNN)",
]


def analyze(config_path: str = "configs/supreme_config.yaml",
            checkpoint_path: str = "checkpoints/best_model_v1.pt"):

    # --- Load Config ---
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # --- Load Model ---
    from src.models.decagon_ensemble import DecagonEnsemble
    model = DecagonEnsemble(
        in_dim=cfg['model']['in_dim'],
        hidden_dim=cfg['model']['hidden_dim'],
        sig_edge_dim=cfg['model']['sig_dim']
    ).to(device)

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        logger.info(f"Loaded checkpoint: {checkpoint_path}")
    else:
        logger.warning(f"No checkpoint found at {checkpoint_path} — using random weights")

    model.eval()

    # --- Load Data ---
    from src.engine.pipeline import M5SupremeDataset
    ds = M5SupremeDataset(
        cfg['data']['x_train'],
        cfg['data']['y_train'],
        cfg['data']['graph_dir'],
        cfg['data']['meta_path']
    )

    x = ds.x.to(device)
    adj = {k: v.to(device) for k, v in ds.adj_matrices.items()}

    # --- Forward Pass ---
    with torch.no_grad():
        log_forecast, zi_logits, trust_weights = model(x, adj)

    # trust_weights: [N, 9] — attention weights for each expert per node
    tw = trust_weights.cpu()

    # --- Analysis ---
    print("\n" + "=" * 70)
    print("EXPERT TRUST WEIGHT ANALYSIS")
    print("=" * 70)
    print(f"{'Expert':<42} {'Mean':>8} {'Min':>8} {'Max':>8} {'Std':>8}")
    print("-" * 70)

    means = tw.mean(dim=0)
    mins = tw.min(dim=0).values
    maxs = tw.max(dim=0).values
    stds = tw.std(dim=0)

    for i, name in enumerate(EXPERT_NAMES):
        flag = " ⚠️ DORMANT" if means[i] < 0.01 else ""
        print(f"{name:<42} {means[i]:>7.4f} {mins[i]:>7.4f} {maxs[i]:>7.4f} {stds[i]:>7.4f}{flag}")

    print("-" * 70)

    # --- Ranking ---
    rank_idx = means.argsort(descending=True)
    print("\nEXPERT RANKING (by mean trust weight):")
    for rank, idx in enumerate(rank_idx):
        bar = "█" * int(means[idx] * 50)
        print(f"  #{rank+1}: {EXPERT_NAMES[idx]:<42} {means[idx]:.4f} {bar}")

    # --- Dormant Expert Detection ---
    dormant = [EXPERT_NAMES[i] for i in range(9) if means[i] < 0.02]
    if dormant:
        print(f"\n⚠️  DORMANT EXPERTS (weight < 2%):")
        for d in dormant:
            print(f"    - {d}")
        print("    → These experts contribute nearly nothing. Consider removing them")
        print("      or investigating why their graph views have no useful signal.")
    else:
        print("\n✅ All experts are active (weight ≥ 2%)")

    # --- Forecast Statistics ---
    real_forecast = torch.exp(log_forecast.cpu()) * torch.sigmoid(-zi_logits.cpu())
    print(f"\n{'FORECAST STATISTICS':}")
    print(f"  Log-forecast range: [{log_forecast.min():.4f}, {log_forecast.max():.4f}]")
    print(f"  Real-forecast range: [{real_forecast.min():.4f}, {real_forecast.max():.4f}]")
    print(f"  Mean real forecast: {real_forecast.mean():.4f}")
    print(f"  ZI-logits range: [{zi_logits.min():.4f}, {zi_logits.max():.4f}]")
    print(f"  Prob(NonZero) mean: {torch.sigmoid(-zi_logits.cpu()).mean():.4f}")

    # --- Parameter Counts ---
    print(f"\n{'MODEL PARAMETER COUNTS':}")
    expert_modules = [
        ('h_gnn', model.h_gnn), ('c_gnn', model.c_gnn),
        ('graphormer', model.graphormer), ('sig_gnn', model.sig_gnn),
        ('zi_gnn', model.zi_gnn), ('e_gnn', model.e_gnn),
        ('cal_gnn', model.cal_gnn), ('flow_gnn', model.flow_gnn),
        ('vat_gnn', model.vat_gnn), ('blender', model.blender),
    ]
    total = 0
    for name, module in expert_modules:
        count = sum(p.numel() for p in module.parameters())
        total += count
        print(f"  {name:<20}: {count:>10,} params")
    print(f"  {'TOTAL':<20}: {total:>10,} params")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    analyze()
