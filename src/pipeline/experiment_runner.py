"""
M5 Chaos Forecasting — Experiment Runner (Hawkes-Extended + Decagon)
======================================================================

Orchestrates the full experimentation pipeline with Hawkes process integration
using the production architecture:

  1. DecagonEnsemble  — 9-Expert GNN + MetaBlender (primary model)
  2. SupremeLGBMExpert — DART-boosted LightGBM (from src/boosting/)
  3. XGBExpert         — Interaction-focused XGBoost (from src/boosting/)

Pipeline:
1. Load preprocessed data + features + graph tensors
2. Load / train baseline model(s)
3. For each experiment E_k = (model, failure_type, intensity, seed, mu, alpha, beta):
   a. Instantiate HawkesProcess with shared event history
   b. Apply chaos perturbation (Hawkes-driven or Bernoulli)
   c. Evaluate model on perturbed test data
   d. Record metrics + Hawkes intensity trace
4. Compute robustness: R(mu, alpha, beta) = Performance_baseline / Performance_chaos
5. MLE-fit Hawkes parameters from generated failure data
6. Save results + intensity traces to CSV/npz
"""

import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import gc
import yaml
import logging

from src.chaos.chaos_config import (
    set_global_seed, DEFAULT_SEED, SAMPLE_N_ITEMS,
    END_TRAIN_DAY, HORIZON, RANDOM_SEEDS, USE_HAWKES
)
from src.data_loader import load_and_preprocess, get_train_test_split
from src.feature_engineering import engineer_features, get_feature_columns
from src.metrics.wrmsse import rmse, mae, SimplifiedWRMSSE
from src.chaos.fault_injection import (
    enumerate_experiments, inject_fault, get_experiment_label
)
from src.chaos.hawkes_process import fit_hawkes_from_mask
from src.pipeline.results_store import ResultsStore

logger = logging.getLogger("ExperimentRunner")


# ═══════════════════════════════════════════════════════════════════════════════
# Tensor-Level Chaos Perturbation (for DecagonEnsemble)
# ═══════════════════════════════════════════════════════════════════════════════

def _apply_tensor_chaos(x, experiment, feature_dim):
    """
    Apply chaos perturbation directly to a [N, D] feature tensor
    for DecagonEnsemble experiments.

    Translates tabular chaos types into equivalent tensor operations:
      - missing_data / feature_dropout  ->  zero-mask columns
      - noise_injection                 ->  additive Gaussian noise
      - batch_corruption                ->  zero-mask random rows (nodes)
      - demand_spike / temporal_outage  ->  handled on y_test (no x change)
      - store_removal                   ->  node filtering (handled externally)

    Parameters
    ----------
    x : torch.Tensor [N, D]
        Node feature matrix (should be a clone — safe to mutate).
    experiment : dict
        Experiment spec with 'failure_type', 'intensity', 'seed', etc.
    feature_dim : int
        Number of features D.

    Returns
    -------
    torch.Tensor [N, D]
        Perturbed feature tensor.
    """
    import torch
    from src.chaos.hawkes_process import HawkesProcess, HawkesParams

    ft = experiment['failure_type']
    intensity = experiment['intensity']
    seed = experiment['seed']
    alpha = experiment.get('alpha', 0.0)
    beta = experiment.get('beta', 1.0)
    mu = experiment.get('mu', 0.0)

    rng = np.random.RandomState(seed)

    # Build Hawkes process if active
    hawkes = None
    if alpha > 0.0 and ft != 'baseline':
        params = HawkesParams(mu=mu, alpha=alpha, beta=beta)
        params.validate_subcritical()
        hawkes = HawkesProcess(params=params, seed=seed)

    N, D = x.shape

    if ft == 'baseline':
        return x

    elif ft in ('missing_data', 'feature_dropout'):
        if hawkes is not None:
            mask = hawkes.simulate_2d(N, D)
            mask_t = torch.tensor(mask, dtype=x.dtype, device=x.device)
            x = x * mask_t
        else:
            drop_mask = rng.random((N, D)) < intensity
            mask_t = torch.tensor(~drop_mask, dtype=x.dtype, device=x.device)
            x = x * mask_t

    elif ft == 'noise_injection':
        noise = torch.tensor(
            rng.normal(0, intensity, size=(N, D)),
            dtype=x.dtype, device=x.device
        )
        if hawkes is not None:
            mask = hawkes.simulate_2d(N, D)
            noise_mask = torch.tensor(mask, dtype=x.dtype, device=x.device)
            x = x + noise * (1 - noise_mask)
        else:
            x = x + noise

    elif ft == 'batch_corruption':
        if hawkes is not None:
            row_mask = hawkes.simulate(N)
            row_mask_t = torch.tensor(
                row_mask, dtype=x.dtype, device=x.device
            ).unsqueeze(1)
            x = x * row_mask_t
        else:
            corrupt = rng.random(N) < intensity
            corrupt_t = torch.tensor(
                ~corrupt, dtype=x.dtype, device=x.device
            ).unsqueeze(1)
            x = x * corrupt_t

    # demand_spike, temporal_outage, store_removal: handled at y / node level
    return x


class ExperimentRunner:
    """
    Orchestrates chaos engineering experiments on M5 forecasting models
    using the production architecture:

      - DecagonEnsemble (9-Expert GNN + MetaBlender)
      - SupremeLGBMExpert (DART boosting from src/boosting/)
      - XGBExpert (interaction-focused boosting from src/boosting/)

    Attributes
    ----------
    models : dict
        Trained / loaded model instances keyed by name.
    data : dict
        Preprocessed data from data_loader.
    feature_cols : list
        Feature columns used by boosting models.
    results : ResultsStore
        Experiment results tracker (Hawkes-extended).
    use_hawkes : bool
        Whether to use Hawkes process for chaos perturbations.
    decagon_data : dict or None
        Graph tensors for DecagonEnsemble (adj_dict, x_test, y_test, etc).
    """

    # The three supported model keys
    SUPPORTED_MODELS = ('decagon', 'lgbm_boost', 'xgb_boost')

    def __init__(self, sample_n: int = None, use_hawkes: bool = None):
        self.sample_n = sample_n or SAMPLE_N_ITEMS
        self.use_hawkes = use_hawkes if use_hawkes is not None else USE_HAWKES
        self.models = {}
        self.data = None
        self.df = None
        self.feature_cols = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.results = ResultsStore()
        self.wrmsse_evaluator = None

        # DecagonEnsemble graph data
        self.decagon_data = None
        self._decagon_device = None

    # ───────────────────────────────────────────────────────────────────────
    # Phase 1: Data Loading
    # ───────────────────────────────────────────────────────────────────────

    def load_data(self):
        """Load and preprocess M5 data (tabular + graph)."""
        print("=" * 70)
        print("PHASE 1: DATA LOADING AND FEATURE ENGINEERING")
        print("=" * 70)

        set_global_seed(DEFAULT_SEED)

        # Load raw data
        self.data = load_and_preprocess(sample_n=self.sample_n)
        self.df = self.data['df']

        # Engineer features
        self.df, self.feature_cols = engineer_features(self.df, cache=True)

        # Train/test split
        df_train, df_test = get_train_test_split(self.df)

        # Prepare feature matrices (used by boosting experts)
        self.X_train = df_train[self.feature_cols].copy()
        self.y_train = df_train['sales'].values.astype(np.float64)
        self.X_test = df_test[self.feature_cols].copy()
        self.y_test = df_test['sales'].values.astype(np.float64)

        # Keep test metadata for WRMSSE
        self.test_ids = df_test[['id', 'item_id', 'dept_id', 'cat_id',
                                  'store_id', 'state_id', 'day_num']].copy()

        # Copy store columns to test for store-removal chaos
        if 'store_id_enc' in df_test.columns:
            self.X_test['store_id_enc'] = df_test['store_id_enc'].values
        if 'store_id' in df_test.columns:
            self.X_test['store_id'] = df_test['store_id'].values

        # Setup simplified WRMSSE evaluator
        self._setup_wrmsse()

        print(f"\nData loaded: {len(self.X_train):,} train, "
              f"{len(self.X_test):,} test samples")
        print(f"Features: {len(self.feature_cols)}")
        print(f"Hawkes process: {'ENABLED' if self.use_hawkes else 'DISABLED'}")

        del df_train, df_test
        gc.collect()

    def _setup_wrmsse(self):
        """Initialize the simplified WRMSSE evaluator."""
        unique_ids = self.df[self.df['day_num'] <= END_TRAIN_DAY]['id'].unique()
        train_data = self.df[self.df['day_num'] <= END_TRAIN_DAY]

        print("[ExperimentRunner] Building WRMSSE evaluator...")

        scale_start = max(1, END_TRAIN_DAY - 200)
        scale_data = train_data[train_data['day_num'] >= scale_start]

        try:
            scale_pivot = scale_data.pivot_table(
                index='id', columns='day_num', values='sales', fill_value=0
            ).values.astype(np.float64)

            last28 = train_data[train_data['day_num'] > END_TRAIN_DAY - 28]
            dollar_proxy = last28.groupby('id').agg(
                dollar=('sales', 'sum')
            ).reindex(unique_ids, fill_value=0)['dollar'].values

            self.wrmsse_evaluator = SimplifiedWRMSSE(
                train_sales=scale_pivot,
                dollar_sales=dollar_proxy,
            )

            self.wrmsse_series_ids = unique_ids

        except Exception as e:
            print(f"[ExperimentRunner] WARNING: Could not build WRMSSE evaluator: {e}")
            print("[ExperimentRunner] Will use RMSE/MAE only.")
            self.wrmsse_evaluator = None

    # ───────────────────────────────────────────────────────────────────────
    # DecagonEnsemble — Graph Data & Model Loading
    # ───────────────────────────────────────────────────────────────────────

    def _load_decagon_data(self, config_path: str = None):
        """
        Load the pre-built graph tensors required by DecagonEnsemble.

        Loads 10 edge_index views from data/graphs/ and test feature/target
        tensors. Falls back to synthesizing tensors from tabular data if
        pre-built .pt files are not found.
        """
        import torch

        project_root = Path(__file__).parent.parent.parent

        # Try loading supreme_config for data paths
        config_path = config_path or str(project_root / "configs" / "supreme_config.yaml")
        data_cfg = {}
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                cfg = yaml.safe_load(f)
            data_cfg = cfg.get('data', {})

        # Also load data_config for graph paths
        data_config_path = project_root / "configs" / "data_config.yaml"
        if data_config_path.exists():
            with open(str(data_config_path), 'r') as f:
                dcfg = yaml.safe_load(f)
            # Merge — data_config graph info takes priority
            if 'graph_views' not in data_cfg:
                data_cfg['graph_views'] = dcfg.get('graph_views', {})
            if 'graph_store' not in data_cfg:
                data_cfg['graph_store'] = dcfg.get('paths', {}).get(
                    'graph_store', 'data/graphs/'
                )

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._decagon_device = device

        # Resolve graph directory
        graph_dir = data_cfg.get('graph_store',
                                  data_cfg.get('graph_dir',
                                               str(project_root / 'data' / 'graphs')))

        # The 10 Decagon graph views
        default_views = {
            'hierarchical': 'hier_edge_index.pt',
            'behavioral': 'corr_edge_index.pt',
            'global_transformer': 'global_edge_index.pt',
            'path_signature': 'sig_edge_index.pt',
            'zero_inflation': 'zi_edge_index.pt',
            'economic': 'econ_edge_index.pt',
            'temporal_sync': 'cal_edge_index.pt',
            'logistics_flow': 'flow_edge_index.pt',
            'adversarial': 'vat_edge_index.pt',
            'structural': 'struct_edge_index.pt',
        }
        graph_views = data_cfg.get('graph_views', default_views)

        adj_dict = {}
        for view_name, filename in graph_views.items():
            path = Path(graph_dir) / filename
            try:
                adj_dict[view_name] = torch.load(
                    str(path), map_location='cpu', weights_only=False
                )
            except FileNotFoundError:
                logger.warning(
                    f"Graph view '{view_name}' not found at {path}. "
                    "Initializing as empty."
                )
                adj_dict[view_name] = torch.empty((2, 0), dtype=torch.long)

        # Load test tensors (or synthesize from tabular data)
        x_test_path = data_cfg.get('x_val', data_cfg.get('x_test', None))
        y_test_path = data_cfg.get('y_val', data_cfg.get('y_test', None))
        meta_path = data_cfg.get('meta_path', None)

        x_test_tensor = None
        y_test_tensor = None
        weights = None
        scales = None

        if x_test_path and Path(x_test_path).exists():
            x_test_tensor = torch.load(x_test_path, map_location='cpu', weights_only=False)
        if y_test_path and Path(y_test_path).exists():
            y_test_tensor = torch.load(y_test_path, map_location='cpu', weights_only=False)
        if meta_path and Path(meta_path).exists():
            meta = torch.load(meta_path, map_location='cpu', weights_only=False)
            weights = meta.get('weights', torch.ones(1))
            scales = meta.get('scales', torch.ones(1))

        # Fallback: synthesize from tabular data
        if x_test_tensor is None and self.X_test is not None:
            logger.info("[Decagon] Synthesizing x_test tensor from tabular features.")
            x_test_tensor = torch.tensor(
                self.X_test[self.feature_cols].values, dtype=torch.float32
            )
        if y_test_tensor is None and self.y_test is not None:
            y_test_tensor = torch.tensor(self.y_test, dtype=torch.float32)
        if weights is None:
            weights = torch.ones(1)
        if scales is None:
            scales = torch.ones(1)

        self.decagon_data = {
            'adj_dict': adj_dict,
            'x_test': x_test_tensor,
            'y_test': y_test_tensor,
            'weights': weights,
            'scales': scales,
            'device': device,
        }

        logger.info(
            f"[Decagon] Graph data loaded: {len(adj_dict)} views, "
            f"x_test shape: {x_test_tensor.shape if x_test_tensor is not None else 'N/A'}"
        )

    def _load_decagon_model(self, checkpoint_path: str = None):
        """
        Instantiate DecagonEnsemble from model_config.yaml and load
        trained checkpoint weights.

        Returns
        -------
        DecagonEnsemble in eval mode on the target device.
        """
        import torch
        from src.models.decagon_ensemble import DecagonEnsemble

        project_root = Path(__file__).parent.parent.parent
        model_cfg_path = project_root / "configs" / "model_config.yaml"

        with open(str(model_cfg_path), 'r') as f:
            model_cfg = yaml.safe_load(f)

        in_dim = model_cfg['global_settings']['in_channels']
        hidden_dim = model_cfg['global_settings']['hidden_channels']

        # Override in_dim if actual data shape differs
        if self.decagon_data and self.decagon_data['x_test'] is not None:
            actual_dim = self.decagon_data['x_test'].shape[-1]
            if actual_dim != in_dim:
                logger.info(
                    f"[Decagon] Overriding in_dim: config={in_dim} -> actual={actual_dim}"
                )
                in_dim = actual_dim

        sig_edge_dim = model_cfg.get('experts', {}).get(
            'sig_gnn', {}
        ).get('sig_channels', 16)

        model = DecagonEnsemble(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            sig_edge_dim=sig_edge_dim,
        )

        # Load checkpoint
        checkpoint_path = checkpoint_path or str(
            project_root / "checkpoints" / "best_model_v1.pt"
        )

        if Path(checkpoint_path).exists():
            logger.info(f"[Decagon] Loading checkpoint: {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and 'model_state' in ckpt:
                model.load_state_dict(ckpt['model_state'])
            else:
                model.load_state_dict(ckpt)
            print(f"  ✓ Decagon checkpoint loaded from {checkpoint_path}")
        else:
            logger.warning(
                f"[Decagon] No checkpoint at {checkpoint_path}. "
                "Using random weights — results will not reflect trained model."
            )
            print(f"  ⚠ No checkpoint found — using untrained Decagon weights")

        device = self._decagon_device or torch.device('cpu')
        model = model.to(device)
        model.eval()
        return model

    # ───────────────────────────────────────────────────────────────────────
    # Phase 2: Model Training / Loading
    # ───────────────────────────────────────────────────────────────────────

    def train_models(self, model_names: list = None):
        """
        Train or load baseline models.

        Supported model_names:
          - 'decagon'    : Load pre-trained DecagonEnsemble + graph data
          - 'lgbm_boost' : Train SupremeLGBMExpert (src/boosting/)
          - 'xgb_boost'  : Train XGBExpert (src/boosting/)
        """
        print("\n" + "=" * 70)
        print("PHASE 2: MODEL LOADING / TRAINING")
        print("=" * 70)

        model_names = model_names or list(self.SUPPORTED_MODELS)

        val_start = END_TRAIN_DAY - HORIZON
        train_mask = self.df['day_num'] <= val_start
        val_mask = (self.df['day_num'] > val_start) & (self.df['day_num'] <= END_TRAIN_DAY)

        X_tr = self.df.loc[train_mask, self.feature_cols]
        y_tr = self.df.loc[train_mask, 'sales'].values.astype(np.float64)
        X_val = self.df.loc[val_mask, self.feature_cols]
        y_val = self.df.loc[val_mask, 'sales'].values.astype(np.float64)

        for name in model_names:
            print(f"\n--- {name.upper()} ---")
            set_global_seed(DEFAULT_SEED)

            if name == 'decagon':
                # ── DecagonEnsemble: load graph data + pre-trained model ──
                print("  Loading DecagonEnsemble graph data...")
                self._load_decagon_data()

                print("  Loading DecagonEnsemble model (pre-trained)...")
                model = self._load_decagon_model()
                self.models[name] = model

                # Baseline evaluation
                self._evaluate_decagon_baseline(model)

            elif name == 'lgbm_boost':
                # ── SupremeLGBMExpert from src/boosting/ ──────────────────
                from src.boosting.lgbm_expert import SupremeLGBMExpert

                model = SupremeLGBMExpert()

                # Compute weights for WRMSSE-aligned training
                train_weights = np.ones(len(y_tr), dtype=np.float64)
                val_weights = np.ones(len(y_val), dtype=np.float64)

                print("  Training SupremeLGBMExpert (DART boosting)...")
                model.fit(
                    x_train=X_tr, y_train=y_tr,
                    x_val=X_val, y_val=y_val,
                    train_weights=train_weights,
                    val_weights=val_weights,
                )
                self.models[name] = model

                # Baseline
                preds = model.predict(self.X_test[self.feature_cols])
                print(f"\n  LGBM_BOOST Baseline — RMSE: {rmse(self.y_test, preds):.4f}, "
                      f"MAE: {mae(self.y_test, preds):.4f}")

            elif name == 'xgb_boost':
                # ── XGBExpert from src/boosting/ ──────────────────────────
                from src.boosting.xgb_expert import XGBExpert

                model = XGBExpert()

                train_weights = np.ones(len(y_tr), dtype=np.float64)
                val_weights = np.ones(len(y_val), dtype=np.float64)

                print("  Training XGBExpert (interaction specialist)...")
                model.fit(
                    x_train=X_tr, y_train=y_tr,
                    x_val=X_val, y_val=y_val,
                    train_weights=train_weights,
                    val_weights=val_weights,
                )
                self.models[name] = model

                # Baseline
                preds = model.predict(self.X_test[self.feature_cols])
                print(f"\n  XGB_BOOST Baseline — RMSE: {rmse(self.y_test, preds):.4f}, "
                      f"MAE: {mae(self.y_test, preds):.4f}")

            else:
                raise ValueError(
                    f"Unknown model: '{name}'. "
                    f"Supported: {self.SUPPORTED_MODELS}"
                )

        del X_tr, y_tr, X_val, y_val
        gc.collect()

    def _evaluate_decagon_baseline(self, model):
        """Evaluate DecagonEnsemble on clean test data."""
        import torch

        if self.decagon_data is None or self.decagon_data['x_test'] is None:
            print("  ⚠ Cannot evaluate Decagon baseline — no test data")
            return

        device = self.decagon_data['device']
        x_test = self.decagon_data['x_test'].to(device)
        adj_dict = {k: v.to(device) for k, v in self.decagon_data['adj_dict'].items()}

        with torch.no_grad():
            forecast, zi_logits, trust_weights = model(x_test, adj_dict)

        preds_np = forecast.cpu().numpy().flatten()
        y_actual = self.y_test[:len(preds_np)] if self.y_test is not None else \
                   self.decagon_data['y_test'].numpy().flatten()[:len(preds_np)]

        print(f"\n  DECAGON Baseline — RMSE: {rmse(y_actual, preds_np):.4f}, "
              f"MAE: {mae(y_actual, preds_np):.4f}")
        print(f"  Expert trust weights shape: {trust_weights.shape}")

    # ───────────────────────────────────────────────────────────────────────
    # Prediction Helpers (per model type)
    # ───────────────────────────────────────────────────────────────────────

    def _predict_decagon(self, model, experiment):
        """
        Run DecagonEnsemble inference with chaos perturbation on x_test.
        Returns flattened numpy predictions.
        """
        import torch

        device = self.decagon_data['device']
        x_test = self.decagon_data['x_test'].clone().to(device)
        adj_dict = {k: v.to(device) for k, v in self.decagon_data['adj_dict'].items()}

        ft = experiment['failure_type']

        # Apply tensor-level chaos (skips y-level types)
        if ft not in ('baseline', 'demand_spike', 'temporal_outage', 'store_removal'):
            x_test = _apply_tensor_chaos(
                x=x_test, experiment=experiment, feature_dim=x_test.shape[-1]
            )

        with torch.no_grad():
            forecast, _, _ = model(x_test, adj_dict)

        return forecast.cpu().numpy().flatten()

    def _predict_boosting(self, model, X_perturbed):
        """
        Run boosting expert (LGBM/XGB) on perturbed tabular features.
        Returns numpy predictions.
        """
        return model.predict(X_perturbed[self.feature_cols])

    # ───────────────────────────────────────────────────────────────────────
    # Phase 3: Chaos Engineering Experiments
    # ───────────────────────────────────────────────────────────────────────

    def run_experiments(
        self,
        model_names: list = None,
        failure_types: list = None,
        seeds: list = None,
    ):
        """
        Run all chaos engineering experiments with Hawkes integration.

        Supports 'decagon', 'lgbm_boost', and 'xgb_boost'.
        """
        print("\n" + "=" * 70)
        print("PHASE 3: CHAOS ENGINEERING EXPERIMENTS"
              + (" (HAWKES)" if self.use_hawkes else " (BERNOULLI)"))
        print("=" * 70)

        model_names = model_names or list(self.models.keys())

        experiments = enumerate_experiments(
            models=model_names,
            failure_types=failure_types,
            seeds=seeds,
            use_hawkes=self.use_hawkes,
        )

        # Numeric feature cols for tabular fault injection
        numeric_feats = [c for c in self.feature_cols
                         if self.X_test[c].dtype in [np.float64, np.float32,
                                                       np.int64, np.int32,
                                                       np.int16, np.int8]]

        for exp in tqdm(experiments, desc="Experiments"):
            t0 = time.time()
            model_name = exp['model']
            model = self.models[model_name]
            ft = exp['failure_type']

            # ── DecagonEnsemble branch ────────────────────────────────────
            if model_name == 'decagon':
                preds = self._predict_decagon(model, exp)

                # y-level perturbations (demand_spike, temporal_outage)
                if ft in ('demand_spike', 'temporal_outage'):
                    _, y_perturbed, hawkes_proc = inject_fault(
                        experiment=exp,
                        X_test=self.X_test.copy(),
                        y_test=self.y_test.copy(),
                        feature_cols=numeric_feats,
                        df_full=self.df,
                    )
                    y_actual = y_perturbed[:len(preds)]
                else:
                    y_actual = self.y_test[:len(preds)]
                    hawkes_proc = self._build_hawkes_for_stats(exp, len(y_actual))

            # ── Boosting models branch ────────────────────────────────────
            elif model_name in ('lgbm_boost', 'xgb_boost'):
                X_perturbed, y_perturbed, hawkes_proc = inject_fault(
                    experiment=exp,
                    X_test=self.X_test.copy(),
                    y_test=self.y_test.copy(),
                    feature_cols=numeric_feats,
                    df_full=self.df,
                )

                # Ensure all feature cols exist after perturbation
                for c in self.feature_cols:
                    if c not in X_perturbed.columns:
                        X_perturbed[c] = 0

                try:
                    preds = self._predict_boosting(model, X_perturbed)
                except Exception as e:
                    logger.warning(f"[{model_name}] Prediction error: {e}")
                    preds = np.zeros(len(self.y_test))

                if ft in ('demand_spike', 'temporal_outage'):
                    y_actual = y_perturbed[:len(preds)]
                else:
                    y_actual = self.y_test[:len(preds)]

            else:
                raise ValueError(f"Unknown model: '{model_name}'")

            # ── Compute metrics ───────────────────────────────────────────
            metrics = {
                'rmse': rmse(y_actual, preds),
                'mae': mae(y_actual, preds),
                'wrmsse': np.nan,
            }

            # Simplified WRMSSE
            if self.wrmsse_evaluator is not None and ft != 'store_removal':
                try:
                    n_test = len(y_actual)
                    n_series = len(self.wrmsse_series_ids)
                    h = HORIZON
                    if n_test == n_series * h:
                        y_true_wide = y_actual.reshape(n_series, h)
                        y_pred_wide = preds.reshape(n_series, h)
                        metrics['wrmsse'] = self.wrmsse_evaluator.evaluate(
                            y_true_wide, y_pred_wide
                        )
                except Exception:
                    pass

            # ── Hawkes Statistics & MLE Fitting ───────────────────────────
            hawkes_stats = None
            intensity_trace = None

            if hawkes_proc is not None:
                hawkes_stats = hawkes_proc.get_summary_stats()
                intensity_trace = hawkes_proc.get_intensity_trace()

                if len(hawkes_proc.event_times) >= 2:
                    try:
                        n_steps = len(y_actual)
                        fit_hawkes_from_mask(
                            failure_mask=np.ones(n_steps), dt=1.0
                        )
                        from src.chaos.hawkes_process import fit_hawkes_mle
                        event_times = np.array(hawkes_proc.event_times)
                        T = float(max(n_steps, event_times.max() + 1))
                        fitted = fit_hawkes_mle(event_times, T)

                        hawkes_stats['mle_mu'] = fitted.mu
                        hawkes_stats['mle_alpha'] = fitted.alpha
                        hawkes_stats['mle_beta'] = fitted.beta
                        hawkes_stats['mle_branching_ratio'] = fitted.branching_ratio
                    except Exception:
                        hawkes_stats['mle_mu'] = np.nan
                        hawkes_stats['mle_alpha'] = np.nan
                        hawkes_stats['mle_beta'] = np.nan
                        hawkes_stats['mle_branching_ratio'] = np.nan

            elapsed = time.time() - t0

            self.results.add_result(
                experiment=exp,
                metrics=metrics,
                runtime_sec=elapsed,
                n_test_samples=len(preds),
                hawkes_stats=hawkes_stats,
                intensity_trace=intensity_trace,
            )

        # Compute robustness metrics
        self.results.compute_robustness()

        # Save results
        self.results.save()

        print(f"\n{'=' * 70}")
        print("EXPERIMENT RESULTS SUMMARY")
        print(f"{'=' * 70}")
        summary = self.results.get_summary()
        print(summary.to_string(index=False))

        return self.results

    def _build_hawkes_for_stats(self, experiment, n_steps):
        """
        Build a HawkesProcess and simulate it to generate stats/traces
        even when x-level chaos was applied via _apply_tensor_chaos.

        Returns None if Hawkes is not active for this experiment.
        """
        from src.chaos.hawkes_process import HawkesProcess, HawkesParams

        ft = experiment['failure_type']
        alpha = experiment.get('alpha', 0.0)

        if alpha == 0.0 or ft == 'baseline':
            return None

        params = HawkesParams(
            mu=experiment.get('mu', 0.0),
            alpha=alpha,
            beta=experiment.get('beta', 1.0),
        )
        params.validate_subcritical()
        hawkes = HawkesProcess(params=params, seed=experiment['seed'])
        hawkes.simulate(n_steps)
        return hawkes

    # ───────────────────────────────────────────────────────────────────────
    # Full Pipeline
    # ───────────────────────────────────────────────────────────────────────

    def run_full_pipeline(
        self,
        model_names: list = None,
        failure_types: list = None,
        sample_n: int = None,
    ):
        """
        Run the complete pipeline: load -> train -> experiment -> save.

        Default models: ['decagon', 'lgbm_boost', 'xgb_boost']

        Example:
            runner = ExperimentRunner()
            runner.run_full_pipeline()
        """
        if sample_n is not None:
            self.sample_n = sample_n

        model_names = model_names or list(self.SUPPORTED_MODELS)

        self.load_data()
        self.train_models(model_names=model_names)
        results = self.run_experiments(
            model_names=model_names,
            failure_types=failure_types,
        )

        return results
