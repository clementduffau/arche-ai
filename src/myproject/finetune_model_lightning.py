import math
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from loss import PoissonMultinomialLoss, poisson_multinomial_loss
import torch.nn.functional as F
# from model import load_flashzoi_conv
from model import (
    load_flashzoi_model,
    load_flashzoi_model_headadapter,
    load_flashzoi_model_multitask,
)

# from test_model import inference_model
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau
from transformers import get_scheduler
from utils import *

import torch.nn.functional as F
from torchmetrics.functional import pearson_corrcoef


# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

class Modelelightning_tfrecord(pl.LightningModule):
    """
    LightningModule for training Borzoi/FlashZoi on TFRecord-based batches.

    Key ideas:
    - Supports single-head (one species) or multi-head training (human+mouse) via `heads`.
    - Uses a Poisson-Multinomial loss on (B,T,L) formatted tensors (with optional masks).
    - Logs per-species and per-family losses + Pearson/MSE metrics during validation.
    - Uses track filtering (`track_keep_mask`) to compute a “best” loss on selected tracks.
    - Optimizer: AdamW with separate weight_decay rules for transformer vs other params.
    - Scheduler is configurable (cosine / plateau / cosinus / onecycle / none).
    """
    def __init__(
        self,
        lr,
        train_params,
        config_mask_map,
        config_mask_labels,
        num_tracks,
        dl_train_lenght,
        family_mapping,
        family_mapping_mouse,
        selected_indices,
        batch_size_train,
        from_scratch,
        scheduler_type,
        accumulate_grad_batches,
        augment_shift,
        shift_strategy,
        metric_save,
        random_mask_prob,
        map_shift,
        method_pearson,
        heads,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = float(train_params.lr)
        self.adam_beta1 = float(train_params.adam_beta1)
        self.adam_beta2 = float(train_params.adam_beta2)
        self.weight_decay = float(train_params.weight_decay)
        self.warmup_steps = int(train_params.num_warmups)
        self.dropout_rate = float(train_params.dropout_rate)
        self.index_track = bool(train_params.index_track)
        self.model_test_compare = str(train_params.model_test_compare)
        self.select_indices = bool(train_params.select_indices)
        self.metric_save = metric_save
        self.train_params = train_params
        self.config_mask_map = config_mask_map
        self.config_mask_labels = config_mask_labels
        self.num_tracks = num_tracks
        self.dl_train_lenght = dl_train_lenght
        self.family_mapping = family_mapping
        self.family_mapping_mouse = family_mapping_mouse
        self.selected_indices = selected_indices
        self.batch_size_train = batch_size_train
        self.scheduler_type = scheduler_type
        self.from_scratch = from_scratch
        self._test_outputs = []
        self.accumulate_grad_batches = accumulate_grad_batches
        self.augment_shift = augment_shift
        self.shift_strategy = shift_strategy
        self.random_mask_prob = random_mask_prob
        self.map_shift = map_shift
        self.method_pearson = method_pearson
        self.heads = heads

        # Model
        if len(heads) > 1:
            self.model = load_flashzoi_model_multitask(dropout_rate=self.dropout_rate)
        else:
            if self.from_scratch and not self.selected_indices:
                self.model = load_flashzoi_model(dropout_rate=self.dropout_rate)
            else:
                # fine-tuned head-adapter
                self.model = load_flashzoi_model_headadapter(
                    num_tracks=self.num_tracks,
                    dropout_rate=self.dropout_rate,
                    from_scratch=self.from_scratch,
                )

        self._init_weights()

        if self.train_params.norm_type == "batch-sync":
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

        # Loss
        
        self.mse = nn.MSELoss(reduction="none")

        self.val_metrics_multi = nn.ModuleDict(
            {
                fam: nn.ModuleDict(
                    {
                        "pearson_mouse": torchmetrics.PearsonCorrCoef().double(),
                        "pearson_human": torchmetrics.PearsonCorrCoef().double(),
                    }
                )
                for fam in family_mapping
            }
        )

        self._test_outputs = []

        # Metrics globales
        self.val_mse_global = nn.ModuleDict(
            {sp: torchmetrics.MeanSquaredError() for sp in heads}
        )
        self.val_pearson_global = nn.ModuleDict(
            {sp: torchmetrics.PearsonCorrCoef().double() for sp in heads}
        )

        np.random.seed(42)


    def forward(
        self, x: torch.Tensor, is_human: bool, data_parallel_training: bool = False
    ):
        if len(self.heads) > 1:
            return self.model(
                x,
                is_human=is_human,
                data_parallel_training=data_parallel_training,
            )
        else:
            return self.model(x)

    def _init_weights(self):
        ki = self.train_params.kernel_initializer
        momentum = self.train_params.bn_momentum
        for m in self.model.modules():
            if isinstance(m, nn.Conv1d):
                if ki == "lecun_normal":
                    nn.init.kaiming_normal_(
                        m.weight, a=0, mode="fan_in", nonlinearity="linear"
                    )
            elif isinstance(m, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                m.momentum = momentum

    def _compute_masked_loss(self, y):
        mask_labels = (y != 0) & (~torch.isnan(y))
       
        return mask_labels
     

    def training_step(self, batch, batch_idx):
        if len(self.heads) > 1:
            species = batch["species"]
            data = batch["batch"]
        else:
            species = self.heads[0]
            data = batch

        is_human = species == "human"

        seq = data["seq"].to(torch.float16).permute(0, 2, 1)
        y = data["labels"].float()
        mappability = data["mappability"].to(torch.float16)
        preds = self.forward(seq, is_human=is_human)

        if self.from_scratch and self.selected_indices is None:
            preds = preds.permute(0, 2, 1)

        if self.selected_indices is not None:
            preds = preds[..., self.selected_indices]
            y = y[..., self.selected_indices]

        if self.config_mask_labels:
            mask_chip = self._compute_masked_loss(y)
        elif self.config_mask_map:
            mask_chip = self._compute_combine_mask(mappability, y[..., self.chip_track_ids])

        else:
            mask_chip = None

        fam_map = (
            self.family_mapping_mouse if species == "mouse" else self.family_mapping
        )

        eps = 1e-8

        preds_bTL = preds.permute(0, 2, 1)   # (B, T, L)
        y_bTL = y.permute(0, 2, 1)
        loss_raw = poisson_multinomial_loss(preds_bTL, y_bTL, mask_chip, reduction = "none")

        L_per_track = loss_raw.mean(dim=0)       # (T_fam,)

        if self.val_calls >= self.drop_tracks_val:
            loss_keep = self.track_keep_mask.to(L_per_track.device)   # (T,)
        else:
            loss_keep = torch.ones_like(L_per_track)

        if loss_keep.sum() == 0:
            loss_best = L_per_track.mean()
        else:
            loss_best = (L_per_track * loss_keep).sum() / loss_keep.sum().clamp(min=eps)



        self.log(f"train/loss_{species}", loss_best, on_step=True, on_epoch=True, prog_bar=True)
        return loss_best



    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            if len(self.heads) > 1:
                species = batch["species"]
                data = batch["batch"]
            else:
                species = self.heads[0]
                data = batch

            is_human = species == "human"

            seq = data["seq"].to(torch.float16).permute(0, 2, 1)
            y   = data["labels"].float()
            mappability = data["mappability"].to(torch.float16)

            preds = self.forward(seq, is_human=is_human)
            if self.from_scratch and self.selected_indices is None:
                preds = preds.permute(0, 2, 1)   # (B, L, T)

            if self.selected_indices is not None:
                preds = preds[..., self.selected_indices]
                y     = y[..., self.selected_indices]

            if self.config_mask_labels:
                mask_chip = self._compute_masked_loss(y)
            elif self.config_mask_map:
                mask_chip = self._compute_combine_mask(
                    mappability,
                    y[..., self.chip_track_ids],
                )
                mask_chip = None  
            else:
                mask_chip = None

            preds_bTL = preds.permute(0, 2, 1)   # (B, T, L)
            y_bTL     = y.permute(0, 2, 1)       # (B, T, L)

            loss_raw = poisson_multinomial_loss(
                preds_bTL,
                y_bTL,
                mask=None,
                reduction="none",
            )   # (B, T)

            L_per_track = loss_raw.mean(dim=0) 

            if self.val_calls >= self.drop_tracks_val:
                loss_keep = self.track_keep_mask.to(L_per_track.device)   # (T,)
            else:
                loss_keep = torch.ones_like(L_per_track)

            eps = 1e-8

            if loss_keep.sum() == 0:
                loss_global = L_per_track.mean()
            else:
                loss_global = (L_per_track * loss_keep).sum() / loss_keep.sum().clamp(min=eps)

            self.log(
                f"val/loss_{species}",
                loss_global,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )

            # ----- Par famille -----
            fam_map = (
                self.family_mapping_mouse if species == "mouse" else self.family_mapping
            )

            for family, idxs in fam_map.items():
                if len(idxs) == 0:
                    continue

                idxs_tensor = torch.tensor(idxs, device=self.device, dtype=torch.long)

                preds_fam = preds_bTL[:, idxs_tensor, :]  # (B, T_fam, L)
                y_fam  = y_bTL[:, idxs_tensor, :]      # (B, T_fam, L)

                if mask_chip is not None:
                    
                    fam_mask = None
                else:
                    fam_mask = None

                # ---- Loss par famille, restreinte aux keep_idx ----
                fam_raw = poisson_multinomial_loss(
                    preds_fam,
                    y_fam,
                    mask=fam_mask,
                    reduction="none",
                )   # (B, T_fam)

                L_fam_per_track = fam_raw.mean(dim=0)
                if self.val_calls >= self.drop_tracks_val:
                    fam_keep = self.track_keep_mask[idxs_tensor]  # (T,)
                else:
                    fam_keep = torch.ones_like(L_fam_per_track)          # (T_fam,)

                if fam_keep.sum() == 0:
                    fam_loss = L_fam_per_track.mean()
                else:
                    fam_loss = (L_fam_per_track * fam_keep).sum() / fam_keep.sum().clamp(min=eps)

                self.log(
                    f"val/{family}_loss_{species}",
                    fam_loss,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

                # ---- Pearson "clean" (seulement tracks gardées) ----
                keep_indices = (fam_keep > 0.5).nonzero(as_tuple=False).view(-1)
                if keep_indices.numel() > 0:
                    preds_clean = preds_fam[:, keep_indices, :]
                    y_clean  = y_fam[:, keep_indices, :]

                    if fam_mask is not None:
                        mask_clean = fam_mask[:, keep_indices, :]
                        p_clean_flat = preds_clean[mask_clean].reshape(-1).double()
                        y_clean_flat = y_clean[mask_clean].reshape(-1).double()
                    else:
                        p_clean_flat = preds_clean.reshape(-1).double()
                        y_clean_flat = y_clean.reshape(-1).double()

                    if (
                        p_clean_flat.numel() > 1
                        and p_clean_flat.std() > 0
                        and y_clean_flat.std() > 0
                    ):
                        metric = self.val_metrics_multi[family][f"pearson_{species}"]
                        metric.update(p_clean_flat, y_clean_flat)

            valid_pred = preds.reshape(-1)
            valid_lab  = y.reshape(-1)

            if valid_pred.numel() > 0:
                self.val_mse_global[species].update(valid_pred, valid_lab)
                if valid_pred.std() > 0 and valid_lab.std() > 0:
                    self.val_pearson_global[species].update(valid_pred, valid_lab)

        return loss_global


    def on_validation_epoch_end(self):
        # self.val_calls += 1
        print(f"--- Validation epoch end: val_calls = {self.val_calls} ---")
        for family, metrics in self.val_metrics_multi.items():
            for metric_name, metric in metrics.items():
                if getattr(metric, "n_total", 0) > 0:
                    val = metric.compute()
                    self.log(
                        f"val/{family}_{metric_name}",
                        val,
                        prog_bar=False,
                        sync_dist=True,
                    )
                    metric.reset()
                    
        for species in self.heads:
            mse = self.val_mse_global[species].compute()
            self.log(f"val/mse_{species}", mse, prog_bar=True)
            self.val_mse_global[species].reset()

            metr = self.val_pearson_global[species]
            if getattr(metr, "n_total", 0) > 0:
                r = metr.compute()
                self.log(f"val/pearson_{species}", r, prog_bar=True)
            metr.reset()

        torch.cuda.empty_cache()



    def configure_optimizers(self):
        transformer_params = []
        other_params = []
        for name, param in self.named_parameters():
            if "transformer" in name and param.requires_grad:
                transformer_params.append(param)
           
            elif param.requires_grad:
                other_params.append(param)

        optimizer_grouped_parameters = [
            {"params": transformer_params, "weight_decay": self.weight_decay},
            {"params": other_params, "weight_decay": 0.0},
        ]

        optimizer = optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.hparams.lr,
            betas=(self.adam_beta1, self.adam_beta2),
        )

        train_batches = self.dl_train_lenght // self.batch_size_train
        optimizer_step_per_epoch = math.ceil(
            train_batches / self.accumulate_grad_batches
        )

        num_training_steps = optimizer_step_per_epoch * self.train_params.max_epochs

        if self.scheduler_type == "cosine":
            lr_scheduler = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=num_training_steps,
            )
            scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}

        elif self.scheduler_type == "plateau":
            scheduler = {
                "scheduler": ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=1,
                ),
                "monitor": "val/loss_best_human", 
                "interval": "epoch", 
                "frequency": 1,
            }
        elif self.scheduler_type == "cosinus":
            scheduler = {
                "scheduler": CosineAnnealingLR(optimizer, T_max=num_training_steps),
                "interval": "step",
            }
        elif self.scheduler_type == "onecycle":
            scheduler = {
                "scheduler": OneCycleLR(
                    optimizer,
                    max_lr=self.lr,
                    total_steps=num_training_steps,
                    pct_start=0.1,
                    anneal_strategy="cos",
                    cycle_momentum=False,
                    div_factor=25.0,
                    final_div_factor=1e4,
                ),
                "interval": "step",
            }
        elif self.scheduler_type == "None":
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
    


class FreezeSigmaCallback(pl.Callback):
    """
    Lightning callback that freezes parameters named like "*log_sigma2*" once they stabilize.

    Workflow:
    - After a warmup period, periodically checks max change in log_sigma2.
    - If change stays below `tol` for `patience` consecutive checks, sets requires_grad=False.
    - Useful when sigma/log-variance parameters converge early and you want to stop updating them.
    """
    def __init__(
        self,
        check_every: int = 100,   
        tol: float = 1e-3,         
        patience: int = 3,
        warmup_steps: int = 1000, 
    ):
        super().__init__()
        self.check_every = check_every
        self.tol = tol
        self.patience = patience
        self.warmup_steps = warmup_steps

        self.frozen = False
        self._prev_sigma = None
        self._stable_count = 0

    def _freeze_sigmas(self, trainer, pl_module):
        if self.frozen:
            return
        if trainer.is_global_zero:
            print(f"[FreezeSigmaCallback] Freezing log_sigma2 at step {trainer.global_step}")
        for name, p in pl_module.named_parameters():
            if "log_sigma2" in name:
                p.requires_grad = False
        self.frozen = True

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.frozen:
            return

        step = trainer.global_step

        if step < self.warmup_steps:
            return

        if not hasattr(pl_module, "log_sigma2"):
            return

        with torch.no_grad():
            sigma = pl_module.log_sigma2.detach().clone().cpu()

        if self._prev_sigma is None:
            self._prev_sigma = sigma
            return

        max_diff = (sigma - self._prev_sigma).abs().max().item()
        self._prev_sigma = sigma

        if max_diff < self.tol:
            self._stable_count += 1
        else:
            self._stable_count = 0  

        if trainer.is_global_zero and step % self.check_every == 0:
            print(
                f"[FreezeSigmaCallback] step={step} max_diff={max_diff:.4e} "
                f"stable_count={self._stable_count}"
            )

        if self._stable_count >= self.patience:
            self._freeze_sigmas(trainer, pl_module)


class Modelelightning_finetune(pl.LightningModule):
    """
    LightningModule for finetuning a pretrained FlashZoi backbone with an adapter head.

    Key ideas:
    - Head-adapter model (typically backbone frozen at start).
    - Progressive unfreezing: after N epochs, unfreezes last k transformer blocks + final convs
      and switches to smaller backbone LR (two-stage finetuning).
    - Computes per-track losses and safe Pearson metrics (robust to NaNs/constant vectors).
    - Optimizer: AdamW with parameter groups for head vs backbone and decay/no-decay splits.
    - Scheduler: cosine or one-cycle (or none).
    """
    def __init__(
        self,
        train_params,
        config_mask_map,
        config_mask_labels,
        num_tracks,
        batch_size_train,
        from_scratch,
        scheduler_type,
        accumulate_grad_batches,
        heads,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = float(train_params.lr)
        self.adam_beta1 = float(train_params.adam_beta1)
        self.adam_beta2 = float(train_params.adam_beta2)
        self.weight_decay = float(train_params.weight_decay)
        self.warmup_steps = int(train_params.num_warmups)
        self.dropout_rate = float(train_params.dropout_rate)
        self.index_track = bool(train_params.index_track)
        self.train_params = train_params
        self.config_mask_map = config_mask_map
        self.config_mask_labels = config_mask_labels
        self.num_tracks = num_tracks
        self.batch_size_train = batch_size_train
        self.scheduler_type = scheduler_type
        self.from_scratch = from_scratch
        self.accumulate_grad_batches = accumulate_grad_batches
        self.heads = heads
        self.zero_weight = 0.2
        self._did_align_check = False
        

        # Model

        self.model = load_flashzoi_model_headadapter(
            num_tracks=self.num_tracks,
            dropout_rate=self.dropout_rate,
            from_scratch=self.from_scratch,
        )

        # Loss
        self.loss_fn = PoissonMultinomialLoss(
            poisson_weight=0.2,
            reduction="mean",
            multinomial_axis="length",
            log_input=False,
        )
        self.mse = nn.MSELoss(reduction="none")


        self.val_metrics_multi = nn.ModuleList([
            nn.ModuleDict({
                "pearson_mouse": torchmetrics.PearsonCorrCoef().double(),
                "pearson_human": torchmetrics.PearsonCorrCoef().double(),
            })
            for _ in range(self.num_tracks)
        ])
       
        np.random.seed(42)
       
        self.progressive_cfg = {
            "stage1_head_lr": self.lr,    
            "stage2_head_lr": 5e-4,     
            "stage2_backbone_lr": 1e-4, 
            "unfreeze_k": 8,            
            "warmup_frac": 0.1,       
        }
        self._progressive_stage = 1

    def forward(
        self, x: torch.Tensor, is_human: bool, data_parallel_training: bool = False
    ):
        if len(self.heads) > 1:
            return self.model(
                x,
                is_human=is_human,
                data_parallel_training=data_parallel_training,
            )
        else:
            return self.model(x)

    def _set_requires_grad(self, module: nn.Module, flag: bool) -> None:
        for p in module.parameters():
            p.requires_grad = flag

    def unfreeze_last_transformer_blocks(self, k: int = 1) -> list[str]:
        tr = self.model.borzoi.transformer
        assert isinstance(tr, nn.Sequential) and len(tr) > 0
        k = max(1, min(k, len(tr)))
        unfrozen = []
        for idx in range(len(tr) - k, len(tr)):
            self._set_requires_grad(tr[idx], True)
            unfrozen.append(f"transformer[{idx}]")
        return unfrozen

    def unfreeze_named_modules(self, names: list[str]) -> list[str]:
        b = self.model.borzoi
        unfrozen = []
        for name in names:
            if hasattr(b, name):
                self._set_requires_grad(getattr(b, name), True)
                unfrozen.append(name)
            else:
                print(f"[unfreeze_named_modules] Introuvable: {name}")
        return unfrozen

    def _get_seq_labels(self, data):
        ys = [data[f"labels_{i}"].float() for i in range(self.num_tracks)]
        return torch.stack(ys, dim=-1)  
    

    def _safe_pearson(self, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> torch.Tensor:
        valid = torch.isfinite(x) & torch.isfinite(y)
        x = x[valid].to(torch.float32)
        y = y[valid].to(torch.float32)

        if x.numel() < 2:
            return torch.tensor(0.0, device=device)
        if x.std(unbiased=False) < 1e-6 or y.std(unbiased=False) < 1e-6:
            return torch.tensor(0.0, device=device)

        r = pearson_corrcoef(x, y)
        return torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0).to(device)

    def _weighted_mse_mean(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        
        err2 = F.mse_loss(preds, target, reduction="none")   
        zero_w = self.zero_weight
        w = torch.where(mask, torch.ones_like(err2), torch.full_like(err2, zero_w))
        num = (err2 * w).sum()
        den = w.sum().clamp(min=1e-8)
        return num / den
    
    def _weighted_poisson_multi_mean(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss = poisson_multinomial_loss(preds.permute(0,2,1), target.permute(0,2,1),mask = mask.permute(0,2,1), reduction="mean")   
        # zero_w = self.zero_weight
        # w = torch.where(mask, torch.ones_like(loss), torch.full_like(loss, zero_w))
        # num = (loss * w).sum()
        # den = w.sum().clamp(min=1e-8)
        return loss

    def on_fit_start(self):
        self._progressive_stage = 1
        print("[progressive FT] Stage 1: backbone gelé, head-only.")

    def on_train_epoch_end(self):
        if self._progressive_stage == 1 and self.current_epoch >= 50:
            k = self.progressive_cfg["unfreeze_k"]
            self.unfreeze_last_transformer_blocks(k=k)
            self.unfreeze_named_modules(["final_joined_convs"])

            head_lr = self.progressive_cfg["stage2_head_lr"]
            bb_lr = self.progressive_cfg["stage2_backbone_lr"]

            opt = self.optimizers()
            opts = opt if isinstance(opt, list) else [opt]
            head_param_set = set()
            head_param_set = {id(p) for p in self.model.adapter.parameters()}

            for o in opts:
                for g in o.param_groups:
                    params = g.get("params", [])
                    if params and all(id(p) in head_param_set for p in params):
                        g["lr"] = head_lr
                    else:
                        g["lr"] = bb_lr

            self._progressive_stage = 2
            print(f"[progressive FT] Stage 2: unfreeze k={k} | head lr={head_lr} | backbone lr={bb_lr}")

    # --- Training ----------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        if len(self.heads) > 1:
            species = batch["species"]
            data = batch["batch"]
        else:
            species = self.heads[0]
            data = batch

        is_human = species == "human"

        seq = data["input_oh"].to(torch.float32)
        y   = self._get_seq_labels(data).to(torch.float32)
        m = (y!=0)

        preds = self.forward(seq, is_human=is_human).to(torch.float32)

        fam_losses = []
        for i in range(self.num_tracks):
            loss_i = self._weighted_poisson_multi_mean(
                preds[:,:, i:i+1],
                y[:,:, i:i+1],
                m[:,:, i:i+1]
            )
            self.log(f"train/track_{i}_loss_{species}", loss_i, prog_bar=True, sync_dist=False)
            fam_losses.append(loss_i)

        # Loss globale
        loss = torch.stack(fam_losses).mean()
        self.log("train/loss", loss, on_epoch=True, prog_bar=True, sync_dist=False)
        return loss
    
    # --- Validation --------------------------------------------------------------

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            # Multi-head / espèce
            if len(self.heads) > 1:
                species = batch["species"]
                data = batch["batch"]
            else:
                species = self.heads[0]
                data = batch

            is_human = species == "human"

            seq = data["input_oh"].to(torch.float32)
            y  = self._get_seq_labels(data).to(torch.float32)
            m = (y!=0)      # (B,T,C)

            preds  = self.forward(seq, is_human=is_human).to(torch.float32)
            device = preds.device

            loss = self._weighted_poisson_multi_mean(preds, y, m)
            self.log(f"val/loss_{species}", loss,prog_bar=True, sync_dist=True)

            # --- Loss & Pearson par track ---
            for i in range(self.num_tracks):
                loss_i = self._weighted_mse_mean(
                    preds[:,:, i:i+1],
                    y[:,:, i:i+1],
                    m[:,:, i:i+1]
                )
                self.log(f"val/track_{i}_loss_{species}", loss_i, prog_bar=True, sync_dist=False)

                mask_i = m[..., i]                          #
                p_i = preds[..., i][mask_i].reshape(-1)
                y_i = y[..., i][mask_i].reshape(-1)
                r_i = self._safe_pearson(p_i, y_i, device=device)
                self.log(f"val/track_{i}_pearson_{species}", r_i,prog_bar=True, sync_dist=False)

            # --- Pearson global (safe) ---
            r_global = self._safe_pearson(preds.reshape(-1), y.reshape(-1), device=device)
            self.log(f"val/pearson_{species}", r_global, on_epoch=True, prog_bar=True, sync_dist=True)

        return loss
    
    def configure_optimizers(self):
        head_params = list(self.model.adapter.parameters())

        head_ids = {id(p) for p in head_params}
        backbone_params = [p for _, p in self.model.named_parameters()
                        if p.requires_grad and id(p) not in head_ids]

        head_decay, head_no_decay = [], []
        for p in head_params:
            if not p.requires_grad:
                continue
            if p.ndim == 1:   # bias / LayerNorm/BatchNorm weights 
                head_no_decay.append(p)
            else:
                head_decay.append(p)

        bb_decay, bb_no_decay = [], []
        for p in backbone_params:
            if not p.requires_grad:
                continue
            if p.ndim == 1:
                bb_no_decay.append(p)
            else:
                bb_decay.append(p)

        # --- STAGE 1: backbone gelé (LR=0.0)
        stage1_head_lr = self.progressive_cfg["stage1_head_lr"]
        stage2_head_lr = self.progressive_cfg["stage2_head_lr"]
        stage2_bb_lr = self.progressive_cfg["stage2_backbone_lr"]
        param_groups = []
        if self._progressive_stage == 1:
            if head_decay:
                param_groups.append({"params": head_decay, "lr": stage1_head_lr, "weight_decay": self.weight_decay})
            if head_no_decay:
                param_groups.append({"params": head_no_decay, "lr": stage1_head_lr, "weight_decay": 0.0})
            if bb_decay:
                param_groups.append({"params": bb_decay,  "lr": 0.0, "weight_decay": self.weight_decay})
            if bb_no_decay:
                param_groups.append({"params": bb_no_decay, "lr": 0.0, "weight_decay": 0.0})

        elif self._progressive_stage == 2:
            if head_decay:
                param_groups.append({"params": head_decay, "lr": stage2_head_lr, "weight_decay": self.weight_decay})
            if head_no_decay:
                param_groups.append({"params": head_no_decay, "lr": stage2_head_lr, "weight_decay": 0.0})
            if bb_decay:
                param_groups.append({"params": bb_decay,  "lr": stage2_bb_lr, "weight_decay": self.weight_decay})
            if bb_no_decay:
                param_groups.append({"params": bb_no_decay, "lr": stage2_bb_lr, "weight_decay": 0.0})

        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(self.adam_beta1, self.adam_beta2)
        )

        total_steps = self.trainer.estimated_stepping_batches
        # warmup_steps = max(1, int(self.progressive_cfg["warmup_frac"] * total_steps))
        warmup_steps = 0.05 * total_steps
        steps_per_epoch = self.trainer.num_training_batches

        if self.scheduler_type == "one_cycle":
            sched = OneCycleLR(optimizer,
                        max_lr=self.lr,            
                        total_steps=steps_per_epoch * self.trainer.max_epochs,
                        pct_start=self.progressive_cfg["warmup_frac"],          
                        anneal_strategy="cos",
                        cycle_momentum=False)
        
        if self.scheduler_type == "cosine":
            sched = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        if self.scheduler_type == "None":
            return optimizer
        
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def configure_optimizers_(self):
        head_params = []
        backbone_params = []
        for n,p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (head_params if "adapter" in n else backbone_params).append(p)

        optimizer = torch.optim.AdamW(
            [
            {"params": head_params, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": backbone_params, "lr": 1e-5, "weight_decay": self.weight_decay},
            ],
            betas=(self.adam_beta1, self.adam_beta2),
        )

        steps_per_epoch = self.trainer.num_training_batches
        max_epochs = self.trainer.max_epochs
        num_training_steps = steps_per_epoch * max_epochs
        self.warmups_steps = 0.05 * num_training_steps
    
        if self.scheduler_type == "cosine":
            lr_scheduler = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=num_training_steps,
            )
            scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}

        elif self.scheduler_type == "plateau":
            scheduler = {
                "scheduler": ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=2, verbose=True
                ),
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            }
        elif self.scheduler_type == "cosinus":
            scheduler = {
                "scheduler": CosineAnnealingLR(optimizer, T_max=num_training_steps),
                "interval": "step",
            }
        elif self.scheduler_type == "onecycle":
            scheduler = {
                "scheduler": OneCycleLR(
                    optimizer,
                    max_lr=self.lr,
                    total_steps=num_training_steps,
                    pct_start=0.1,
                    anneal_strategy="cos",
                    cycle_momentum=False,
                    div_factor=25.0,
                    final_div_factor=1e4,
                ),
                "interval": "step",
            }
        elif self.scheduler_type == "None":
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": scheduler}



