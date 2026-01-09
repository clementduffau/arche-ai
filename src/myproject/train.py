import os
os.environ["GENOMEPY_NO_CACHE"] = "1"  # Disable genomepy caching (useful on shared filesystems / reproducibility)

from datetime import datetime
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
import wandb

# DataModules (TFRecord vs bigWig pipeline)
from datamodule_tfrecords import BorzoiDataModule, DataModule_bigWig

# Lightning models + optional callback
from finetune_model_lightning import (
    Modelelightning_tfrecord,
    Modelelightning_finetune,
    Modelelightning_finetune_tfrecord,
    FreezeSigmaCallback,
)

from omegaconf import DictConfig
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy

from torch.utils.data._utils.pin_memory import pin_memory as _orig_pin

# Utility functions: dataset splits, target metadata, partial checkpoint loading, etc.
from utils import (
    compute_family_mapping,
    get_borzoi_targets_df,
    get_borzoi_targets_df_mouse,
    get_fold_data_all,
    load_partial_from_ckpt,
)

# -----------------------------
# Torch performance toggles
# -----------------------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

# Enable Flash/mem-efficient attention paths when available
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)


@hydra.main(config_path="config", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """
    Main training/validation/testing entrypoint (Hydra-driven).

    High-level flow:
    - Read Hydra config (data/model/trainer sections).
    - Build checkpoint/logging callbacks.
    - Branch by dataset mode:
        * tfrecord: build TFRecord splits + BorzoiDataModule + Modelelightning_tfrecord
        * else:    build bigWig DataModule + finetune LightningModule
    - Optionally resume from a checkpoint (partial load).
    - Run trainer.fit / trainer.validate / trainer.test based on cfg_model.mode.
    """
    seed_everything(cfg.get("seed", 42), workers=True)

    cfg_data = cfg.data
    cfg_model = cfg.model
    cfg_trainer = cfg.trainer
    train_params = cfg_model.train_params

    # Output directory for checkpoints (different base path depending on cluster/local config)
    dir_base = (
        f"/lustre/fswork/projects/rech/ilu/uih77ui/checkpoints/"
        f"{cfg_data['mode']}-model/long_run/mask_map_{cfg_model['config_mask_map']}_"
        f"retrain_borzoi_run-{datetime.now().strftime('%d%m')}"
        if cfg.get("config", None) == "jean-zay"
        else f"/data/clement/model_checkpoint_retrain_borzoi/{cfg_data.mode}-model/long_run/mask_{cfg_model.config_mask_map}_"
             f"retrain_borzoi_run-{datetime.now().strftime('%d%m')}_{cfg_model.heads}"
    )

    # Save checkpoint every epoch (keep all epochs + last)
    ckpt_every_epoch = ModelCheckpoint(
        dirpath=dir_base,
        filename="epoch={epoch:03d}",
        mode="min",
        save_top_k=-1,
        save_last=True,
        every_n_epochs=1,
    )

    # Save best checkpoint based on a monitored metric
    ckpt_best = ModelCheckpoint(
        dirpath=dir_base,
        filename="best",
        monitor="val/loss_mouse",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    # Optional W&B logger setup (local mode path)
    if not cfg.get("config", None):
        run_name = (
            f"run-{datetime.now().strftime('%d%m')}_{cfg_data.mode}-fromscratch_{cfg_model.from_scratch}-"
            f"accumulategrad_{cfg_trainer.accumulate_grad_batches}-mask_{cfg_model.config_mask_map}-{cfg_model.heads}"
        )
        wandb_config = cfg.get("wandb", {})
        wandb_logger = None
        if wandb_config.get("use", False):
            wandb_logger = WandbLogger(
                project=wandb_config.get("project", "default"),
                name=run_name,
                tags=wandb_config.get("tags", [cfg_data.mode]),
                log_model=wandb_config.get("log_model", False),
                mode=wandb_config.get("mode", "online"),
            )

    # Common callbacks
    lr_monitor = LearningRateMonitor(logging_interval="step")
    early_stopping = EarlyStopping(
        monitor="val/loss_kendall_human",
        patience=cfg_trainer.patience,
        strict=False,
    )

    # -----------------------------
    # TFRecord pipeline
    # -----------------------------
    if cfg_data.mode == "tfrecord":
        # Build train/val/test file lists (optionally cross-validation, subsets, etc.)
        splits = get_fold_data_all(
            mode_dataset=cfg_data.mode,
            fold_val=cfg_data.fold_val,
            n_folds=cfg_data.n_folds,
            fold_test=cfg_data.fold_test,
            cross_validation=cfg_data.cross_validation,
            train_subset_ratio=cfg_data.train_subset_ratio,
            val_subset_ratio=cfg_data.val_subset_ratio,
            test_subset_ratio=cfg_data.test_subset_ratio,
            tfrecord_base_path=Path(cfg_data.tfrecord_base_path),
            tfrecord_rest_path=Path(cfg_data.tfrecord_rest_path),
            tfrecord_mouse_base_path=Path(cfg_data.tfrecord_mouse_path),
            webdataset_base_path=Path(cfg_data.webdataset_base_path),
            config=cfg.get("config", None),
        )

        # Unpack splits: [human], [mouse]
        train_files, val_files, test_files = splits[0]
        train_mouse_files, val_mouse_files, test_mouse_files = splits[1]

        # Approximate epoch lengths (here: 16 examples per TFRecord shard, by convention)
        dl_train_length = len(train_files) * 16
        dl_val_length = len(val_files) * 16
        dl_test_length = len(test_files) * 16

        dl_train_mouse_length = len(train_mouse_files) * 16
        dl_val_mouse_length = len(val_mouse_files) * 16
        dl_test_mouse_length = len(test_mouse_files) * 16

        # Compute per-epoch batch limits (used with limit_train_batches/limit_val_batches)
        devices_count = len(cfg_trainer.devices)
        train_batches_per_epoch = dl_train_length // (train_params.batch_size_train * devices_count)
        train_batches_mouse_per_epoch = dl_train_mouse_length // (train_params.batch_size_train * devices_count)

        if cfg_trainer.limit_val_batches == 0:
            val_batches_per_epoch = dl_val_length // (train_params.batch_size_val * devices_count)
            val_batches_mouse_per_epoch = dl_val_mouse_length // (train_params.batch_size_val * devices_count)
        else:
            val_batches_per_epoch = cfg_trainer.limit_val_batches
            val_batches_mouse_per_epoch = cfg_trainer.limit_val_batches

        if cfg_trainer.limit_test_batches == 0:
            test_batches_per_epoch = dl_test_length // train_params.batch_size_val
            test_batches_mouse_per_epoch = dl_test_mouse_length // train_params.batch_size_val
        else:
            test_batches_per_epoch = cfg_trainer.limit_test_batches
            test_batches_mouse_per_epoch = cfg_trainer.limit_test_batches

        # Build the TFRecord DataModule
        datamodule = BorzoiDataModule(
            mode=cfg_data.mode,
            batch_size_train=train_params.batch_size_train,
            batch_size_val=train_params.batch_size_val,
            num_workers=cfg_data.num_workers,
            pin_memory=cfg_data.pin_memory,
            persistent_workers=cfg_data.persistent_workers,
            prefetch_factor=cfg_data.prefetch_factor,
            jsonl_dir=cfg_data.jsonl_dir,
            jsonl_mouse_dir=getattr(cfg_data, "jsonl_mouse_dir", None),
            mappability_bw=cfg_data.mappability_bw,
            mappability_mouse_bw=getattr(cfg_data, "mappability_mouse_bw", None),
            tfrecord_shuffle=cfg_data.tfrecord_shuffle,
            tfrecord_buffer_size=cfg_data.tfrecord_buffer_size,
            tfrecord_max_samples=cfg_data.tfrecord_max_samples,
            tfrecord_prefetch=cfg_data.tfrecord_prefetch,
            tfrecord_train_files=[str(p) for p in train_files],
            tfrecord_val_files=[str(p) for p in val_files],
            tfrecord_test_files=[str(p) for p in test_files] if test_files else [],
            tfrecord_train_mouse_files=[str(p) for p in train_mouse_files] if train_mouse_files else [],
            tfrecord_val_mouse_files=[str(p) for p in val_mouse_files] if val_mouse_files else [],
            tfrecord_test_mouse_files=[str(p) for p in test_mouse_files] if test_mouse_files else [],
            augment_rc=cfg_data.augment_rc,
            augment_shift=cfg_data.augment_shift,
            shift_strategy=cfg_data.shift_strategy,
            heads=cfg_model.heads,
        )

        # Load target metadata and compute family-to-track mappings (human/mouse)
        df_targets = get_borzoi_targets_df("human", config=cfg.get("config", None))
        df_targets_mouse = get_borzoi_targets_df_mouse("mouse", config=cfg.get("config", None))
        family_mapping = compute_family_mapping(df_targets)
        family_mapping_mouse = compute_family_mapping(df_targets_mouse)

        # Optional: select subset of track indices (by families or by heuristics)
        include_fams = cfg_model.include_families
        if include_fams:
            families_to_use = [f for f in include_fams if f in family_mapping]
            selected_indices = sorted({idx for fam in families_to_use for idx in family_mapping[fam]})
        elif train_params.select_indices:
            # Example heuristic: take first 16 histone marks (human + mouse)
            histone_df = df_targets[df_targets["assay"] == "chip_histone"]
            selected_marks = sorted(histone_df["mark"].unique())[:16]
            selected_indices = [idx for mark in selected_marks for idx in histone_df[histone_df["mark"] == mark].index.tolist()]

            histone_df_mouse = df_targets_mouse[df_targets_mouse["assay"] == "chip_histone"]
            selected_marks_m = sorted(histone_df_mouse["mark"].unique())[:16]
            selected_indices_mouse = [idx for mark in selected_marks_m for idx in histone_df_mouse[histone_df_mouse["mark"] == mark].index.tolist()]
        else:
            # Default: all tracks across all families (human + mouse)
            selected_indices = sorted({idx for indices in family_mapping.values() for idx in indices})
            selected_indices_mouse = sorted({idx for indices in family_mapping_mouse.values() for idx in indices})

        # Remap family indices after selection (so family mapping matches the model output indexing)
        new_family_mapping = {}
        for fam, indices in family_mapping.items():
            common = [idx for idx in indices if idx in selected_indices]
            if common:
                new_family_mapping[fam] = [selected_indices.index(idx) for idx in common]

        new_family_mapping_mouse = {}
        for fam, indices in family_mapping_mouse.items():
            common = [idx for idx in indices if idx in selected_indices_mouse]
            if common:
                new_family_mapping_mouse[fam] = [selected_indices_mouse.index(idx) for idx in common]

        # If training on full output, disable selection (model handles full track set)
        if not train_params.select_indices and not include_fams:
            selected_indices = None

        # Build Lightning model (TFRecord trainer)
        model = Modelelightning_tfrecord(
            lr=float(train_params.lr),
            train_params=train_params,
            config_mask_map=cfg_model.config_mask_map,
            config_mask_labels=cfg_model.config_mask_labels,
            num_tracks=cfg_model.num_tracks,
            dl_train_lenght=dl_train_length,
            family_mapping=family_mapping,
            family_mapping_mouse=family_mapping_mouse,
            batch_size_train=train_params.batch_size_train,
            from_scratch=cfg_model.from_scratch,
            scheduler_type=cfg_model.scheduler_type,
            accumulate_grad_batches=cfg_trainer.accumulate_grad_batches,
            augment_shift=cfg_data.augment_shift,
            shift_strategy=cfg_data.shift_strategy,
            metric_save=cfg_model.metric_save,
            random_mask_prob=cfg_model.random_mask_prob,
            map_shift=cfg_model.map_shift,
            method_pearson=cfg_model.method_pearson,
            heads=cfg_model.heads,
            selected_indices=selected_indices,
        )

        # Optional callback to freeze sigma-like parameters during training
        freeze_sigma_cb = FreezeSigmaCallback(
            check_every=100,
            tol=1e-4,
            patience=5,
            warmup_steps=1000
        )

        # Build Lightning Trainer (DDP settings + checkpointing + logging)
        trainer = pl.Trainer(
            max_epochs=cfg_trainer.max_epochs,
            accelerator=cfg_trainer.accelerator,
            devices=cfg_trainer.devices,
            precision=cfg_trainer.precision,
            gradient_clip_val=cfg_trainer.gradient_clip_val,
            accumulate_grad_batches=cfg_trainer.accumulate_grad_batches,
            logger=wandb_logger,
            log_every_n_steps=cfg_trainer.log_every_n_steps,
            val_check_interval=cfg_trainer.val_check_interval,
            callbacks=[ckpt_every_epoch, ckpt_best, lr_monitor, early_stopping],
            limit_train_batches=train_batches_per_epoch,
            limit_val_batches=cfg_trainer.limit_val_batches,
            strategy=DDPStrategy(
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
                bucket_cap_mb=50
            ),
            reload_dataloaders_every_n_epochs=1,
            num_sanity_val_steps=0,
        )

    # -----------------------------
    # bigWig pipeline (non-TFRecord)
    # -----------------------------
    else:
        datamodule = DataModule_bigWig(cfg_data, train_params, cfg_model)

        model = Modelelightning_finetune(
            train_params=train_params,
            config_mask_map=cfg_model.config_mask_map,
            config_mask_labels=cfg_model.config_mask_labels,
            num_tracks=cfg_model.num_tracks,
            batch_size_train=train_params.batch_size_train,
            from_scratch=cfg_model.from_scratch,
            scheduler_type=cfg_model.scheduler_type,
            accumulate_grad_batches=cfg_trainer.accumulate_grad_batches,
            heads=cfg_model.heads,
        )

        trainer = pl.Trainer(
            max_epochs=cfg_trainer.max_epochs,
            accelerator=cfg_trainer.accelerator,
            devices=cfg_trainer.devices,
            precision=cfg_trainer.precision,
            gradient_clip_val=cfg_trainer.gradient_clip_val,
            accumulate_grad_batches=cfg_trainer.accumulate_grad_batches,
            logger=wandb_logger,
            log_every_n_steps=cfg_trainer.log_every_n_steps,
            val_check_interval=cfg_trainer.val_check_interval,
            callbacks=[lr_monitor, ckpt_best, early_stopping],
            limit_val_batches=cfg_trainer.limit_val_batches,
            reload_dataloaders_every_n_epochs=0,
        )

    # -----------------------------
    # Optional: partial warm-start from a checkpoint
    # -----------------------------
    if cfg_model.resume_training:
        warm_ckpt = "/home/clement/retrain_borzoi/src/myproject/checkpoints/tfrecord-model/long_run/jean-zay_mask_labels_chip_1107/best-v1.ckpt"
        load_partial_from_ckpt(model, warm_ckpt, ignore_prefixes=("heads.",))

    # -----------------------------
    # Optional: W&B init on cluster config
    # -----------------------------
    if cfg.get("config", None):
        run_name = f"run_resume_{datetime.now().strftime('%d%m_%H%M')}_{cfg_data['mode']}_{cfg_model['config_mask_map']}"
        wandb_logger = None
        if wandb_config.get("wandb", {}).get("use", False) and trainer.is_global_zero:
            run = wandb.init(
                project=wandb_config.get("project", "default"),
                tags=wandb_config.get("tags", [cfg_data["mode"]]),
                mode=wandb_config.get("mode", "online"),
                settings=wandb.Settings(start_method="thread"),
                allow_val_change=True,
            )
            wandb_logger = WandbLogger(experiment=run, log_model=wandb_config.get("log_model", False))
            trainer.logger = wandb_logger

    # -----------------------------
    # Run mode: train / val / test
    # -----------------------------
    if cfg_model.mode == "train":
        trainer.fit(model, datamodule)

    elif cfg_model.mode == "val":
        datamodule.setup(stage="fit")
        trainer.validate(
            model,
            datamodule=datamodule,
            ckpt_path="/home/clement/retrain_borzoi/src/myproject/checkpoints/tfrecord-model/long_run/mask_True_retrain_borzoi_run-0107_single/last-v1.ckpt",
        )

    else:
        datamodule.setup(stage="test")
        trainer.test(
            model,
            datamodule=datamodule,
            ckpt_path="/home/clement/retrain_borzoi/src/myproject/checkpoints/tfrecord-model/long_run/mask_map_True_retrain_borzoi_run-0706/best-v1.ckpt",
        )


if __name__ == "__main__":
    main()
    wandb.finish()  # Ensure the W&B run is properly closed
