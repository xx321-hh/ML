from ts_benchmark.baselines.deep_forecasting_model_base import (
    DeepForecastingModelBase,
)
from ts_benchmark.baselines.srsnet.models.hcsrsnet_model import HCSRSNetModel
from ts_benchmark.baselines.srsnet.utils.robust_augmentation import (
    corrupt_context,
    selector_robustness_losses,
)
import torch.nn.functional as F


HYPER_PARAMS = {
    "hidden_size": 128,
    "d_model": 512,
    "freq": "h",
    "patch_len": 24,
    "stride": 24,
    "dropout": 0.2,
    "batch_size": 256,
    "lradj": "type1",
    "lr": 0.0001,
    "num_epochs": 100,
    "num_workers": 0,
    "loss": "MSE",
    "patience": 5,
    "subtract_last": False,
    "affine": True,
    "head_mode": "linear",
    "alpha": 2.0,
    "pos": True,
    "horizon_groups": 3,
    "segment_head_mode": "independent",
    "cross_channel_selection": False,
    "counterfactual_weight": 0.05,
    "counterfactual_samples": 2,
    "counterfactual_every": 4,
    "counterfactual_rank_margin": 0.1,
    "counterfactual_utility_deadzone": 1e-5,
    "robust_train_weight": 0.0,
    "robust_train_every": 2,
    "robust_corruption_prob": 0.5,
    "robust_span_len": 24,
    "robust_spike_scale": 4.0,
    "robust_consistency_weight": 0.05,
    "robust_corrupted_mass_weight": 0.05,
    "robust_consistency_temperature": 1.0,
    "robust_eval_corruption": False,
    "robust_val_corruption": False,
    "robust_eval_type": "mixed",
}


class HCSRSNet(DeepForecastingModelBase):
    """Horizon-Conditioned SRSNet; original SRSNet remains unchanged."""

    def __init__(self, **kwargs):
        super().__init__(HYPER_PARAMS, **kwargs)
        self._training_batches = 0
        self._counterfactual_calls = 0
        self._robust_training_batches = 0

    @property
    def model_name(self):
        return "HCSRSNet"

    def _init_model(self):
        return HCSRSNetModel(self.config)

    def validate(self, *args, **kwargs):
        robust_eval_corruption = bool(self.config.robust_eval_corruption)
        self.config.robust_eval_corruption = bool(
            self.config.robust_val_corruption
        )
        try:
            return super().validate(*args, **kwargs)
        finally:
            self.config.robust_eval_corruption = robust_eval_corruption

    def _process(self, input, target, input_mark, target_mark):
        weight = float(self.config.counterfactual_weight)
        interval = int(self.config.counterfactual_every)
        if interval < 1:
            raise ValueError("counterfactual_every must be at least 1")

        robust_weight = float(self.config.robust_train_weight)
        robust_interval = int(self.config.robust_train_every)
        if robust_interval < 1:
            raise ValueError("robust_train_every must be at least 1")
        if robust_weight > 0 and weight > 0:
            raise ValueError(
                "Enable either robust_train_weight or counterfactual_weight, "
                "not both, to keep the experiment interpretable."
            )

        # Validation and inference never use targets for model selection or
        # counterfactual probes.
        if not self.model.training:
            if self.config.robust_eval_corruption:
                corrupted, _ = corrupt_context(
                    input,
                    span_len=int(self.config.robust_span_len),
                    spike_scale=float(self.config.robust_spike_scale),
                    eval_type=self.config.robust_eval_type,
                )
                return {"output": self.model(corrupted)}
            return {"output": self.model(input)}

        if robust_weight > 0:
            self._robust_training_batches += 1
            if self._robust_training_batches % robust_interval != 0:
                return {"output": self.model(input)}

            clean_output, clean_details = self.model.forward_with_details(input)
            corrupted_input, corruption_mask = corrupt_context(
                input,
                span_len=int(self.config.robust_span_len),
                corruption_prob=float(self.config.robust_corruption_prob),
                spike_scale=float(self.config.robust_spike_scale),
            )
            corrupted_output, corrupted_details = (
                self.model.forward_with_details(corrupted_input)
            )

            target_future = target[:, -self.config.horizon :, :]
            corrupted_forecast_loss = self._forecast_loss(
                corrupted_output[:, -self.config.horizon :, :],
                target_future,
            )
            consistency_loss, corrupted_mass_loss = (
                selector_robustness_losses(
                    clean_details["scores"],
                    corrupted_details["scores"],
                    corruption_mask,
                    patch_len=self.config.patch_len,
                    padding=self.model.patch_embedding.padding,
                    temperature=float(
                        self.config.robust_consistency_temperature
                    ),
                )
            )
            additional_loss = (
                robust_weight * corrupted_forecast_loss
                + float(self.config.robust_consistency_weight)
                * consistency_loss
                + float(self.config.robust_corrupted_mass_weight)
                * corrupted_mass_loss
            )
            return {
                "output": clean_output,
                "additional_loss": additional_loss,
            }

        if weight <= 0:
            return {"output": self.model(input)}

        self._training_batches += 1
        if self._training_batches % interval != 0:
            return {"output": self.model(input)}

        group = self._counterfactual_calls % self.model.num_horizon_groups
        self._counterfactual_calls += 1
        output, rank_loss = self.model.forward_with_counterfactual_loss(
            input,
            target,
            group=group,
            num_samples=int(self.config.counterfactual_samples),
            rank_margin=float(self.config.counterfactual_rank_margin),
            utility_deadzone=float(
                self.config.counterfactual_utility_deadzone
            ),
        )
        return {
            "output": output,
            "additional_loss": weight * rank_loss,
        }

    def _forecast_loss(self, output, target):
        if self.config.loss == "MAE":
            return F.l1_loss(output, target)
        if self.config.loss == "MSE":
            return F.mse_loss(output, target)
        return F.huber_loss(output, target, delta=0.5)
