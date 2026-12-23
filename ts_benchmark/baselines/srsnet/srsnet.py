from ts_benchmark.baselines.srsnet.models.srsnet_model import SRSNetModel
from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.srsnet.utils.robust_augmentation import (
    corrupt_context,
)


MODEL_HYPER_PARAMS = {
    "hidden_size": 128,
    "d_model": 512,
    "freq": "h",
    "patch_len": 24,
    "stride": 24,
    "dropout": 0.2,
    "head_dropout": 0.1,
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
    "robust_eval_corruption": False,
    "robust_val_corruption": False,
    "robust_eval_type": "mixed",
    "robust_span_len": 24,
    "robust_spike_scale": 4.0,
}


class SRSNet(DeepForecastingModelBase):
    """
    SRSNet adapter class.

    Attributes:
        model_name (str): Name of the model for identification purposes.
        _init_model: Initializes an instance of the SRSNet.
        _adjust_lr：Adjusts the learning rate of the optimizer based on the current epoch and configuration.
        _process: Executes the model's forward pass and returns the output.
    """

    def __init__(self, **kwargs):
        super(SRSNet, self).__init__(MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "SRSNet"

    def _init_model(self):
        return SRSNetModel(self.config)

    def validate(self, *args, **kwargs):
        robust_eval_corruption = getattr(
            self.config, "robust_eval_corruption", False
        )
        self.config.robust_eval_corruption = bool(
            getattr(self.config, "robust_val_corruption", False)
        )
        try:
            return super().validate(*args, **kwargs)
        finally:
            self.config.robust_eval_corruption = robust_eval_corruption

    def _process(self, input, target, input_mark, target_mark):
        if (
            not self.model.training
            and getattr(self.config, "robust_eval_corruption", False)
        ):
            input, _ = corrupt_context(
                input,
                span_len=int(self.config.robust_span_len),
                spike_scale=float(self.config.robust_spike_scale),
                eval_type=self.config.robust_eval_type,
            )
        output = self.model(input)
        out_loss = {"output": output}
        return out_loss
