"""SRSNet model adapters, loaded lazily to keep model variants isolated."""

__all__ = ["SRSNet", "HCSRSNet"]


def __getattr__(name):
    if name == "SRSNet":
        from ts_benchmark.baselines.srsnet.srsnet import SRSNet

        return SRSNet
    if name == "HCSRSNet":
        from ts_benchmark.baselines.srsnet.hcsrsnet import HCSRSNet

        return HCSRSNet
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
