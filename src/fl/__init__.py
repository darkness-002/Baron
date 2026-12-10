"""Flower Federated Learning (SuperNode ClientApp & SuperLink ServerApp) for Baron."""

from src.fl.partition import partition_clips
from src.fl.task import get_parameters, set_parameters

__all__ = ["get_parameters", "partition_clips", "set_parameters"]
