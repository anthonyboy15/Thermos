"""Sensor NLP congelado sobre ONNX Runtime CPU (sin PyTorch ni acceso a red/broker)."""

from thermos.nlp_sensor.onnx_runner import FrozenONNXSentimentSensor, SentimentOutput

__all__ = ["FrozenONNXSentimentSensor", "SentimentOutput"]
