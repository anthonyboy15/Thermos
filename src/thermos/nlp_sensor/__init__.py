"""Sensores NLP: DeepSeek Radar (OpenCode Go) y ONNX Runtime CPU opcional."""

try:
    from thermos.nlp_sensor.onnx_runner import FrozenONNXSentimentSensor, SentimentOutput
    __all__ = ["FrozenONNXSentimentSensor", "SentimentOutput"]
except ImportError:
    __all__ = []
