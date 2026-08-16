"""live-water-level engine: read a water level off a gauge in an image or video frame.

Public, from-scratch reimplementation. No employer or client data is used anywhere
in this repository.
"""
from .pipeline import process_image, PipelineResult  # noqa: F401
