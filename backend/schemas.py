"""Pydantic response schemas for the FastAPI backend."""

from typing import Dict, List, Optional
from pydantic import BaseModel


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    color: str


class ImageDetectionResponse(BaseModel):
    history_id: int
    model_mode: str
    model_name: str
    filename: str
    image_width: int
    image_height: int
    confidence_threshold: float
    total_objects: int
    class_counts: Dict[str, int]
    detections: List[DetectionItem]
    inference_time_ms: float
    output_url: str


class VideoDetectionResponse(BaseModel):
    history_id: int
    model_mode: str
    model_name: str
    filename: str
    confidence_threshold: float
    frames_processed: int
    fps: float
    duration_seconds: float
    width: int
    height: int
    total_detections_sum: int
    peak_objects_in_frame: int
    unique_classes_detected: int
    class_counts: Dict[str, int]
    inference_time_ms: float
    output_url: str
    thumbnail_url: Optional[str] = None
    transcoded_h264: bool


class FrameDetectionResponse(BaseModel):
    model_mode: str
    model_name: str
    frame_width: int
    frame_height: int
    total_objects: int
    class_counts: Dict[str, int]
    detections: List[DetectionItem]
    inference_time_ms: float
