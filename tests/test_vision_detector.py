"""
Automated unit tests for Edge Vision FOD & Turnaround Safety Detector.
"""
from app import render_synthetic_airside_frame, SCENE_CONFIGS, HARDWARE_PROFILES

def test_runway_fod_detection():
    scene_key = "Runway 06 Centerline (High-Risk FOD Alert)"
    img, detections, meta = render_synthetic_airside_frame(scene_key, 0.70, "Hailo-8 NPU (Edge Tensor Core)")
    
    assert img.size == (640, 480)
    assert len(detections) >= 2
    fod_items = [d for d in detections if d["Hazard Class"] == "FOD"]
    assert len(fod_items) >= 2
    assert meta["latency_ms"] < 20.0

def test_nominal_clean_taxiway():
    scene_key = "Taxiway Delta (Nominal Airside Clean Surface)"
    img, detections, meta = render_synthetic_airside_frame(scene_key, 0.70, "Raspberry Pi 5 (Direct ONNX-Runtime ARM64)")
    
    assert len(detections) == 0
    assert meta["throughput_fps"] > 20.0

if __name__ == "__main__":
    test_runway_fod_detection()
    test_nominal_clean_taxiway()
    print("All Edge Vision Airside FOD tests passed successfully!")
