# Edge-Vision Airside FOD and Turnaround Safety Detector

An ultra-low-latency computer vision edge pipeline engineered for real-time runway/taxiway Foreign Object Debris (FOD) detection, apron ground support equipment (GSE) verification, and turnaround safety monitoring. The system is designed for deployment via Docker and ONNX-Runtime / TensorFlow Lite on embedded silicon (e.g., Raspberry Pi with Hailo NPU / ARM64 architectures).

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://scalstein-airside-fod-detector.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Docker Deployable](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 1. Operational Context and Problem Statement
Foreign Object Debris (FOD) on airside movement areas poses a severe multi-billion-dollar hazard to commercial aviation (e.g., jet engine ingestion, tire blowouts, airframe puncture). Furthermore, apron turnaround operations require strict adherence to ground safety standards (e.g., wheel chocks in place, GSE clearance, marshaller presence) in compliance with **ICAO Annex 14** and **Doc 9137 (Airport Services Manual)**.

This system provides an end-to-end edge AI architecture:
* **Runway & Taxiway FOD Detection:** Identifies metallic parts, loose fasteners, tire rubber fragments, and tools at low inference latency.
* **Apron Marshalling & Turnaround Audit:** Verifies nose-gear wheel chocks, pushback tug engagement, and personnel high-visibility compliance.
* **Embedded Edge Optimization:** Quantized INT8 / FP16 model pipelines benchmarked across Hailo-8 NPU, Raspberry Pi 5 ARM64, and NVIDIA Jetson platforms.

---

## 2. Mathematical Formulation and Computer Vision Pipeline

### A. Bounding Box Regression & Non-Maximum Suppression (NMS)
Given predicted bounding boxes $B_i$ and confidence scores $s_i$:

$$\text{IoU}(B_1, B_2) = \frac{\text{Area}(B_1 \cap B_2)}{\text{Area}(B_1 \cup B_2)}$$

Boxes with $\text{IoU} > \theta_{\text{IoU}}$ are suppressed to eliminate duplicate spatial detections.

### B. Edge Inference Latency & Power Efficiency
$$\text{Throughput (FPS)} = \frac{1000}{\text{Preprocess (ms)} + \text{Inference (ms)} + \text{Postprocess (ms)}}$$

$$\text{Energy per Frame } (J) = \frac{\text{Power Consumption (Watts)}}{\text{FPS}}$$

---

## 3. Repository Architecture

```text
airside-fod-turnaround-vision-detector/
├── app.py                     # Self-contained Streamlit application & vision dashboard
├── requirements.txt           # Production dependencies
├── Dockerfile                 # ARM64 / x86 containerized deployment
├── .gitignore
├── README.md
└── tests/
    └── test_vision_detector.py # Automated pytest verification test suite
