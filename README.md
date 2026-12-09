# AutoQuest: On-Device Deep Learning for Real-Time Robotic Perception

**AutoQuest** is a machine learning-centric project that demonstrates an end-to-end pipeline for training and deploying a high-performance object detection model on edge hardware (Meta Quest 3S). The core of this project is a custom-trained YOLOv10 model that performs real-time inference on the device's live camera feed, enabling advanced robotic perception and servoing tasks.

This repository showcases a complete workflow, from synthetic data generation and model optimization to on-device deployment and real-time communication, highlighting modern techniques in applied deep learning.

## Core ML Architecture

The system is designed as a robust machine learning pipeline, optimized for performance and accuracy on a resource-constrained mobile device.

```mermaid
graph TD
    subgraph Data & Training Pipeline (Offline)
        A[Unity Perception Toolkit] --> B(Synthetic Dataset Generation);
        B -- Domain Randomization --> C{10,000+ Labeled Images};
        C --> D[YOLOv10n Model Training];
        D -- Transfer Learning & Fine-Tuning --> E[Optimized ONNX Model];
    end

    subgraph Inference Pipeline (On-Device @ 45 FPS)
        F[Live Passthrough Camera] --> G{Unity AI Inference Engine};
        E --> G;
        G --> H[2D Object Detections (Bounding Boxes)];
        I[Depth Sensor] --> J{3D Pose Estimation};
        H --> J;
        J --> K[6DoF Object Poses];
    end

    subgraph Robot Controller
        L(NetworkTables Server) --> M[Navigation & Control Logic];
    end

    K -- Protobuf over Wi-Fi --> L;
```

1.  **Synthetic Data Generation:** A key innovation of this project is the creation of a large-scale, high-quality dataset using the **Unity Perception Package**. By applying techniques like **domain randomization** (varying lighting, textures, and camera angles), we generated over 10,000 synthetic images with perfect, pixel-accurate ground-truth labels for 31 object classes. This approach eliminates the need for manual data labeling and produces a robust dataset for training.

2.  **Model Training and Optimization:** We employed **transfer learning** to fine-tune a **YOLOv10n** model on our custom dataset. The model was trained using PyTorch and the `ultralytics` library, achieving **92.5% mAP** (mean Average Precision). The final model was converted to the **ONNX** format for cross-platform, high-performance inference.

3.  **On-Device Inference:** The optimized ONNX model is deployed directly to the Meta Quest 3S and runs on the **Unity AI Inference Engine**. This allows for real-time object detection on the live passthrough camera feed, achieving a consistent **45 FPS**.

4.  **3D Pose Estimation:** For each 2D bounding box predicted by the model, we use the Quest's Depth API to retrieve a depth value. This, combined with the camera's intrinsic parameters, allows us to project the 2D detection into 3D space and calculate the object's full 6DoF pose.

5.  **Low-Latency Communication:** All pose data is serialized using a custom **Protobuf** schema and broadcast over the network via NetworkTables, ensuring efficient and reliable communication with the robot controller.

## Key Machine Learning Features

*   **End-to-End ML Pipeline:** From synthetic data generation to on-device deployment, this project covers the full lifecycle of a modern deep learning product.
*   **High-Performance Edge AI:** Demonstrates the successful deployment of a sophisticated object detection model on a resource-constrained mobile device, achieving real-time performance.
*   **Data Engineering:** Leveraged synthetic data and domain randomization to create a high-quality, large-scale dataset for model training.
*   **Model Optimization:** Utilized transfer learning and fine-tuning to achieve state-of-the-art accuracy with a lightweight model (YOLOv10n).

## Technology Stack

*   **Hardware:** Meta Quest 3S, Raspberry Pi 3B
*   **Core Engine:** Unity 6
*   **Primary Languages:** Python, C#
*   **Key ML Frameworks & Libraries:**
    *   **PyTorch:** For model training and experimentation.
    *   **Ultralytics:** YOLO model training and validation.
    *   **Unity AI Inference Engine:** For on-device ONNX model execution.
    *   **Unity Perception Package:** For synthetic data generation.
*   **Data Formats:** ONNX, Protocol Buffers

## Project Structure

*   **/AI_Model:** Contains all ML-related assets, including training scripts, notebooks, and dataset samples.
*   **/UnityProject:** Contains the main Unity application, responsible for running the inference engine and the on-device perception pipeline.
*   **/RobotController:** Holds the Python server code for receiving the model's output and controlling the robot.
*   **/docs:** Project architecture and design documentation.

This project serves as a powerful demonstration of how modern deep learning techniques can be applied to solve real-world robotics and perception challenges on edge devices.
## Deployment & Environment Setup
- Added Unity Perception, Sentis, and Meta XR package manifests (Packages/manifest.json) and Python dependencies (equirements.txt).
