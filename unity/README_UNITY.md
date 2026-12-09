# AutoQuest Unity 3D & Meta Quest VR Setup

This folder contains the C# simulation, Meta Quest VR teleoperation, Unity Perception dataset logging, and live UDP visualization scripts for **AutoQuest v2**.

## Scene Hierarchy

```text
AutoQuestScene
├── Directional Light               -> Assign to PerceptionEpisodeLogger.keyLight
├── Tabletop                        -> Assign MeshRenderer to PerceptionEpisodeLogger.tabletopRenderer
├── TargetObject (Cube / Block)     -> Assign Transform to PerceptionEpisodeLogger.targetObject
├── RobotArmRoot                    -> Attach RobotArmController
│   ├── BaseYaw (J1)
│   │   └── ShoulderPitch (J2)
│   │       └── ElbowPitch (J3)
│   │           └── WristPitch (J4)
│   │               └── WristRoll (J5)
│   │                   └── WristYaw (J6)
│   │                       ├── LeftFinger
│   │                       └── RightFinger
├── SensorCamera (224x224)          -> Assign to PerceptionEpisodeLogger.sensorCamera
├── XR Origin (Meta Quest Rig)      -> RightHand Controller -> QuestTeleopBridge
└── PolicyUdpListener               -> Attach UdpPoseReceiver (port 9000)
```

## Component Guide

1. **`RobotArmController.cs`**
   - Implements analytical 6-DoF inverse kinematics (`baseYaw` → `wristYaw`) with clamped workspace bounds (`X: [0.15, 0.75]`, `Y: [-0.40, 0.40]`, `Z: [0.02, 0.65]`) and joint angle limits.
   - Coordinate frame matches Python/ESP32: `+X` forward, `+Y` left, `+Z` up (meters & radians).

2. **`QuestTeleopBridge.cs`**
   - Reads Meta Quest XR `CommonUsages` (`devicePosition`, `deviceRotation`, `trigger`, `gripButton`) on `XRNode.RightHand`.
   - Hold the **Grip** button to engage the teleop clutch and move relative to the current end-effector pose; squeeze the **Trigger** to actuate the gripper `[0.0, 1.0]`.
   - Falls back to `controllerAnchor` + `Space` (clutch) / `G` (grip) in Unity Editor Play Mode when no headset is attached.

3. **`PerceptionEpisodeLogger.cs`**
   - Randomizes key light intensity/color/angle, tabletop albedo, and target object spawn position/yaw on `StartEpisode()`.
   - Captures `224x224` RGB PNG frames (`frames/frame_XXXX.png`), `poses.json`, and `metadata.json` at `30 FPS`.
   - Output directory (`data/raw_unity_logs`) can be converted directly with:
     ```bash
     python scripts/convert_unity_episodes.py --raw-dir data/raw_unity_logs --out-dir data/processed
     ```

4. **`UdpPoseReceiver.cs`**
   - Listens on UDP port `9000` and decodes `autoquest/control/arm_command.proto` (`ArmCommand`) wire packets directly in C# with zero external protobuf DLLs.
   - Test live visualization from Python via:
     ```bash
     python scripts/run_realtime_udp.py --target-ip 127.0.0.1 --port 9000 --frames 300
     ```
