#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace autoquest {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;

// Workspace safety bounds matching `autoquest/config.py`
constexpr float kMinX = 0.15f, kMaxX = 0.75f;
constexpr float kMinY = -0.40f, kMaxY = 0.40f;
constexpr float kMinZ = 0.02f, kMaxZ = 0.65f;
constexpr float kMinRoll = -1.5708f, kMaxRoll = 1.5708f;
constexpr float kMinPitch = -1.5708f, kMaxPitch = 1.5708f;
constexpr float kMinYaw = -3.1416f, kMaxYaw = 3.1416f;

// Arm geometry in meters (matches `unity/Scripts/RobotArmController.cs`)
constexpr float kBaseHeight = 0.14f;
constexpr float kUpperArmLen = 0.28f;
constexpr float kForearmLen = 0.26f;
constexpr float kWristOffset = 0.08f;

// Servo joint limits in degrees: [J1_yaw, J2_shoulder, J3_elbow, J4_wrist_pitch, J5_wrist_roll, J6_wrist_yaw, Gripper]
constexpr float kJointMinDeg[7] = {15.0f, 15.0f, 10.0f, 15.0f, 15.0f, 10.0f, 20.0f};
constexpr float kJointMaxDeg[7] = {165.0f, 165.0f, 170.0f, 165.0f, 165.0f, 170.0f, 140.0f};
constexpr float kJointNeutralDeg[7] = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 30.0f};

struct ArmCommandPacket {
    uint64_t seq_id = 0;
    uint64_t timestamp_ms = 0;
    float x = 0.35f;
    float y = 0.0f;
    float z = 0.25f;
    float roll = 0.0f;
    float pitch = 0.20f;
    float yaw = 0.0f;
    float gripper = 0.0f;
    bool is_valid = false;
};

struct JointTargetsDeg {
    float deg[7] = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 30.0f};
};

inline bool read_varint(const uint8_t* data, size_t len, size_t& offset, uint64_t& out_val) {
    out_val = 0;
    uint8_t shift = 0;
    while (offset < len && shift < 64) {
        uint8_t b = data[offset++];
        out_val |= static_cast<uint64_t>(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0U) {
            return true;
        }
        shift += 7;
    }
    return false;
}

inline bool read_float_le(const uint8_t* data, size_t len, size_t& offset, float& out_val) {
    if (offset + 4 > len) {
        return false;
    }
    uint32_t raw = static_cast<uint32_t>(data[offset]) |
                   (static_cast<uint32_t>(data[offset + 1]) << 8U) |
                   (static_cast<uint32_t>(data[offset + 2]) << 16U) |
                   (static_cast<uint32_t>(data[offset + 3]) << 24U);
    offset += 4;
    std::memcpy(&out_val, &raw, sizeof(float));
    return std::isfinite(out_val);
}

/**
 * Decode proto3 `autoquest.control.ArmCommand` wire payload into `ArmCommandPacket`.
 */
inline bool decode_arm_command(const uint8_t* data, size_t len, ArmCommandPacket& out) {
    if (data == nullptr || len == 0) {
        return false;
    }
    out = ArmCommandPacket{};
    size_t offset = 0;
    while (offset < len) {
        uint64_t tag = 0;
        if (!read_varint(data, len, offset, tag)) {
            return false;
        }
        uint32_t field_num = static_cast<uint32_t>(tag >> 3U);
        uint32_t wire_type = static_cast<uint32_t>(tag & 0x07U);

        if (wire_type == 0U) {
            uint64_t val = 0;
            if (!read_varint(data, len, offset, val)) {
                return false;
            }
            switch (field_num) {
                case 1: out.seq_id = val; break;
                case 2: out.timestamp_ms = val; break;
                case 10: out.is_valid = (val != 0U); break;
                default: break;
            }
        } else if (wire_type == 5U) {
            float f = 0.0f;
            if (!read_float_le(data, len, offset, f)) {
                return false;
            }
            switch (field_num) {
                case 3: out.x = f; break;
                case 4: out.y = f; break;
                case 5: out.z = f; break;
                case 6: out.roll = f; break;
                case 7: out.pitch = f; break;
                case 8: out.yaw = f; break;
                case 9: out.gripper = f; break;
                default: break;
            }
        } else {
            return false;
        }
    }
    return true;
}

inline bool validate_and_clamp_pose(ArmCommandPacket& cmd) {
    if (!cmd.is_valid) {
        return false;
    }
    if (!std::isfinite(cmd.x) || !std::isfinite(cmd.y) || !std::isfinite(cmd.z) ||
        !std::isfinite(cmd.roll) || !std::isfinite(cmd.pitch) || !std::isfinite(cmd.yaw) ||
        !std::isfinite(cmd.gripper)) {
        return false;
    }

    cmd.x = std::clamp(cmd.x, kMinX, kMaxX);
    cmd.y = std::clamp(cmd.y, kMinY, kMaxY);
    cmd.z = std::clamp(cmd.z, kMinZ, kMaxZ);
    cmd.roll = std::clamp(cmd.roll, kMinRoll, kMaxRoll);
    cmd.pitch = std::clamp(cmd.pitch, kMinPitch, kMaxPitch);
    cmd.yaw = std::clamp(cmd.yaw, kMinYaw, kMaxYaw);
    cmd.gripper = std::clamp(cmd.gripper, 0.0f, 1.0f);
    return true;
}

/**
 * Analytical 6-DoF IK mapping target pose -> clamped servo degrees [0..180].
 */
inline JointTargetsDeg solve_arm_ik(const ArmCommandPacket& cmd) {
    const float j1_rad = std::atan2(cmd.y, std::max(0.05f, cmd.x));
    const float r_total = std::sqrt(cmd.x * cmd.x + cmd.y * cmd.y);
    const float r_wrist = std::max(0.05f, r_total - kWristOffset * std::cos(cmd.pitch));
    const float z_wrist = (cmd.z - kBaseHeight) + kWristOffset * std::sin(cmd.pitch);

    const float max_reach = (kUpperArmLen + kForearmLen) * 0.99f;
    const float min_reach = std::fabs(kUpperArmLen - kForearmLen) + 0.02f;
    const float d = std::clamp(std::sqrt(r_wrist * r_wrist + z_wrist * z_wrist), min_reach, max_reach);

    const float cos_elbow = std::clamp(
        (kUpperArmLen * kUpperArmLen + kForearmLen * kForearmLen - d * d) /
            (2.0f * kUpperArmLen * kForearmLen),
        -1.0f,
        1.0f
    );
    const float j3_rad = -(kPi - std::acos(cos_elbow));

    const float alpha = std::atan2(z_wrist, r_wrist);
    const float beta = std::acos(std::clamp(
        (kUpperArmLen * kUpperArmLen + d * d - kForearmLen * kForearmLen) / (2.0f * kUpperArmLen * d),
        -1.0f,
        1.0f
    ));
    const float j2_rad = (kPi * 0.5f) - (alpha + beta);
    const float j4_rad = cmd.pitch - (j2_rad + j3_rad);
    const float j5_rad = cmd.roll;
    const float j6_rad = cmd.yaw - j1_rad;

    // Center servo angles around 90 degrees
    const float raw_servo_deg[7] = {
        90.0f + j1_rad * kRadToDeg,
        90.0f + j2_rad * kRadToDeg,
        90.0f + j3_rad * kRadToDeg,
        90.0f + j4_rad * kRadToDeg,
        90.0f + j5_rad * kRadToDeg,
        90.0f + j6_rad * kRadToDeg,
        kJointMinDeg[6] + cmd.gripper * (kJointMaxDeg[6] - kJointMinDeg[6]),
    };

    JointTargetsDeg out;
    for (int i = 0; i < 7; ++i) {
        out.deg[i] = std::clamp(raw_servo_deg[i], kJointMinDeg[i], kJointMaxDeg[i]);
    }
    return out;
}

}  // namespace autoquest
