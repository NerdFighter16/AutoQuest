#include <Arduino.h>
#include <ESP32Servo.h>
#include <WiFi.h>
#include <WiFiUdp.h>

#include "arm_protocol.h"

namespace {

constexpr int kServoPins[7] = {13, 12, 14, 27, 26, 25, 33};  // J1..J6 + Gripper
constexpr uint32_t kControlPeriodUs = 33333;                 // 30 Hz deterministic control loop
constexpr uint32_t kWatchdogHoldMs = 250;                    // Hold position if link stalls > 250 ms
constexpr uint32_t kWatchdogHomeMs = 2500;                   // Return to neutral if link lost > 2.5 s
constexpr float kMaxJointStepDeg = 4.5f;                     // Max joint step per 33.3 ms tick

WiFiUDP g_udp;
Servo g_servos[7];

autoquest::JointTargetsDeg g_current_deg;
autoquest::JointTargetsDeg g_target_deg;
uint64_t g_last_seq_id = 0;
uint32_t g_last_valid_packet_ms = 0;
uint32_t g_last_control_us = 0;
uint32_t g_last_log_ms = 0;
uint32_t g_rx_count = 0;
uint32_t g_rejected_count = 0;
bool g_failsafe_active = true;

void write_servos(const autoquest::JointTargetsDeg& joints) {
    for (int i = 0; i < 7; ++i) {
        g_servos[i].write(static_cast<int>(std::lround(joints.deg[i])));
    }
}

void step_servo_interpolation() {
    for (int i = 0; i < 7; ++i) {
        float err = g_target_deg.deg[i] - g_current_deg.deg[i];
        float step = std::clamp(err, -kMaxJointStepDeg, kMaxJointStepDeg);
        g_current_deg.deg[i] += step;
    }
    write_servos(g_current_deg);
}

void poll_udp_packets() {
    uint8_t buffer[512];
    int packet_size = g_udp.parsePacket();
    while (packet_size > 0) {
        int len = g_udp.read(buffer, sizeof(buffer));
        autoquest::ArmCommandPacket cmd;
        if (len > 0 && autoquest::decode_arm_command(buffer, static_cast<size_t>(len), cmd)) {
            if (cmd.seq_id > g_last_seq_id || g_last_seq_id == 0) {
                if (autoquest::validate_and_clamp_pose(cmd)) {
                    g_target_deg = autoquest::solve_arm_ik(cmd);
                    g_last_seq_id = cmd.seq_id;
                    g_last_valid_packet_ms = millis();
                    g_failsafe_active = false;
                    g_rx_count++;
                } else {
                    g_rejected_count++;
                }
            }
        } else {
            g_rejected_count++;
        }
        packet_size = g_udp.parsePacket();
    }
}

void update_watchdog(uint32_t now_ms) {
    uint32_t age_ms = now_ms - g_last_valid_packet_ms;
    if (age_ms > kWatchdogHomeMs) {
        for (int i = 0; i < 7; ++i) {
            g_target_deg.deg[i] = autoquest::kJointNeutralDeg[i];
        }
        g_failsafe_active = true;
    } else if (age_ms > kWatchdogHoldMs) {
        g_target_deg = g_current_deg;
        g_failsafe_active = true;
    }
}

}  // namespace

void setup() {
    Serial.begin(115200);
    delay(200);

    ESP32PWM::allocateTimer(0);
    ESP32PWM::allocateTimer(1);
    ESP32PWM::allocateTimer(2);
    ESP32PWM::allocateTimer(3);

    for (int i = 0; i < 7; ++i) {
        g_current_deg.deg[i] = autoquest::kJointNeutralDeg[i];
        g_target_deg.deg[i] = autoquest::kJointNeutralDeg[i];
        g_servos[i].setPeriodHertz(50);
        g_servos[i].attach(kServoPins[i], 500, 2500);
    }
    write_servos(g_current_deg);

    WiFi.mode(WIFI_STA);
    WiFi.begin(AUTOQUEST_WIFI_SSID, AUTOQUEST_WIFI_PASS);
    Serial.printf("Connecting to WiFi '%s'", AUTOQUEST_WIFI_SSID);
    while (WiFi.status() != WL_CONNECTED) {
        delay(250);
        Serial.print(".");
    }
    Serial.printf("\nConnected! ESP32 IP: %s\n", WiFi.localIP().toString().c_str());

    g_udp.begin(AUTOQUEST_UDP_PORT);
    Serial.printf("Listening for Protobuf ArmCommand UDP on port %d @ 30 Hz\n", AUTOQUEST_UDP_PORT);

    g_last_valid_packet_ms = millis();
    g_last_control_us = micros();
    g_last_log_ms = millis();
}

void loop() {
    poll_udp_packets();

    const uint32_t now_us = micros();
    if (static_cast<uint32_t>(now_us - g_last_control_us) >= kControlPeriodUs) {
        g_last_control_us += kControlPeriodUs;
        if (static_cast<uint32_t>(now_us - g_last_control_us) > kControlPeriodUs * 2) {
            g_last_control_us = now_us;
        }

        const uint32_t now_ms = millis();
        update_watchdog(now_ms);
        step_servo_interpolation();

        if (now_ms - g_last_log_ms >= 1000) {
            g_last_log_ms = now_ms;
            Serial.printf(
                "[AutoQuest ESP32] rx=%lu rejected=%lu seq=%llu failsafe=%s J1=%.1f J2=%.1f J3=%.1f Grip=%.1f\n",
                static_cast<unsigned long>(g_rx_count),
                static_cast<unsigned long>(g_rejected_count),
                static_cast<unsigned long long>(g_last_seq_id),
                g_failsafe_active ? "ON" : "OFF",
                g_current_deg.deg[0],
                g_current_deg.deg[1],
                g_current_deg.deg[2],
                g_current_deg.deg[6]
            );
        }
    }
}
