using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.XR;

namespace AutoQuest.Simulation
{
    /// <summary>
    /// Captures Meta Quest right-controller (or XR hand) 6-DoF delta poses and trigger grip,
    /// maps Unity's left-handed frame into AutoQuest's right-handed robot frame,
    /// drives RobotArmController, and renders a live VR HUD overlay.
    /// </summary>
    public class QuestTeleopBridge : MonoBehaviour
    {
        [Header("Dependencies")]
        [SerializeField] private RobotArmController armController;
        [SerializeField] private Transform controllerAnchor;
        [SerializeField] private Transform robotBaseOrigin;

        [Header("Teleop Scaling & Clutch")]
        [SerializeField] private float positionScale = 1.0f;
        [SerializeField] private XRNode handNode = XRNode.RightHand;
        [SerializeField] private bool requireGripClutch = true;

        [Header("VR HUD Overlay (Optional)")]
        [SerializeField] private Text hudStatusText;

        private bool _clutchActive;
        private Vector3 _anchorStartRobot;
        private Vector3 _controllerStartLocal;
        private Quaternion _controllerStartRot = Quaternion.identity;
        private Vector3 _armStartRpy;
        private float _latestGripper;

        private readonly List<InputDevice> _devices = new List<InputDevice>();

        public bool IsClutchActive => _clutchActive;

        private void Update()
        {
            if (armController == null)
            {
                return;
            }

            InputDevices.GetDevicesAtXRNode(handNode, _devices);
            bool hasDevice = _devices.Count > 0 && _devices[0].isValid;

            Vector3 ctrlPos = Vector3.zero;
            Quaternion ctrlRot = Quaternion.identity;
            float triggerVal = _latestGripper;
            bool gripPressed = !requireGripClutch;

            if (hasDevice)
            {
                InputDevice dev = _devices[0];
                dev.TryGetFeatureValue(CommonUsages.devicePosition, out ctrlPos);
                dev.TryGetFeatureValue(CommonUsages.deviceRotation, out ctrlRot);
                dev.TryGetFeatureValue(CommonUsages.trigger, out triggerVal);
                if (requireGripClutch)
                {
                    dev.TryGetFeatureValue(CommonUsages.gripButton, out gripPressed);
                }
            }
            else if (controllerAnchor != null)
            {
                // Fallback for Unity Editor keyboard/mouse Play Mode testing without headset
                Transform refOrigin = robotBaseOrigin != null ? robotBaseOrigin : transform;
                ctrlPos = refOrigin.InverseTransformPoint(controllerAnchor.position);
                ctrlRot = Quaternion.Inverse(refOrigin.rotation) * controllerAnchor.rotation;
                gripPressed = !requireGripClutch || Input.GetKey(KeyCode.Space);
                triggerVal = Input.GetKey(KeyCode.G) ? 1.0f : 0.0f;
            }

            _latestGripper = Mathf.Clamp01(triggerVal);

            if (gripPressed && !_clutchActive)
            {
                _clutchActive = true;
                _anchorStartRobot = armController.CurrentPosition;
                _armStartRpy = armController.CurrentRpyRad;
                _controllerStartLocal = ctrlPos;
                _controllerStartRot = ctrlRot;
            }
            else if (!gripPressed && _clutchActive)
            {
                _clutchActive = false;
            }

            if (_clutchActive)
            {
                Vector3 unityDelta = (ctrlPos - _controllerStartLocal) * positionScale;
                Vector3 robotDelta = UnityToRobotPosition(unityDelta);
                Vector3 targetPos = _anchorStartRobot + robotDelta;

                Quaternion relRot = ctrlRot * Quaternion.Inverse(_controllerStartRot);
                Vector3 deltaRpy = UnityToRobotEulerRad(relRot);
                Vector3 targetRpy = _armStartRpy + deltaRpy;

                armController.SetTargetPose(targetPos, targetRpy, _latestGripper, isValid: true);
            }

            UpdateHudOverlay(hasDevice);
        }

        /// <summary>
        /// Convert Unity left-handed (+X right, +Y up, +Z forward) to AutoQuest (+X forward, +Y left, +Z up).
        /// </summary>
        public static Vector3 UnityToRobotPosition(Vector3 unityVec)
        {
            return new Vector3(unityVec.z, -unityVec.x, unityVec.y);
        }

        /// <summary>
        /// Convert AutoQuest (+X forward, +Y left, +Z up) back to Unity (+X right, +Y up, +Z forward).
        /// </summary>
        public static Vector3 RobotToUnityPosition(Vector3 robotVec)
        {
            return new Vector3(-robotVec.y, robotVec.z, robotVec.x);
        }

        private static Vector3 UnityToRobotEulerRad(Quaternion q)
        {
            Vector3 e = q.eulerAngles;
            float rx = WrapAngleRad(e.z * Mathf.Deg2Rad);
            float ry = WrapAngleRad(e.x * Mathf.Deg2Rad);
            float rz = WrapAngleRad(-e.y * Mathf.Deg2Rad);
            return new Vector3(rx, ry, rz);
        }

        private static float WrapAngleRad(float angle)
        {
            while (angle > Mathf.PI) angle -= 2f * Mathf.PI;
            while (angle < -Mathf.PI) angle += 2f * Mathf.PI;
            return angle;
        }

        private void UpdateHudOverlay(bool headsetConnected)
        {
            if (hudStatusText == null)
            {
                return;
            }

            Vector3 p = armController.CurrentPosition;
            hudStatusText.text =
                $"AutoQuest Teleop | XR={(headsetConnected ? "Quest" : "Editor")} | " +
                $"Clutch={(_clutchActive ? "ENGAGED" : "IDLE")}\n" +
                $"EE XYZ: ({p.x:F3}, {p.y:F3}, {p.z:F3}) m | Grip={_latestGripper:F2}";
        }
    }
}
