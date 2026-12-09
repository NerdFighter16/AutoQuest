using System;
using UnityEngine;

namespace AutoQuest.Simulation
{
    /// <summary>
    /// 6-DoF articulated robot arm controller with analytical planar+wrist IK,
    /// per-joint angular limits, smooth interpolation, and gripper actuation.
    /// </summary>
    public class RobotArmController : MonoBehaviour
    {
        [Header("Joint Transforms (Base -> Wrist)")]
        [SerializeField] private Transform baseYawJoint;      // J1: Y-axis yaw
        [SerializeField] private Transform shoulderPitchJoint; // J2: X-axis pitch
        [SerializeField] private Transform elbowPitchJoint;    // J3: X-axis pitch
        [SerializeField] private Transform wristPitchJoint;    // J4: X-axis pitch
        [SerializeField] private Transform wristRollJoint;     // J5: Z-axis roll
        [SerializeField] private Transform wristYawJoint;      // J6: Y-axis yaw

        [Header("Gripper Fingers")]
        [SerializeField] private Transform leftFinger;
        [SerializeField] private Transform rightFinger;
        [SerializeField] private float maxGripperTravelMeters = 0.04f;

        [Header("Link Lengths (meters)")]
        [SerializeField] private float baseHeight = 0.14f;
        [SerializeField] private float upperArmLength = 0.28f;
        [SerializeField] private float forearmLength = 0.26f;
        [SerializeField] private float wristOffset = 0.08f;

        [Header("Workspace & Motion Limits")]
        [SerializeField] private Vector2 xBounds = new Vector2(0.15f, 0.75f);
        [SerializeField] private Vector2 yBounds = new Vector2(-0.40f, 0.40f);
        [SerializeField] private Vector2 zBounds = new Vector2(0.02f, 0.65f);
        [SerializeField] private float maxLinearSpeed = 0.85f;
        [SerializeField] private float jointSmoothing = 14.0f;

        // Joint limits in degrees: [J1..J6]
        private static readonly Vector2[] JointLimitsDeg = new Vector2[]
        {
            new Vector2(-165f, 165f),
            new Vector2(-85f, 95f),
            new Vector2(-120f, 120f),
            new Vector2(-110f, 110f),
            new Vector2(-165f, 165f),
            new Vector2(-175f, 175f),
        };

        private Vector3 _targetPosition = new Vector3(0.35f, 0.0f, 0.25f);
        private Vector3 _targetRpyRad = new Vector3(0.0f, 0.25f, 0.0f);
        private float _targetGripper = 0.0f;
        private readonly float[] _currentJointDeg = new float[6];
        private readonly float[] _desiredJointDeg = new float[6];

        public Vector3 CurrentPosition => _targetPosition;
        public Vector3 CurrentRpyRad => _targetRpyRad;
        public float CurrentGripper => _targetGripper;
        public bool IsTargetValid { get; private set; } = true;

        private void Awake()
        {
            SolveAndSchedule(_targetPosition, _targetRpyRad, _targetGripper);
        }

        private void Update()
        {
            float alpha = 1f - Mathf.Exp(-jointSmoothing * Time.deltaTime);
            for (int i = 0; i < 6; i++)
            {
                _currentJointDeg[i] = Mathf.LerpAngle(_currentJointDeg[i], _desiredJointDeg[i], alpha);
            }

            ApplyJointTransforms();
            ApplyGripperTransform(alpha);
        }

        /// <summary>
        /// Set the desired 6-DoF end-effector pose in AutoQuest robot frame (meters, radians).
        /// Robot frame: +X forward, +Y left, +Z up.
        /// </summary>
        public void SetTargetPose(Vector3 robotPos, Vector3 rpyRad, float gripper01, bool isValid = true)
        {
            IsTargetValid = isValid;
            if (!isValid)
            {
                return;
            }

            Vector3 clamped = new Vector3(
                Mathf.Clamp(robotPos.x, xBounds.x, xBounds.y),
                Mathf.Clamp(robotPos.y, yBounds.x, yBounds.y),
                Mathf.Clamp(robotPos.z, zBounds.x, zBounds.y)
            );

            float maxStep = maxLinearSpeed * Mathf.Max(Time.deltaTime, 1f / 90f);
            Vector3 delta = clamped - _targetPosition;
            if (delta.magnitude > maxStep)
            {
                clamped = _targetPosition + delta.normalized * maxStep;
            }

            _targetPosition = clamped;
            _targetRpyRad = rpyRad;
            _targetGripper = Mathf.Clamp01(gripper01);

            SolveAndSchedule(_targetPosition, _targetRpyRad, _targetGripper);
        }

        private void SolveAndSchedule(Vector3 pos, Vector3 rpyRad, float gripper01)
        {
            // J1: base yaw in horizontal XY plane
            float j1Rad = Mathf.Atan2(pos.y, Mathf.Max(0.05f, pos.x));

            // Planar radial distance and height for 2-link shoulder-elbow IK
            float rTotal = Mathf.Sqrt(pos.x * pos.x + pos.y * pos.y);
            float rWrist = Mathf.Max(0.05f, rTotal - wristOffset * Mathf.Cos(rpyRad.y));
            float zWrist = (pos.z - baseHeight) + wristOffset * Mathf.Sin(rpyRad.y);

            float dSq = rWrist * rWrist + zWrist * zWrist;
            float maxReach = (upperArmLength + forearmLength) * 0.99f;
            float minReach = Mathf.Abs(upperArmLength - forearmLength) + 0.02f;
            float d = Mathf.Clamp(Mathf.Sqrt(dSq), minReach, maxReach);

            float cosElbow = Mathf.Clamp(
                (upperArmLength * upperArmLength + forearmLength * forearmLength - d * d)
                    / (2f * upperArmLength * forearmLength),
                -1f,
                1f
            );
            float elbowInterior = Mathf.Acos(cosElbow);
            float j3Rad = -(Mathf.PI - elbowInterior);

            float alpha = Mathf.Atan2(zWrist, rWrist);
            float beta = Mathf.Acos(Mathf.Clamp(
                (upperArmLength * upperArmLength + d * d - forearmLength * forearmLength)
                    / (2f * upperArmLength * d),
                -1f,
                1f
            ));
            float j2Rad = (Mathf.PI * 0.5f) - (alpha + beta);

            // Wrist pitch/roll/yaw compensation to match requested end-effector orientation
            float j4Rad = rpyRad.y - (j2Rad + j3Rad);
            float j5Rad = rpyRad.x;
            float j6Rad = rpyRad.z - j1Rad;

            float[] rawDeg = new float[]
            {
                j1Rad * Mathf.Rad2Deg,
                j2Rad * Mathf.Rad2Deg,
                j3Rad * Mathf.Rad2Deg,
                j4Rad * Mathf.Rad2Deg,
                j5Rad * Mathf.Rad2Deg,
                j6Rad * Mathf.Rad2Deg,
            };

            for (int i = 0; i < 6; i++)
            {
                _desiredJointDeg[i] = Mathf.Clamp(rawDeg[i], JointLimitsDeg[i].x, JointLimitsDeg[i].y);
            }
            _targetGripper = Mathf.Clamp01(gripper01);
        }

        private void ApplyJointTransforms()
        {
            if (baseYawJoint != null) baseYawJoint.localRotation = Quaternion.Euler(0f, -_currentJointDeg[0], 0f);
            if (shoulderPitchJoint != null) shoulderPitchJoint.localRotation = Quaternion.Euler(_currentJointDeg[1], 0f, 0f);
            if (elbowPitchJoint != null) elbowPitchJoint.localRotation = Quaternion.Euler(_currentJointDeg[2], 0f, 0f);
            if (wristPitchJoint != null) wristPitchJoint.localRotation = Quaternion.Euler(_currentJointDeg[3], 0f, 0f);
            if (wristRollJoint != null) wristRollJoint.localRotation = Quaternion.Euler(0f, 0f, _currentJointDeg[4]);
            if (wristYawJoint != null) wristYawJoint.localRotation = Quaternion.Euler(0f, -_currentJointDeg[5], 0f);
        }

        private void ApplyGripperTransform(float alpha)
        {
            float halfGap = (1f - _targetGripper) * maxGripperTravelMeters * 0.5f;
            if (leftFinger != null)
            {
                Vector3 lp = leftFinger.localPosition;
                lp.x = Mathf.Lerp(lp.x, -halfGap, alpha);
                leftFinger.localPosition = lp;
            }
            if (rightFinger != null)
            {
                Vector3 rp = rightFinger.localPosition;
                rp.x = Mathf.Lerp(rp.x, halfGap, alpha);
                rightFinger.localPosition = rp;
            }
        }
    }
}
