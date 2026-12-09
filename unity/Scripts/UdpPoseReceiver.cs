using System;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

namespace AutoQuest.Simulation
{
    /// <summary>
    /// Background UDP listener that decodes incoming proto3 `ArmCommand` packets
    /// (`autoquest/control/arm_command.proto`) and forwards target poses to RobotArmController.
    /// </summary>
    public class UdpPoseReceiver : MonoBehaviour
    {
        [SerializeField] private RobotArmController armController;
        [SerializeField] private int listenPort = 9000;

        public struct DecodedArmCommand
        {
            public ulong SeqId;
            public ulong TimestampMs;
            public float X, Y, Z;
            public float Roll, Pitch, Yaw;
            public float Gripper;
            public bool IsValid;
        }

        private UdpClient _client;
        private Thread _recvThread;
        private volatile bool _running;
        private readonly ConcurrentQueue<DecodedArmCommand> _queue = new ConcurrentQueue<DecodedArmCommand>();

        public ulong LastSeqId { get; private set; }

        private void OnEnable()
        {
            StartReceiver();
        }

        private void OnDisable()
        {
            StopReceiver();
        }

        public void StartReceiver()
        {
            if (_running) return;
            _client = new UdpClient(listenPort);
            _client.Client.ReceiveTimeout = 200;
            _running = true;
            _recvThread = new Thread(ReceiveLoop) { IsBackground = true };
            _recvThread.Start();
        }

        public void StopReceiver()
        {
            _running = false;
            try { _client?.Close(); } catch { /* ignore socket teardown errors */ }
            _recvThread?.Join(500);
            _client = null;
        }

        private void Update()
        {
            if (armController == null) return;

            DecodedArmCommand latest = default;
            bool hasPacket = false;
            while (_queue.TryDequeue(out DecodedArmCommand cmd))
            {
                latest = cmd;
                hasPacket = true;
            }

            if (hasPacket)
            {
                LastSeqId = latest.SeqId;
                armController.SetTargetPose(
                    new Vector3(latest.X, latest.Y, latest.Z),
                    new Vector3(latest.Roll, latest.Pitch, latest.Yaw),
                    latest.Gripper,
                    latest.IsValid
                );
            }
        }

        private void ReceiveLoop()
        {
            IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
            while (_running)
            {
                try
                {
                    byte[] payload = _client.Receive(ref remote);
                    if (TryDecodeProtobuf(payload, out DecodedArmCommand cmd))
                    {
                        _queue.Enqueue(cmd);
                    }
                }
                catch (SocketException)
                {
                    // Timeout or closed socket
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
            }
        }

        /// <summary>
        /// Zero-dependency proto3 wire decoder matching `autoquest/control/arm_command.proto`.
        /// </summary>
        public static bool TryDecodeProtobuf(byte[] data, out DecodedArmCommand cmd)
        {
            cmd = default;
            if (data == null || data.Length == 0) return false;

            int offset = 0;
            while (offset < data.Length)
            {
                if (!TryReadVarint(data, ref offset, out ulong tag)) return false;
                int fieldNumber = (int)(tag >> 3);
                int wireType = (int)(tag & 0x07);

                if (wireType == 0) // Varint
                {
                    if (!TryReadVarint(data, ref offset, out ulong val)) return false;
                    switch (fieldNumber)
                    {
                        case 1: cmd.SeqId = val; break;
                        case 2: cmd.TimestampMs = val; break;
                        case 10: cmd.IsValid = val != 0; break;
                    }
                }
                else if (wireType == 5) // 32-bit float (little-endian)
                {
                    if (offset + 4 > data.Length) return false;
                    float f = BitConverter.ToSingle(data, offset);
                    offset += 4;
                    switch (fieldNumber)
                    {
                        case 3: cmd.X = f; break;
                        case 4: cmd.Y = f; break;
                        case 5: cmd.Z = f; break;
                        case 6: cmd.Roll = f; break;
                        case 7: cmd.Pitch = f; break;
                        case 8: cmd.Yaw = f; break;
                        case 9: cmd.Gripper = f; break;
                    }
                }
                else
                {
                    return false;
                }
            }
            return true;
        }

        private static bool TryReadVarint(byte[] data, ref int offset, out ulong value)
        {
            value = 0;
            int shift = 0;
            while (offset < data.Length && shift < 64)
            {
                byte b = data[offset++];
                value |= (ulong)(b & 0x7F) << shift;
                if ((b & 0x80) == 0) return true;
                shift += 7;
            }
            return false;
        }
    }
}
