using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace AutoQuest.Simulation
{
    /// <summary>
    /// Unity Perception episode logger with domain randomization (lighting, tabletop albedo/texture,
    /// randomized object spawn bounds) that exports RGB frames + poses.json + metadata.json
    /// directly compatible with `autoquest/data/unity_converter.py`.
    /// </summary>
    public class PerceptionEpisodeLogger : MonoBehaviour
    {
        [Header("Capture Settings")]
        [SerializeField] private Camera sensorCamera;
        [SerializeField] private RobotArmController armController;
        [SerializeField] private string outputRoot = "data/raw_unity_logs";
        [SerializeField] private string taskPrompt = "pick up the red cube";
        [SerializeField] private string sceneTag = "unity_tabletop";
        [SerializeField] private int imageWidth = 224;
        [SerializeField] private int imageHeight = 224;
        [SerializeField] private float captureFps = 30f;

        [Header("Domain Randomization Targets")]
        [SerializeField] private Light keyLight;
        [SerializeField] private Renderer tabletopRenderer;
        [SerializeField] private Transform targetObject;
        [SerializeField] private Vector2 spawnXBounds = new Vector2(0.35f, 0.62f);
        [SerializeField] private Vector2 spawnYBounds = new Vector2(-0.22f, 0.22f);
        [SerializeField] private float tableSurfaceY = 0.75f;
        [SerializeField] private Vector2 lightIntensityRange = new Vector2(0.65f, 1.45f);

        private RenderTexture _renderTex;
        private Texture2D _readbackTex;
        private bool _isRecording;
        private int _episodeCounter;
        private int _frameIdx;
        private float _episodeStartTime;
        private float _nextCaptureTime;
        private string _currentEpisodeDir;
        private string _currentEpisodeId;
        private readonly List<string> _poseEntriesJson = new List<string>();

        public bool IsRecording => _isRecording;

        private void Awake()
        {
            _renderTex = new RenderTexture(imageWidth, imageHeight, 24, RenderTextureFormat.ARGB32);
            _readbackTex = new Texture2D(imageWidth, imageHeight, TextureFormat.RGB24, false);
        }

        private void OnDestroy()
        {
            if (_renderTex != null) _renderTex.Release();
            if (_readbackTex != null) Destroy(_readbackTex);
        }

        private void Update()
        {
            if (!_isRecording || Time.time < _nextCaptureTime)
            {
                return;
            }

            _nextCaptureTime += 1f / Mathf.Max(1f, captureFps);
            StartCoroutine(CaptureFrameEndOfFrame());
        }

        /// <summary>
        /// Randomize scene lighting, tabletop albedo, and object placement, then begin recording.
        /// </summary>
        public void StartEpisode(string promptOverride = null)
        {
            if (_isRecording)
            {
                StopEpisode(success: true);
            }

            ApplyDomainRandomization();

            _currentEpisodeId = $"episode_{_episodeCounter:D4}";
            _episodeCounter++;
            _currentEpisodeDir = Path.Combine(outputRoot, _currentEpisodeId);
            Directory.CreateDirectory(Path.Combine(_currentEpisodeDir, "frames"));

            if (!string.IsNullOrEmpty(promptOverride))
            {
                taskPrompt = promptOverride;
            }

            _poseEntriesJson.Clear();
            _frameIdx = 0;
            _episodeStartTime = Time.time;
            _nextCaptureTime = Time.time;
            _isRecording = true;
        }

        public void StopEpisode(bool success = true)
        {
            if (!_isRecording)
            {
                return;
            }

            _isRecording = false;
            WriteEpisodeFiles(success);
        }

        public void ApplyDomainRandomization()
        {
            if (keyLight != null)
            {
                keyLight.intensity = UnityEngine.Random.Range(lightIntensityRange.x, lightIntensityRange.y);
                keyLight.color = Color.Lerp(
                    new Color(1.0f, 0.92f, 0.84f),
                    new Color(0.88f, 0.95f, 1.0f),
                    UnityEngine.Random.value
                );
                keyLight.transform.rotation = Quaternion.Euler(
                    UnityEngine.Random.Range(35f, 75f),
                    UnityEngine.Random.Range(-60f, 60f),
                    0f
                );
            }

            if (tabletopRenderer != null && tabletopRenderer.material != null)
            {
                float gray = UnityEngine.Random.Range(0.45f, 0.85f);
                tabletopRenderer.material.color = new Color(
                    gray + UnityEngine.Random.Range(-0.05f, 0.05f),
                    gray + UnityEngine.Random.Range(-0.05f, 0.05f),
                    gray + UnityEngine.Random.Range(-0.05f, 0.05f)
                );
            }

            if (targetObject != null)
            {
                float rx = UnityEngine.Random.Range(spawnXBounds.x, spawnXBounds.y);
                float ry = UnityEngine.Random.Range(spawnYBounds.x, spawnYBounds.y);
                Vector3 unityLocal = QuestTeleopBridge.RobotToUnityPosition(new Vector3(rx, ry, 0f));
                targetObject.localPosition = new Vector3(unityLocal.x, tableSurfaceY, unityLocal.z);
                targetObject.localRotation = Quaternion.Euler(0f, UnityEngine.Random.Range(0f, 360f), 0f);
            }
        }

        private IEnumerator CaptureFrameEndOfFrame()
        {
            yield return new WaitForEndOfFrame();
            if (!_isRecording || sensorCamera == null || armController == null)
            {
                yield break;
            }

            RenderTexture prevTarget = sensorCamera.targetTexture;
            RenderTexture prevActive = RenderTexture.active;

            sensorCamera.targetTexture = _renderTex;
            sensorCamera.Render();
            RenderTexture.active = _renderTex;

            _readbackTex.ReadPixels(new Rect(0, 0, imageWidth, imageHeight), 0, 0);
            _readbackTex.Apply(false);

            sensorCamera.targetTexture = prevTarget;
            RenderTexture.active = prevActive;

            string relFrame = $"frames/frame_{_frameIdx:D4}.png";
            string fullFramePath = Path.Combine(_currentEpisodeDir, relFrame);
            File.WriteAllBytes(fullFramePath, _readbackTex.EncodeToPNG());

            Vector3 p = armController.CurrentPosition;
            Vector3 r = armController.CurrentRpyRad;
            float g = armController.CurrentGripper;
            double tsMs = (Time.time - _episodeStartTime) * 1000.0;

            _poseEntriesJson.Add(string.Format(
                CultureInfo.InvariantCulture,
                "  {{\"frame_idx\": {0}, \"timestamp_ms\": {1:F3}, \"filename\": \"{2}\", " +
                "\"pose_6dof\": [{3:F6}, {4:F6}, {5:F6}, {6:F6}, {7:F6}, {8:F6}], \"gripper\": {9:F6}}}",
                _frameIdx, tsMs, relFrame.Replace("\\", "/"), p.x, p.y, p.z, r.x, r.y, r.z, g
            ));
            _frameIdx++;
        }

        private void WriteEpisodeFiles(bool success)
        {
            string metaJson = string.Format(
                CultureInfo.InvariantCulture,
                "{{\n  \"episode_id\": \"{0}\",\n  \"prompt\": \"{1}\",\n  \"scene\": \"{2}\",\n" +
                "  \"fps\": {3},\n  \"success\": {4}\n}}\n",
                _currentEpisodeId,
                taskPrompt.Replace("\"", "\\\""),
                sceneTag,
                Mathf.RoundToInt(captureFps),
                success ? "true" : "false"
            );
            File.WriteAllText(Path.Combine(_currentEpisodeDir, "metadata.json"), metaJson, Encoding.UTF8);

            string posesJson = "[\n" + string.Join(",\n", _poseEntriesJson) + "\n]\n";
            File.WriteAllText(Path.Combine(_currentEpisodeDir, "poses.json"), posesJson, Encoding.UTF8);
        }
    }
}
