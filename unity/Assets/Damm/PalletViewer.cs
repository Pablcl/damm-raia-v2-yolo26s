using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

public sealed class PalletViewer : MonoBehaviour
{
    [Serializable]
    private sealed class Reply
    {
        public string status, mode, error;
        public Frame frame;
    }

    [Serializable]
    private sealed class Frame
    {
        public int number;
        public float time;
        public string jpeg;
        public Marker[] markers;
    }

    [Serializable]
    private sealed class Marker
    {
        public string status;
        public float[] box;
    }

    [SerializeField] private string server = "http://127.0.0.1:8001";
    private string sessionId = "";
    private string message = "Inicia una verificación en Streamlit o React y pega su ID.";
    private Texture2D video, tick, cross;
    private Frame displayed;
    private Coroutine polling;
    private bool trace;

    private void Awake()
    {
        Application.runInBackground = true;
        video = new Texture2D(2, 2, TextureFormat.RGB24, false);
        tick = CreateSymbol(true, new Color32(104, 239, 151, 255));
        cross = CreateSymbol(false, new Color32(255, 103, 113, 255));
    }

    private void Start()
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 0; i + 1 < args.Length; i++)
        {
            if (args[i] == "-dammServer") server = args[i + 1];
            if (args[i] == "-dammSession") sessionId = args[i + 1];
        }
        trace = Array.Exists(args, arg => arg == "-dammTrace");
        if (!string.IsNullOrEmpty(sessionId)) Connect();
    }

    private void OnDestroy()
    {
        Destroy(video);
        Destroy(tick);
        Destroy(cross);
    }

    private void Connect()
    {
        if (polling != null) StopCoroutine(polling);
        polling = null;
        displayed = null;
        if (!Guid.TryParseExact(sessionId.Trim(), "N", out _) ||
            !Uri.TryCreate(server.Trim(), UriKind.Absolute, out Uri origin) ||
            (origin.Scheme != "https" && origin.Scheme != "http"))
        {
            message = "Indica una URL HTTP(S) y un ID de sesión de 32 caracteres.";
            return;
        }

        string url = origin.AbsoluteUri.TrimEnd('/') + "/api/sessions/" + sessionId.Trim() + "/ar";
        polling = StartCoroutine(ReadFrames(url));
    }

    private IEnumerator ReadFrames(string url)
    {
        int after = 0;
        while (true)
        {
            using (var request = UnityWebRequest.Get(url + "?after=" + after))
            {
                request.timeout = 3;
                yield return request.SendWebRequest();
                if (request.result == UnityWebRequest.Result.Success)
                {
                    if (ReadReply(request.downloadHandler.text, ref after)) yield break;
                }
                else
                {
                    displayed = null;
                    after = 0;
                    message = "Error de conexión: " + request.error;
                }
            }

            yield return new WaitForSecondsRealtime(0.15f);
        }
    }

    private bool ReadReply(string json, ref int after)
    {
        try
        {
            var reply = JsonUtility.FromJson<Reply>(json);
            if (reply == null) throw new FormatException("Respuesta vacía.");
            if (reply.frame != null)
            {
                if (!video.LoadImage(Convert.FromBase64String(reply.frame.jpeg)))
                    throw new FormatException("JPEG inválido.");
                displayed = reply.frame;
                after = displayed.number;
                if (trace) Debug.Log($"DAMM frame {after}: {displayed.markers?.Length ?? 0} markers");
            }

            message = reply.mode == "simulation" ? "Simulación · " : "";
            message += reply.status switch
            {
                "starting" => "Preparando vídeo",
                "running" => "Procesando",
                "paused" => "En pausa",
                "stopped" => "Detenido",
                "completed" => "Finalizado",
                "error" => reply.error,
                _ => reply.status
            };

            if (reply.status is "completed" or "stopped" or "error") return true;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException)
        {
            displayed = null;
            after = 0;
            message = "No se pudo leer el fotograma: " + ex.Message;
        }
        return false;
    }

    private void OnGUI()
    {
        GUILayout.BeginArea(new Rect(14, 14, Screen.width - 28, 146));
        GUILayout.Label("DAMM · Verificación visual del palé");
        GUILayout.Label("Servidor FastAPI");
        server = GUILayout.TextField(server);
        GUILayout.Label("ID de la sesión");
        GUILayout.BeginHorizontal();
        sessionId = GUILayout.TextField(sessionId);
        if (GUILayout.Button("Conectar", GUILayout.Width(90))) Connect();
        GUILayout.EndHorizontal();
        GUILayout.Label(displayed == null ? message : $"{message} · Fotograma {displayed.number} · {displayed.time:F2} s");
        GUILayout.EndArea();

        if (displayed == null || Event.current.type != EventType.Repaint || Screen.height < 200) return;
        Rect view = FitVideo(new Rect(14, 164, Screen.width - 28, Screen.height - 178));
        GUI.DrawTexture(view, video);
        if (displayed.markers == null) return;
        float size = Mathf.Clamp(view.height * 0.075f, 20, 52);
        foreach (var marker in displayed.markers)
        {
            if (marker.box == null || marker.box.Length != 4) continue;
            float x = view.x + view.width * (marker.box[0] + marker.box[2]) / 2;
            // Keep the symbol inside its own box, even when crates are stacked.
            float top = view.y + view.height * marker.box[1];
            float height = view.height * (marker.box[3] - marker.box[1]);
            float y = top + Mathf.Min(size * 0.6f, height * 0.35f);
            x = Mathf.Clamp(x - size / 2, view.xMin, view.xMax - size);
            y = Mathf.Clamp(y - size / 2, view.yMin, view.yMax - size);
            GUI.DrawTexture(new Rect(x, y, size, size), marker.status == "correct" ? tick : cross);
        }
    }

    private Rect FitVideo(Rect area)
    {
        float scale = Mathf.Min(area.width / video.width, area.height / video.height);
        float width = video.width * scale, height = video.height * scale;
        return new Rect(area.center.x - width / 2, area.center.y - height / 2, width, height);
    }

    private static Texture2D CreateSymbol(bool correct, Color32 color)
    {
        const int size = 64;
        var texture = new Texture2D(size, size, TextureFormat.RGBA32, false);
        var pixels = new Color32[size * size];
        Vector2 a = correct ? new Vector2(16, 29) : new Vector2(19, 19);
        Vector2 b = correct ? new Vector2(27, 19) : new Vector2(45, 45);
        Vector2 c = correct ? b : new Vector2(19, 45);
        Vector2 d = correct ? new Vector2(48, 44) : new Vector2(45, 19);
        for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++)
        {
            var point = new Vector2(x, y);
            if (SegmentDistance(point, a, b) <= 3.8f || SegmentDistance(point, c, d) <= 3.8f)
                pixels[y * size + x] = color;
            else if ((point - new Vector2(32, 32)).sqrMagnitude <= 29 * 29)
                pixels[y * size + x] = new Color32(19, 24, 29, 235);
        }
        texture.SetPixels32(pixels);
        texture.Apply();
        return texture;
    }

    private static float SegmentDistance(Vector2 point, Vector2 start, Vector2 end)
    {
        Vector2 segment = end - start;
        float t = Mathf.Clamp01(Vector2.Dot(point - start, segment) / segment.sqrMagnitude);
        return (point - (start + t * segment)).magnitude;
    }
}
