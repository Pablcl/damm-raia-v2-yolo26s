import { useEffect, useRef, useState } from "react";
import { request, post, upload } from "./api";
import type { Model, Order, Product, Snapshot, Video } from "./types";

export const defaultROI: [number, number][] = [
  [0.12, 0.22],
  [0.88, 0.22],
  [0.95, 0.94],
  [0.05, 0.94],
];

/** Session state stays outside the presentation components. REST commands and
 * streamed snapshots continue to use the existing processing backend. */
export function useVerification() {
  const [model, setModel] = useState<Model>();
  const [products, setProducts] = useState<Product[]>([]);
  const [config, setConfig] = useState<Record<string, number>>({});
  const mode = "real" as const;
  const [order, setOrder] = useState<Order>();
  const [orderName, setOrderName] = useState("");
  const [video, setVideo] = useState<Video>();
  const [roi, setRoi] = useState<[number, number][]>(defaultROI);
  const [editing, setEditing] = useState(false);
  const [roiReady, setRoiReady] = useState(false);
  const [orderChecked, setOrderChecked] = useState(false);
  const [session, setSession] = useState<Snapshot>();
  const [sid, setSid] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const socket = useRef<WebSocket | null>(null);
  const previousROI = useRef({ points: defaultROI, ready: false });
  const active =
    !!sid &&
    (!session || ["starting", "running", "paused"].includes(session.status));
  const locked = !!sid || !!busy;

  async function perform(name: string, task: () => Promise<void>) {
    setBusy(name);
    setError("");
    try {
      await task();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }
  function refreshModel() {
    return perform("model", async () =>
      setModel(await request<Model>("/model")),
    );
  }
  useEffect(() => {
    void refreshModel();
    request<{ products: Product[]; counting: Record<string, number> }>(
      "/config",
    )
      .then((c) => {
        setProducts(c.products);
        setConfig(c.counting);
      })
      .catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (!sid) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    function connect() {
      const ws = new WebSocket(
        `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/sessions/${sid}/ws`,
      );
      socket.current = ws;
      ws.onmessage = (e) => {
        if (alive) setSession(JSON.parse(e.data));
      };
      ws.onclose = (e) => {
        if (!alive) return;
        if (e.code === 1008) {
          setError(
            "El servidor se ha reiniciado. Carga el vídeo de nuevo para continuar.",
          );
          setSid("");
          setSession(undefined);
          setVideo(undefined);
          setRoiReady(false);
          return;
        }
        timer = setTimeout(connect, 1500);
      };
    }
    connect();
    return () => {
      alive = false;
      clearTimeout(timer);
      socket.current?.close();
    };
  }, [sid]);
  function loadOrder(file: File) {
    return perform("order", async () => {
      const parsed = await upload<Order>("/orders", file);
      setOrder(parsed);
      setOrderName(file.name);
      setOrderChecked(false);
    });
  }
  function loadExample(number = 1) {
    return perform("example", async () => {
      setOrder(await request<Order>(`/example?number=${number}`));
      setOrderName(`Ejemplo ${number}`);
      setOrderChecked(false);
    });
  }
  function loadVideo(file: File) {
    return perform("video", async () => {
      setVideo(await upload<Video>("/videos", file));
      setRoi(defaultROI);
      setRoiReady(false);
      setEditing(false);
    });
  }
  function start() {
    if (!order) return;
    return perform("start", async () => {
      const result = await post<{ id: string }>("/sessions", {
        order,
        mode,
        video_id: video?.id,
        roi,
        config,
      });
      setSession(undefined);
      setSid(result.id);
    });
  }
  function control(action: string, alert_id?: number) {
    if (!sid) return;
    return perform(action, async () => {
      await post(`/sessions/${sid}/control`, { action, alert_id });
      setSession(await request<Snapshot>(`/sessions/${sid}`));
    });
  }
  function reset() {
    if (active) return;
    setSid("");
    setSession(undefined);
    setError("");
  }
  function editROI() {
    previousROI.current = { points: roi, ready: roiReady };
    setEditing(true);
    setRoi([]);
    setRoiReady(false);
  }
  function cancelROI() {
    setRoi(previousROI.current.points);
    setRoiReady(previousROI.current.ready);
    setEditing(false);
    setError("");
  }
  function saveROI() {
    // Backend checks the polygon again; early validation gives immediate feedback.
    if (roi.length < 3) {
      setError(
        "Selecciona al menos tres vértices alrededor de la zona de carga.",
      );
      return;
    }
    let sign = 0;
    let area = 0;
    for (let i = 0; i < roi.length; i++) {
      const a = roi[i],
        b = roi[(i + 1) % roi.length],
        c = roi[(i + 2) % roi.length];
      area += a[0] * b[1] - b[0] * a[1];
      const cross =
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(cross) < 1e-8 || (sign && Math.sign(cross) !== sign)) {
        setError(
          "La región debe ser convexa y sus vértices deben seguir el contorno sin cruzarse.",
        );
        return;
      }
      sign = Math.sign(cross);
    }
    if (Math.abs(area) / 2 < 0.01) {
      setError("La región es demasiado pequeña. Amplía la zona de carga.");
      return;
    }
    setEditing(false);
    setRoiReady(true);
    setError("");
  }
  const canStart =
    !!order &&
    orderChecked &&
    !editing &&
    !!video &&
    !!model?.available &&
    roiReady &&
    !locked;
  return {
    model,
    products,
    config,
    setConfig,
    mode,
    order,
    orderName,
    video,
    roi,
    setRoi,
    editing,
    setEditing,
    roiReady,
    setRoiReady,
    orderChecked,
    setOrderChecked,
    session,
    sid,
    busy,
    error,
    setError,
    active,
    locked,
    canStart,
    refreshModel,
    loadOrder,
    loadExample,
    loadVideo,
    start,
    control,
    reset,
    editROI,
    cancelROI,
    saveROI,
  };
}
export type VerificationController = ReturnType<typeof useVerification>;
