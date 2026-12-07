import {
  ChartNoAxesCombined,
  ArrowUpRight,
  ChevronRight,
  CircleHelp,
  Focus,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Settings2,
  Moon,
  Sun,
  TriangleAlert,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useVerification } from "./useVerification";
import { BrandMark } from "./components/ui";
import { SetupPanel } from "./components/SetupPanel";
import { VisionStage } from "./components/VisionStage";
import { Metrics, OrderBoard } from "./components/OrderBoard";
import { ActivityLog, Incidents } from "./components/Incidents";
import { SessionDownloads } from "./components/ReportView";
import { SettingsView } from "./components/SettingsView";
import { ModelMetrics } from "./components/ModelMetrics";

type View = "operation" | "metrics" | "settings";
const pages = {
  operation: { title: "Verificación del palé", label: "Verificación del palé" },
  metrics: { title: "Métricas del modelo", label: "Métricas del modelo" },
  settings: { title: "Configuración", label: "Configuración" },
};

export default function App() {
  const v = useVerification();
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return localStorage.getItem("pv-theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("pv-theme", theme);
    } catch {
      /* Storage may be disabled. */
    }
  }, [theme]);
  const [view, setView] = useState<View>("operation");
  const requestedView = useRef<View>("operation");
  const [collapsed, setCollapsed] = useState(false);
  const help = useRef<HTMLDialogElement>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  function openHelp() {
    help.current?.showModal();
    setHelpOpen(true);
  }
  const nav = [
    { id: "operation" as View, label: "Verificación del palé", icon: Focus },
    {
      id: "metrics" as View,
      label: "Métricas del modelo",
      icon: ChartNoAxesCombined,
    },
  ];
  function focusROI() {
    navigate("operation");
    v.editROI();
    requestAnimationFrame(() =>
      document
        .getElementById("vision-canvas")
        ?.scrollIntoView({ behavior: "smooth", block: "center" }),
    );
  }
  function navigate(next: View) {
    if (next === requestedView.current) return;
    requestedView.current = next;
    const update = () => {
      flushSync(() => setView(next));
      window.scrollTo({ top: 0, behavior: "instant" });
    };
    const transitions = document as Document & {
      startViewTransition?: (update: () => void) => { finished: Promise<void> };
    };
    if (
      transitions.startViewTransition &&
      !window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      const transition = transitions.startViewTransition(update);
      void transition.finished.catch(() => {}); // Rapid navigation may skip an older transition.
    } else {
      update();
    }
  }
  return (
    <div className={`app-shell ${collapsed ? "nav-collapsed" : ""}`}>
      <a className="skip-link" href="#main-content">
        Saltar al contenido
      </a>
      <aside className="sidebar">
        <a
          className="brand"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            navigate("operation");
          }}
          aria-label="Inicio"
        >
          <span className="brand-symbol">
            <BrandMark />
          </span>
        </a>
        <nav aria-label="Navegación principal">
          {nav.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              aria-current={!helpOpen && view === id ? "page" : undefined}
              aria-label={label}
              title={collapsed ? label : undefined}
              className={`nav-item ${!helpOpen && view === id ? "selected" : ""}`}
              onClick={() => navigate(id)}
            >
              <Icon size={18} strokeWidth={1.7} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <button
            className={`nav-item ${!helpOpen && view === "settings" ? "selected" : ""}`}
            aria-label="Configuración"
            aria-current={!helpOpen && view === "settings" ? "page" : undefined}
            title={collapsed ? "Configuración" : undefined}
            onClick={() => navigate("settings")}
          >
            <Settings2 size={18} strokeWidth={1.7} />
            <span>Configuración</span>
          </button>
          <button
            className={`nav-item ${helpOpen ? "selected" : ""}`}
            aria-label="Ayuda de uso"
            aria-haspopup="dialog"
            aria-expanded={helpOpen}
            aria-controls="usage-help"
            title={collapsed ? "Ayuda de uso" : undefined}
            onClick={openHelp}
          >
            <CircleHelp size={18} strokeWidth={1.7} />
            <span>Ayuda de uso</span>
          </button>
          <button
            className="collapse-nav"
            aria-label={
              collapsed ? "Expandir navegación" : "Contraer navegación"
            }
            onClick={() => setCollapsed(!collapsed)}
          >
            {collapsed ? (
              <PanelLeftOpen size={16} />
            ) : (
              <PanelLeftClose size={16} />
            )}
            <span>Contraer menú</span>
          </button>
        </div>
      </aside>
      <div className="app-content">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Operaciones</span>
            <ChevronRight size={12} />
            <b>{pages[view].label}</b>
          </div>
          <div className="topbar-right">
            <button
              className="theme-toggle"
              role="switch"
              aria-checked={theme === "dark"}
              aria-label="Modo oscuro"
              title={
                theme === "dark"
                  ? "Cambiar a modo claro"
                  : "Cambiar a modo oscuro"
              }
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            >
              <Sun className="theme-sun" size={16} />
              <Moon className="theme-moon" size={16} />
              <span className="theme-thumb" />
            </button>
          </div>
        </header>
        <main id="main-content">
          <div className="section-content" key={view}>
            <div className="page-intro">
              <div>
                <h1>{pages[view].title}</h1>
              </div>
              <div className="intro-actions">
                {v.sid ? (
                  <button
                    className="button secondary"
                    disabled={v.active || !!v.busy}
                    onClick={() => {
                      v.reset();
                      navigate("operation");
                    }}
                  >
                    <Plus size={16} />
                    Empezar de nuevo
                  </button>
                ) : (
                  <button className="quiet-help" onClick={openHelp}>
                    Cómo funciona
                    <ArrowUpRight size={15} />
                  </button>
                )}
              </div>
            </div>
            {v.error && (
              <div className="error-banner" role="alert">
                <TriangleAlert size={18} />
                <span>{v.error}</span>
                <button
                  className="icon-button"
                  aria-label="Cerrar aviso"
                  onClick={() => v.setError("")}
                >
                  <X size={16} />
                </button>
              </div>
            )}
            {v.session?.error && (
              <div className="error-banner" role="alert">
                <TriangleAlert size={18} />
                <span>{v.session.error}</span>
              </div>
            )}
            {view === "operation" && (
              <>
                <Metrics v={v} />
                <div className="operation-grid">
                  <VisionStage v={v} />
                  <SetupPanel
                    v={v}
                    onSettings={() => navigate("settings")}
                    onROI={focusROI}
                  />
                </div>
                <div className="order-grid">
                  <OrderBoard v={v} />
                </div>
                {v.session && (
                  <>
                    <div className="incidents-layout">
                      <Incidents v={v} />
                      <ActivityLog v={v} />
                    </div>
                    <SessionDownloads v={v} />
                  </>
                )}
              </>
            )}
            {view === "metrics" && <ModelMetrics />}
            {view === "settings" && <SettingsView v={v} />}
          </div>
        </main>
      </div>
      <dialog
        id="usage-help"
        onClose={() => setHelpOpen(false)}
        ref={help}
        className="help-dialog"
        aria-labelledby="help-title"
        onClick={(e) => {
          if (e.target === e.currentTarget) help.current?.close();
        }}
      >
        <button
          className="dialog-close icon-button"
          aria-label="Cerrar ayuda"
          onClick={() => help.current?.close()}
        >
          <X size={20} />
        </button>

        <h2 id="help-title">Cómo comprobar el palé</h2>
        <ol>
          <li>
            <span>1</span>
            <div>
              <h3>Carga el vídeo y el pedido</h3>
              <p>
                Comprueba que los productos y las cantidades del pedido son
                correctos. Marca «He revisado los datos del pedido».
              </p>
            </div>
          </li>
          <li>
            <span>2</span>
            <div>
              <h3>Marca dónde se apilan las cajas</h3>
              <p>
                Pulsa «Definir región de carga». Haz clic alrededor del palé en
                el vídeo, incluyendo la altura de las cajas, y pulsa «Guardar
                región».
              </p>
            </div>
          </li>
          <li>
            <span>3</span>
            <div>
              <h3>Inicia el recuento</h3>
              <p>
                Pulsa «Iniciar verificación». El programa cuenta las cajas de
                cada producto aunque se carguen mezcladas. No tienes que
                confirmar nada. Al terminar el vídeo, compara las cantidades con
                el pedido y muestra lo que falta o sobra.
              </p>
            </div>
          </li>
        </ol>

        <button
          className="button dark full"
          onClick={() => help.current?.close()}
        >
          Entendido
          <ArrowUpRight size={15} />
        </button>
      </dialog>
    </div>
  );
}
