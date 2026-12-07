import { Check, ChevronRight, FileUp, Loader2, Upload } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { useRef, useState } from "react";

export const clock = (n: number) =>
  `${Math.floor(n / 60)
    .toString()
    .padStart(2, "0")}:${Math.floor(n % 60)
    .toString()
    .padStart(2, "0")}`;
export const percent = (n: number) => `${Math.round(n * 100)}%`;
export function BrandMark() {
  return (<svg className="pallet-icon" aria-hidden="true" viewBox="0 0 48 36" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
  <path d="M3 27v-7h7V8h9l6 15h-8l-4-3M8 8h12M14 16v4m4-3 2 6"/>
  <path d="M3 27h3m6 0h9M28 11v17h17"/>
  <circle cx="9" cy="27" r="3"/>
  <circle cx="24" cy="27" r="4"/>
  <rect x="34" y="4" width="10" height="24" rx="1.5"/>
  <path d="M34 12h10m-10 8h10M39 4v2m0 6v2m0 6v2"/>
</svg>);
}
export function Status({
  children,
  tone = "muted",
}: {
  children?: React.ReactNode;
  tone?: string;
}) {
  return (
    <span className={`status status-${tone}`}>
      <i />
      {children}
    </span>
  );
}
export function Progress({
  value,
  label,
  note,
}: {
  value: number;
  label: string;
  note?: string;
}) {
  return (
    <div className="progress-block">
      <div>
        <span>{label}</span>
        <b>{percent(value)}</b>
      </div>
      <progress max={1} value={value} aria-label={label} />
      {note && <small>{note}</small>}
    </div>
  );
}
export function SectionTitle({
  title,
  action,
}: {
  eyebrow?: string;
  title: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="section-title">
      <div>
        <h2>{title}</h2>
      </div>
      {action}
    </div>
  );
}
export function UploadField({
  label,
  description,
  filename,
  detail,
  accept,
  icon: Icon,
  disabled,
  busy,
  onFile,
}: {
  label: string;
  description: string;
  filename?: string;
  detail?: string;
  accept: string;
  icon: LucideIcon;
  disabled: boolean;
  busy: boolean;
  onFile: (file: File) => void;
}) {
  const ref = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  return (
    <div
      className={`upload-field ${filename ? "has-file" : ""} ${drag ? "dragging" : ""} ${disabled ? "is-disabled" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        const file = e.dataTransfer.files[0];
        if (file && !disabled) onFile(file);
      }}
    >
      <button
        className="upload-trigger"
        disabled={disabled}
        onClick={() => ref.current?.click()}
        aria-label={label}
      >
        <span className="upload-icon">
          {busy ? (
            <Loader2 size={19} className="spin" />
          ) : filename ? (
            <Check size={19} />
          ) : (
            <Icon size={19} />
          )}
        </span>
        <span className="upload-copy">
          <strong>{busy ? "Validando archivo…" : (filename ?? label)}</strong>
          <small>{filename ? detail : description}</small>
        </span>
        {filename ? <ChevronRight size={16} /> : <Upload size={16} />}
      </button>
      <input
        ref={ref}
        type="file"
        aria-label={`Archivo: ${label}`}
        tabIndex={-1}
        accept={accept}
        disabled={disabled}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = "";
        }}
      />
    </div>
  );
}
export function EmptyState({
  icon: Icon = FileUp,
  title,
  children,
}: {
  icon?: LucideIcon;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="empty-state">
      <span>
        <Icon size={24} strokeWidth={1.4} />
      </span>
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}
