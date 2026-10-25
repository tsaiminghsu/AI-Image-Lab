"use client";

import { useEffect, type ReactNode } from "react";

export interface DialogButton {
  label: string;
  onClick: () => void;
  kind?: "primary" | "danger" | "plain";
  disabled?: boolean;
}

export function Dialog({
  title,
  children,
  buttons,
  onClose,
  wide = false,
}: {
  title: string;
  children: ReactNode;
  buttons: DialogButton[];
  onClose: () => void;
  wide?: boolean;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="dialog-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`dialog ${wide ? "dialog-wide" : ""}`} role="dialog" aria-modal="true" aria-label={title}>
        <h2>{title}</h2>
        <div className="dialog-body">{children}</div>
        <div className="dialog-buttons">
          {buttons.map((b) => (
            <button key={b.label} className={`btn btn-${b.kind ?? "plain"}`} onClick={b.onClick} disabled={b.disabled}>
              {b.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
