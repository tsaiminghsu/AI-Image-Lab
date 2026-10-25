"use client";

import { useEffect, useState } from "react";
import { api, errorMessage, type DirEntry } from "@/lib/api";
import { Dialog } from "./Dialog";

// The browser cannot hand us a local absolute path, so the backend lists folders for us.
export function FolderPicker({
  start,
  onPick,
  onClose,
}: {
  start: string;
  onPick: (path: string) => void;
  onClose: () => void;
}) {
  const [path, setPath] = useState(start);
  const [dirs, setDirs] = useState<DirEntry[]>([]);
  const [parent, setParent] = useState<string | null>(null);
  const [imagesHere, setImagesHere] = useState<number | undefined>();
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    api
      .listDir(path)
      .then((r) => {
        if (!alive) return;
        setDirs(r.dirs);
        setParent(r.parent);
        setImagesHere(r.images_here);
        setError("");
      })
      .catch((e) => {
        if (!alive) return;
        setError(errorMessage(e));
        // Fall back to the drive list when the starting path is gone.
        if (path) setPath("");
      });
    return () => {
      alive = false;
    };
  }, [path]);

  return (
    <Dialog
      title="選擇圖片資料夾"
      onClose={onClose}
      buttons={[
        { label: "取消", onClick: onClose },
        { label: "選擇此資料夾", kind: "primary", onClick: () => onPick(path), disabled: !path },
      ]}
    >
      <div className="picker-path">{path || "（選擇磁碟機）"}</div>
      {error && <div className="banner banner-error">{error}</div>}
      <ul className="picker-list">
        {parent !== null && (
          <li>
            <button className="link" onClick={() => setPath(parent)}>
              ⬆ 上一層
            </button>
          </li>
        )}
        {dirs.map((d) => (
          <li key={d.path}>
            <button className="link" onClick={() => setPath(d.path)}>
              📁 {d.name}
            </button>
          </li>
        ))}
        {dirs.length === 0 && <li className="muted">沒有子資料夾</li>}
      </ul>
      {imagesHere !== undefined && <div className="muted">此資料夾本身有 {imagesHere} 張圖片（子資料夾也會一併載入）</div>}
    </Dialog>
  );
}
