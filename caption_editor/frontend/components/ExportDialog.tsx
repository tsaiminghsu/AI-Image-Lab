"use client";

import { useState } from "react";
import { api, errorMessage, type Counts, type Skipped } from "@/lib/api";
import { Dialog } from "./Dialog";

const defaultTarget = (root: string) => `${root.replace(/[\\/]+$/, "")}_export`;

export function ExportDialog({ root, counts, onClose }: { root: string; counts: Counts; onClose: () => void }) {
  const [target, setTarget] = useState(defaultTarget(root));
  const [onlyCaptioned, setOnlyCaptioned] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<{ target: string; exported: number; skipped: Skipped[]; flattened: string[] } | null>(null);

  const run = async () => {
    setBusy(true);
    setError("");
    try {
      setResult(await api.export(root, target.trim(), onlyCaptioned));
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title="匯出訓練資料集"
      onClose={busy ? () => {} : onClose}
      buttons={
        result
          ? [{ label: "關閉", kind: "primary", onClick: onClose }]
          : [
              { label: "取消", onClick: onClose },
              { label: busy ? "匯出中…" : "開始匯出", kind: "primary", onClick: run, disabled: busy || !target.trim() },
            ]
      }
    >
      {error && <div className="banner banner-error">{error}</div>}
      {!result ? (
        <div className="form">
          <p className="muted">
            把圖片複製到新資料夾並寫入同名 TXT（UTF-8、無 BOM），保留子資料夾結構。原始圖片與 TXT 都不會被修改。
          </p>
          <label>
            匯出到（必須是不存在或空的資料夾，不能在來源資料夾裡面）
            <input value={target} onChange={(e) => setTarget(e.target.value)} />
          </label>
          <label className="check">
            <input type="checkbox" checked={onlyCaptioned} onChange={(e) => setOnlyCaptioned(e.target.checked)} />
            只匯出已標註的圖片（{counts.captioned} 張；未標註 {counts.uncaptioned} 張會略過）
          </label>
          <p className="muted">
            「讀取錯誤」與「同名衝突」的圖片一律略過；多行 caption 會在匯出檔裡合併成一行（kohya 只讀第一行）。
          </p>
        </div>
      ) : (
        <>
          <p>
            已匯出 {result.exported} 張到 <code>{result.target}</code>
          </p>
          {result.flattened.length > 0 && (
            <p className="banner banner-warn">
              {result.flattened.length} 個多行 caption 在匯出檔裡合併成一行（kohya 只讀第一行）：
              {result.flattened.join("、")}。原始 TXT 沒有改動。
            </p>
          )}
          {result.skipped.length > 0 && (
            <>
              <p>略過 {result.skipped.length} 張：</p>
              <ul className="skipped">
                {result.skipped.map((s) => (
                  <li key={s.rel}>
                    {s.rel}：{s.reason}
                  </li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </Dialog>
  );
}
