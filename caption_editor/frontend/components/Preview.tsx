"use client";

import { useEffect, useState } from "react";
import { api, imageUrl, type Item } from "@/lib/api";

const formatSize = (bytes: number) =>
  bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;

export function Preview({ root, item }: { root: string; item: Item | null }) {
  const [meta, setMeta] = useState<{ rel: string; text: string } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);

  useEffect(() => {
    if (!item) return;
    let alive = true;
    api
      .meta(root, item.rel)
      .then((m) => alive && setMeta({ rel: item.rel, text: `${m.width} × ${m.height} · ${m.format}` }))
      .catch(() => alive && setMeta({ rel: item.rel, text: "無法讀取圖片資訊" }));
    return () => {
      alive = false;
    };
  }, [root, item]);

  if (!item) return <section className="preview preview-empty">選擇左側的圖片</section>;

  return (
    <section className="preview">
      <div className="preview-frame">
        {failed === item.rel ? (
          <div className="banner banner-error">圖片無法顯示（檔案可能損毀）</div>
        ) : (
          <img key={item.rel} src={imageUrl(root, item)} alt={item.name} onError={() => setFailed(item.rel)} />
        )}
      </div>
      <div className="preview-info">
        <strong>{item.rel}</strong>
        <span className="muted">
          {meta?.rel === item.rel ? meta.text : "…"} · {formatSize(item.size)}
        </span>
      </div>
    </section>
  );
}
