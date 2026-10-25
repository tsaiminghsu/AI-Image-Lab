import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Caption Editor Lite",
  description: "SDXL LoRA 訓練集 Caption 編輯器（本機）",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-Hant">
      <body>{children}</body>
    </html>
  );
}
