import type { NextConfig } from "next";

// Production: a static export (frontend/out) served by the FastAPI backend on 127.0.0.1:7865,
// so the user runs one process. `npm run dev` proxies /api to that backend instead.
const backend = "http://127.0.0.1:7865";

const nextConfig: NextConfig =
  process.env.NODE_ENV === "development"
    ? {
        async rewrites() {
          return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
        },
      }
    : { output: "export" };

export default nextConfig;
