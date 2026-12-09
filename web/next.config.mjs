/** @type {import('next').NextConfig} */
const nextConfig = {
  // Static export: a precomputed scenario grid needs no backend (D9), so there is nothing
  // to cold-start and nothing to pay for.
  output: "export",
  images: { unoptimized: true },
  trailingSlash: true,
};

export default nextConfig;
