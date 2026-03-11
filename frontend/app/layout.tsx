import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Inventory Intelligence Platform",
  description: "Demand forecasting and inventory decision support.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
