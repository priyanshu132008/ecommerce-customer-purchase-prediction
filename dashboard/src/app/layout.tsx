import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Shopper Conversion Intelligence",
  description:
    "Executive dashboard: what drives e-commerce purchases, how the model performs, and where to act.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
