import type { Metadata } from "next";
import type { ReactNode } from "react";
import VectorDbWarmup from "@/components/vector-db-warmup";
import "./globals.css";

export const metadata: Metadata = {
  title: "RAG Tutor AI",
  description:
    "Upload your PDFs, build a personal tutor, and get answers grounded in your own study material.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        <VectorDbWarmup />
        {children}
      </body>
    </html>
  );
}
