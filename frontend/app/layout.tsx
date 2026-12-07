import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Face Mask Detection",
  description: "Face mask classification with a convolutional neural network (Computer Vision and Image Processing course project).",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans">{children}</body>
    </html>
  );
}
