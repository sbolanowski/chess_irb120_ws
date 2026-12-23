import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ABB IRB 120 — Chess ROS 2",
  description:
    "ROS 2 Jazzy control and vision interface for the ABB IRB 120 chess cell.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased cyber-void-bg text-[#d6fff0] selection:bg-[#2bffb2] selection:text-[#030706]">
        {children}
      </body>
    </html>
  );
}
