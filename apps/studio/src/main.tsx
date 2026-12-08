import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { RouterProvider } from "react-router-dom";
import "./index.css";
import { router } from "@/app/router";
import { TooltipProvider } from "@/ui/Tooltip";
import { ToastHost } from "@/ui/Toast";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <TooltipProvider delayDuration={250} skipDelayDuration={120}>
      <ToastHost>
        <RouterProvider router={router} />
      </ToastHost>
    </TooltipProvider>
  </StrictMode>
);
