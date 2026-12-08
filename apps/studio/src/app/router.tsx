import { lazy, Suspense } from "react";
import { createBrowserRouter, Navigate } from "react-router-dom";
import Home from "@/pages/Home";
import Studio from "@/pages/Studio";

/* The landing page is read once, by a visitor who has not used the app yet.
   Splitting it off keeps it out of the bundle every later visit loads, which
   matters when the engine is behind a Colab tunnel rather than on localhost. */
const Welcome = lazy(() => import("@/features/landing/Welcome"));
const Setup = lazy(() => import("@/pages/Setup"));

const Loading = () => (
  <div className="console flex h-[100dvh] items-center justify-center bg-c-void">
    <span className="t-label text-c-mute">Loading</span>
  </div>
);

/**
 * FastAPI mounts the build at /app, so the router shares that base. The SPA
 * fallback on the server means a deep link or a refresh on any of these paths
 * returns index.html and the router resolves it.
 */
export const router = createBrowserRouter(
  [
    {
      path: "/welcome",
      element: (
        <Suspense fallback={<Loading />}>
          <Welcome />
        </Suspense>
      ),
    },
    { path: "/", element: <Home /> },
    { path: "/studio", element: <Studio /> },
    {
      path: "/setup",
      element: (
        <Suspense fallback={<Loading />}>
          <Setup />
        </Suspense>
      ),
    },
    // /library was the separate project browser. Home is that now; the route
    // stays so existing links and window state do not dead-end.
    { path: "/library", element: <Navigate to="/" replace /> },
    { path: "*", element: <Navigate to="/" replace /> },
  ],
  { basename: "/app" }
);
