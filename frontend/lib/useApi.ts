"use client";

import { useCallback, useEffect, useState } from "react";
import { api, errorMessage } from "@/lib/api";

/**
 * GETs `path` (null = not yet). Changing the path or unmounting aborts the
 * request in flight, so a slow response can't overwrite a newer one.
 */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: string | null }>({
    path: null,
    data: null,
    error: null,
  });
  const [version, setVersion] = useState(0);
  const reload = useCallback(() => setVersion((v) => v + 1), []);

  useEffect(() => {
    if (path === null) return;
    const controller = new AbortController();
    api
      .get<T>(path, controller.signal)
      .then((data) => setState({ path, data, error: null }))
      .catch((err) => {
        if (controller.signal.aborted) return;
        // a failed reload keeps what's already on screen
        setState((prev) => ({
          path,
          data: prev.path === path ? prev.data : null,
          error: errorMessage(err, "Something went wrong"),
        }));
      });
    return () => controller.abort();
  }, [path, version]);

  const current = path !== null && state.path === path;
  return {
    data: current ? state.data : null,
    error: current ? state.error : null,
    loading: path !== null && !current,
    reload,
  };
}
