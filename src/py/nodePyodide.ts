import { loadPyodide, type PyodideInterface } from "pyodide";
import { PYODIDE_CDN } from "./program";

/**
 * Where Node tests cache the packages Pyodide downloads (numpy and its wheels). Pyodide's own default is the
 * packageBaseUrl itself, which under Node creates a folder literally named `https:/cdn.jsdelivr.net/...` in the
 * working directory; node_modules/.cache is git-ignored and reused between runs.
 */
export const PYODIDE_NODE_CACHE = `${process.cwd()}/node_modules/.cache/pyodide/`;

/** Pyodide for tests running under Node: same release and package CDN as the page, packages cached on disk. */
export function loadNodePyodide(): Promise<PyodideInterface> {
  return loadPyodide({ packageBaseUrl: PYODIDE_CDN, packageCacheDir: PYODIDE_NODE_CACHE });
}
