import { build } from "esbuild";
import { mkdtempSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import { spawnSync } from "node:child_process";

const webRoot = resolve(import.meta.dirname, "..");
const srcDir = join(webRoot, "src");

function collectTestFiles(dir) {
  const results = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      results.push(...collectTestFiles(full));
    } else if (entry.endsWith(".test.ts") || entry.endsWith(".test.tsx")) {
      results.push(full);
    }
  }
  return results;
}

const entryPoints = collectTestFiles(srcDir);
if (entryPoints.length === 0) {
  console.error("No test files found under src/");
  process.exit(1);
}

const outDir = mkdtempSync(join(tmpdir(), "findart-web-tests-"));

try {
  await build({
    entryPoints,
    outdir: outDir,
    outbase: srcDir,
    bundle: true,
    format: "esm",
    jsx: "automatic",
    platform: "node",
    target: "node22",
    sourcemap: "inline",
    banner: {
      js: 'import { createRequire as __esbuildCreateRequire } from "node:module"; const require = __esbuildCreateRequire(import.meta.url);',
    },
    outExtension: { ".js": ".mjs" },
    alias: {
      "@": srcDir,
    },
  });

  const builtFiles = entryPoints.map((file) => {
    const rel = relative(srcDir, file).replace(/\.tsx?$/, ".mjs");
    return join(outDir, rel);
  });

  const res = spawnSync(process.execPath, ["--test", ...builtFiles], {
    stdio: "inherit",
    cwd: webRoot,
  });
  process.exit(res.status ?? 1);
} finally {
  rmSync(outDir, { recursive: true, force: true });
}
