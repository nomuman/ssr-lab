function similarityWorker() {
  const model = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
  const revision = "2c4055b12046f11709e9df2c122e59ffbdc2f900";
  const hub = "https://huggingface.co/" + model + "/resolve/" + revision + "/";
  const runtime =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded.asyncify.";
  const assets = {
    library: [
      "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js",
      "sha256-i1oxcfiHa6srGCCn1l64dijj0wu16oW53TmOdus03ss=",
    ],
    loader: [runtime + "mjs", "sha256-CWa2EFzZNnREmKpg33oiy9R68zdNvGSpq1YcCKceNhE="],
    binary: [runtime + "wasm", "sha256-SYcfWkQJUZeX4SdECGim0ZIzOdkYWQfzAaWyodkK8II="],
    "config.json": [hub + "config.json", "sha256-BbVwv/eG+qXEYEFSqhbxn3ftbfwx5H3Q892YcHhpOsc="],
    "tokenizer_config.json": [
      hub + "tokenizer_config.json",
      "sha256-P1lhuayGKIzM25fzL7hI1hh8eOFgOVjFPz6h8pa32KI=",
    ],
    "tokenizer.json": [hub + "tokenizer.json", "sha256-tgtrQ0BqSL82OFJjFPPSMtlwWLyTRy/y3pMNQ2hvpEE="],
    "model_quantized.onnx": [
      hub + "onnx/model_quantized.onnx",
      "sha256-ZvwA9fKa/K/zQJLhvdIACMo5GCZagvuWlaVR5RDMTrw=",
    ],
  };
  let extract;
  let anchorVectors;
  async function embed(text) {
    const output = await extract(text, { pooling: "mean", normalize: true });
    return Array.from(output.data);
  }
  async function initialize(anchors) {
    let loaded = 0;
    const files = new Map();
    await Promise.all(
      Object.entries(assets).map(async ([name, [url, integrity]]) => {
        const res = await fetch(url, { integrity, credentials: "omit", referrerPolicy: "no-referrer" });
        if (!res.ok) throw Error("Download failed");
        files.set(name, await res.arrayBuffer());
        self.postMessage({ stage: "files", now: ++loaded, all: Object.keys(assets).length });
      }),
    );
    function source(name) {
      const text = new TextDecoder().decode(files.get(name));
      return "data:text/javascript;charset=utf-8," + encodeURIComponent(text);
    }

    self.postMessage({ stage: "setup" });
    try {
      const { pipeline, env } = await import(source("library"));
      env.useWasmCache = false;
      env.useBrowserCache = false;
      env.allowLocalModels = false;
      env.backends.onnx.wasm.numThreads = 1;
      env.backends.onnx.wasm.wasmPaths = { mjs: source("loader") };
      env.backends.onnx.wasm.wasmBinary = new Uint8Array(files.get("binary"));
      env.fetch = async (url) => {
        const item = files.get(String(url).split("/").pop());
        if (!item) throw Error("File missing");
        return new Response(item, { headers: { "content-length": String(item.byteLength) } });
      };
      extract = await pipeline("feature-extraction", model, { revision, device: "wasm", dtype: "q8" });
      anchorVectors = [];
      for (const sentence of anchors) {
        anchorVectors.push(await embed(sentence));
        self.postMessage({ stage: "anchors", now: anchorVectors.length, all: anchors.length });
      }
    } finally {
      files.clear();
    }
  }
  self.onmessage = async ({ data }) => {
    try {
      if (data.type === "load") {
        await initialize(data.anchors);
        self.postMessage({ stage: "ready", anchors: anchorVectors });
      } else if (data.type === "embed") {
        const vectors = [];
        for (const text of data.texts) vectors.push(await embed(text));
        self.postMessage({ stage: "result", vectors });
      }
    } catch {
      self.postMessage({ stage: "failed" });
    }
  };
}
