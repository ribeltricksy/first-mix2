// First Mix vocal splitter. Runs as a module worker, so the page keeps playing while a song is split.
// Model: Deezer's Spleeter 2-stem (MIT licence), in the ONNX form made by sherpa-onnx (Apache 2.0),
// run with ONNX Runtime Web (MIT). Songs never leave the device.
//
// Messages in:  {type:'split', job, left, right}   44.1 kHz Float32Arrays (transferred)
// Messages out: {type:'progress', job, stage:'download'|'split', done, total}
//               {type:'done', job, vocals:[L,R], music:[L,R], seconds}
//               {type:'error', job, message}

const SR = 44100, N = 4096, HOP = 1024, BINS = N / 2 + 1, F = 1024, CHUNK = 512, OVER = 64, PAD = N - HOP;
export const MODELS = ['models/spleeter-vocals.fp16.onnx', 'models/spleeter-accompaniment.fp16.onnx'];

/* ---------- FFT, size N, complex, in place ---------- */
const LOG = Math.log2(N), rev = new Uint16Array(N), cosT = new Float32Array(N / 2), sinT = new Float32Array(N / 2);
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < LOG; b++) r |= ((i >> b) & 1) << (LOG - 1 - b); rev[i] = r; }
for (let i = 0; i < N / 2; i++) { cosT[i] = Math.cos(2 * Math.PI * i / N); sinT[i] = -Math.sin(2 * Math.PI * i / N); }
function fft(re, im, inverse) {
  for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  const sg = inverse ? -1 : 1;
  for (let size = 2; size <= N; size <<= 1) {
    const half = size >> 1, step = N / size;
    for (let s = 0; s < N; s += size) {
      for (let k = 0, t = 0; k < half; k++, t += step) {
        const a = s + k, b = a + half, c = cosT[t], d = sg * sinT[t];
        const xr = re[b] * c - im[b] * d, xi = re[b] * d + im[b] * c;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
      }
    }
  }
}
const win = new Float32Array(N); for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N); // periodic Hann
const NORM = 1.5; // sum of win^2 at a quarter-window hop

/* ---------- separation ---------- */
// left/right: Float32Array at 44.1 kHz. Returns vocals; music is written over left/right (mixture minus vocals),
// so the two stems always add back up to the original.
export async function separate(ort, sessions, left, right, progress = () => {}) {
  const n = left.length, T = Math.ceil((n + PAD) / HOP), vl = new Float32Array(n), vr = new Float32Array(n); // vocals, built up frame by frame
  const sample = (x, j) => { j -= PAD; return j >= 0 && j < n ? x[j] : 0; };
  const re = new Float32Array(N), im = new Float32Array(N);
  const specL = [new Float32Array(CHUNK * BINS), new Float32Array(CHUNK * BINS)], specR = [new Float32Array(CHUNK * BINS), new Float32Array(CHUNK * BINS)];
  const mask = [new Float32Array(CHUNK * BINS), new Float32Array(CHUNK * BINS)], tail = [new Float32Array(OVER * BINS), new Float32Array(OVER * BINS)];
  const input = new Float32Array(2 * CHUNK * F), shape = [2, 1, CHUNK, F];
  const STEP = CHUNK - OVER, chunks = Math.max(1, Math.ceil((T - OVER) / STEP));
  for (let c = 0, s = 0; c < chunks; c++, s += STEP) {
    const last = c === chunks - 1, frames = Math.min(CHUNK, T - s);
    input.fill(0);
    // STFT of both channels at once: left in the real part, right in the imaginary part.
    for (let f = 0; f < frames; f++) {
      const o = (s + f) * HOP;
      for (let i = 0; i < N; i++) { re[i] = sample(left, o + i) * win[i]; im[i] = sample(right, o + i) * win[i]; }
      fft(re, im, false);
      const b0 = f * BINS;
      for (let k = 0; k < BINS; k++) {
        const k2 = (N - k) & (N - 1), ar = re[k], ai = im[k], br = re[k2], bi = im[k2];
        const lr = (ar + br) / 2, li = (ai - bi) / 2, rr = (ai + bi) / 2, ri = (br - ar) / 2;
        specL[0][b0 + k] = lr; specL[1][b0 + k] = li; specR[0][b0 + k] = rr; specR[1][b0 + k] = ri;
        if (k < F) { input[f * F + k] = Math.hypot(lr, li); input[CHUNK * F + f * F + k] = Math.hypot(rr, ri); }
      }
    }
    const x = new ort.Tensor('float32', input, shape);
    const v = (await sessions[0].run({ x })).y.data, a = (await sessions[1].run({ x })).y.data;
    // Ratio masks as in Spleeter (exponent 2). Above 11 kHz the model gives nothing, so use the average of 5.5 to 11 kHz.
    for (let ch = 0; ch < 2; ch++) {
      const m = mask[ch], off = ch * CHUNK * F;
      for (let f = 0; f < frames; f++) {
        let top = 0;
        for (let k = 0; k < F; k++) {
          const vv = v[off + f * F + k] ** 2, aa = a[off + f * F + k] ** 2, q = (vv + 5e-11) / (vv + aa + 1e-10);
          m[f * BINS + k] = q; if (k >= 768) top += q;
        }
        m.fill(top / (F - 768), f * BINS + F, (f + 1) * BINS);
      }
      if (c > 0) for (let f = 0; f < OVER && f < frames; f++) { // blend the overlap with the previous chunk
        const w = (f + 0.5) / OVER;
        for (let k = 0; k < BINS; k++) m[f * BINS + k] = tail[ch][f * BINS + k] * (1 - w) + m[f * BINS + k] * w;
      }
      if (!last) tail[ch].set(m.subarray(STEP * BINS, CHUNK * BINS));
    }
    // Inverse STFT of the vocals for the frames this chunk settles.
    const done = last ? frames : STEP;
    for (let f = 0; f < done; f++) {
      const b0 = f * BINS;
      for (let k = 0; k < BINS; k++) {
        const ml = mask[0][b0 + k], mr = mask[1][b0 + k];
        const lr = specL[0][b0 + k] * ml, li = specL[1][b0 + k] * ml, rr = specR[0][b0 + k] * mr, ri = specR[1][b0 + k] * mr;
        re[k] = lr - ri; im[k] = li + rr; // Z = L + iR
        if (k > 0 && k < N / 2) { const k2 = N - k; re[k2] = lr + ri; im[k2] = rr - li; } // conj(L) + i*conj(R)
      }
      fft(re, im, true);
      const o = (s + f) * HOP;
      const i0 = Math.max(0, PAD - o), i1 = Math.min(N, n + PAD - o), g = 1 / (N * NORM);
      for (let i = i0; i < i1; i++) { const w = win[i] * g, j = o + i - PAD; vl[j] += re[i] * w; vr[j] += im[i] * w; }
    }
    progress(c + 1, chunks);
    await new Promise(r => setTimeout(r, 0));
  }
  for (let i = 0; i < n; i++) { left[i] -= vl[i]; right[i] -= vr[i]; }
  return [vl, vr];
}

/* ---------- worker ---------- */
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  let ready = null;
  const fetchModel = async (url, report) => {
    const res = await fetch(url);
    if (!res.ok) throw new Error('download failed (' + res.status + ')');
    const total = +res.headers.get('content-length') || 0;
    if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const out = new Uint8Array(total), rd = res.body.getReader();
    let got = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; out.set(value, got); got += value.length; report(got); }
    return out;
  };
  const start = job => ready || (ready = (async () => {
    const ort = await import('./ort/ort.wasm.bundle.min.mjs');
    ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = new URL('./ort/', self.location.href).href;
    const sizes = [19681017, 19681024], got = [0, 0], all = sizes[0] + sizes[1];
    const report = () => postMessage({ type: 'progress', job, stage: 'download', done: got[0] + got[1], total: all });
    const bytes = await Promise.all(MODELS.map((u, i) => fetchModel(new URL(u, new URL('./', self.location.href)).href, g => { got[i] = g; report(); })));
    const sessions = [];
    for (const b of bytes) sessions.push(await ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }));
    return { ort, sessions };
  })().catch(e => { ready = null; throw e; }));
  let queue = Promise.resolve(); // one song at a time, so the two decks never share the model at once
  self.onmessage = ({ data }) => { if (data.type === 'split') queue = queue.then(() => handle(data)); };
  const handle = async ({ job, left, right }) => {
    try {
      const { ort, sessions } = await start(job);
      const t0 = performance.now();
      const vocals = await separate(ort, sessions, left, right, (done, total) => postMessage({ type: 'progress', job, stage: 'split', done, total }));
      postMessage({ type: 'done', job, vocals, music: [left, right], seconds: (performance.now() - t0) / 1000 }, [vocals[0].buffer, vocals[1].buffer, left.buffer, right.buffer]);
    } catch (e) {
      postMessage({ type: 'error', job, message: String(e && e.message || e) });
    }
  };
}
