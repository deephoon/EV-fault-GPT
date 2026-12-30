// 학습한 1D-CNN을 브라우저에서 그대로 계산함. 라이브러리 없음.
// 구조는 src/models/model_1dcnn.py, 가중치는 scripts/export_web.py가 만든 파일과 짝.

const L = 100;
const STAGES = [
  { at: 0, k: 11, d: 1 },
  { at: 4, k: 7, d: 2 },
  { at: 8, k: 3, d: 2 }
];
const EPS = 1e-5;

// float16 → float32
function half(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const f = h & 1023;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export function createEngine(meta, buffer) {
  const raw = new Uint16Array(buffer);
  const w = {};
  let at = 0;
  for (const { name, shape } of meta.tensors) {
    const n = shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 1) out[i] = half(raw[at + i]);
    w[name] = { data: out, shape };
    at += n;
  }
  if (at !== raw.length) throw new Error('model.bin과 meta.json이 맞지 않음');

  // 입력 x는 [채널][시간]을 한 줄로 편 배열
  function conv(x, name, k, d) {
    const { data, shape } = w[`${name}.weight`];
    const bias = w[`${name}.bias`].data;
    const [cOut, cIn] = shape;
    const pad = ((k - 1) * d) >> 1;
    // 양 끝에 0을 붙여 두면 가장자리를 따로 셀 필요가 없음
    const W = L + pad * 2;
    const px = new Float32Array(cIn * W);
    for (let i = 0; i < cIn; i += 1) px.set(x.subarray(i * L, (i + 1) * L), i * W + pad);

    const y = new Float32Array(cOut * L);
    const row = new Float32Array(L);
    for (let o = 0; o < cOut; o += 1) {
      row.fill(bias[o]);
      for (let i = 0; i < cIn; i += 1) {
        const q = (o * cIn + i) * k;
        let j = 0;
        // 네 칸씩 묶어 더함. 한 칸씩 더할 때보다 메모리를 덜 오감
        for (; j + 3 < k; j += 4) {
          const a = data[q + j], b = data[q + j + 1], c = data[q + j + 2], e = data[q + j + 3];
          const s = i * W + j * d;
          for (let t = 0; t < L; t += 1) row[t] += a * px[s + t] + b * px[s + t + d] + c * px[s + t + 2 * d] + e * px[s + t + 3 * d];
        }
        if (k - j === 3) {
          const a = data[q + j], b = data[q + j + 1], c = data[q + j + 2];
          const s = i * W + j * d;
          for (let t = 0; t < L; t += 1) row[t] += a * px[s + t] + b * px[s + t + d] + c * px[s + t + 2 * d];
        } else {
          for (; j < k; j += 1) {
            const a = data[q + j];
            const s = i * W + j * d;
            for (let t = 0; t < L; t += 1) row[t] += a * px[s + t];
          }
        }
      }
      y.set(row, o * L);
    }
    return y;
  }

  function norm(x, name) {
    const g = w[`${name}.weight`].data;
    const b = w[`${name}.bias`].data;
    const m = w[`${name}.running_mean`].data;
    const v = w[`${name}.running_var`].data;
    const y = new Float32Array(x.length);
    for (let c = 0; c < g.length; c += 1) {
      const s = g[c] / Math.sqrt(v[c] + EPS);
      for (let t = c * L; t < (c + 1) * L; t += 1) y[t] = (x[t] - m[c]) * s + b[c];
    }
    return y;
  }

  const relu = (x) => {
    for (let i = 0; i < x.length; i += 1) if (x[i] < 0) x[i] = 0;
    return x;
  };

  function linear(x, name) {
    const { data, shape } = w[`${name}.weight`];
    const bias = w[`${name}.bias`].data;
    const y = new Float32Array(shape[0]);
    for (let o = 0; o < shape[0]; o += 1) {
      let sum = bias[o];
      for (let i = 0; i < shape[1]; i += 1) sum += data[o * shape[1] + i] * x[i];
      y[o] = sum;
    }
    return y;
  }

  // 원래 숫자(시간 × 채널)를 학습 때와 똑같이 자르고 눈금을 맞춤
  function scale(rows) {
    const x = new Float32Array(8 * L);
    for (let t = 0; t < L; t += 1) {
      for (let c = 0; c < 8; c += 1) {
        const v = Math.min(meta.max[c], Math.max(meta.min[c], rows[t][c]));
        x[c * L + t] = (v - meta.mean[c]) / meta.scale[c];
      }
    }
    return x;
  }

  /**
   * 10초(100줄)를 보고 고장별 확률과, 판단에 크게 쓰인 순간(cam)을 돌려줌.
   * @param {Float32Array} x scale()을 거친 값
   */
  function run(x) {
    let h = x;
    let last;
    let sum;
    for (const { at: n, k, d } of STAGES) {
      h = relu(norm(conv(h, `features.${n}`, k, d), `features.${n + 1}`));
      const r = `features.${n + 3}`;
      const a = relu(norm(conv(h, `${r}.conv1`, k, d), `${r}.bn1`));
      last = conv(a, `${r}.conv2`, k, d);
      sum = norm(last, `${r}.bn2`);
      for (let i = 0; i < sum.length; i += 1) sum[i] += h[i];
      h = relu(sum);
    }
    const C = h.length / L;
    const pooled = new Float32Array(C * 2);
    const peak = new Int32Array(C);
    for (let c = 0; c < C; c += 1) {
      let total = 0;
      let max = -Infinity;
      for (let t = 0; t < L; t += 1) {
        const v = h[c * L + t];
        total += v;
        if (v > max) { max = v; peak[c] = t; }
      }
      pooled[c] = total / L;
      pooled[C + c] = max;
    }
    const hidden = relu(linear(pooled, 'head.1'));
    const logits = linear(hidden, 'head.4');

    let top = 0;
    for (let i = 1; i < logits.length; i += 1) if (logits[i] > logits[top]) top = i;
    const exp = Array.from(logits, (v) => Math.exp((v - logits[top]) / meta.temperature));
    const z = exp.reduce((a, b) => a + b, 0);
    return { probs: exp.map((v) => v / z), top, cam: explain(h, last, hidden, peak, top, C) };
  }

  // Grad-CAM. 마지막 합성곱 층에서 어느 순간이 판단에 크게 쓰였는지 0~1로 나타냄
  function explain(h, last, hidden, peak, top, C) {
    const w1 = w['head.1.weight'].data;
    const w2 = w['head.4.weight'].data;
    const H = hidden.length;
    const grad = new Float32Array(C * 2);
    for (let i = 0; i < H; i += 1) {
      if (hidden[i] <= 0) continue;
      const g = w2[top * H + i];
      for (let c = 0; c < C * 2; c += 1) grad[c] += g * w1[i * C * 2 + c];
    }
    const g2 = w['features.11.bn2.weight'].data;
    const v2 = w['features.11.bn2.running_var'].data;
    const cam = new Float32Array(L);
    for (let c = 0; c < C; c += 1) {
      let alive = 0;
      for (let t = 0; t < L; t += 1) if (h[c * L + t] > 0) alive += 1;
      const atPeak = h[c * L + peak[c]] > 0 ? grad[C + c] : 0;
      const weight = (((grad[c] / L) * alive + atPeak) / L) * (g2[c] / Math.sqrt(v2[c] + EPS));
      for (let t = 0; t < L; t += 1) cam[t] += weight * last[c * L + t];
    }
    let lo = Infinity;
    let hi = -Infinity;
    for (let t = 0; t < L; t += 1) {
      cam[t] = Math.max(0, cam[t]);
      lo = Math.min(lo, cam[t]);
      hi = Math.max(hi, cam[t]);
    }
    return Array.from(cam, (v) => (v - lo) / (hi - lo + 1e-8));
  }

  return { run, scale };
}
