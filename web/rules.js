// 확률을 운전자 안내로 바꾸는 규칙. 화면과 무관한 순수 계산.

export const KINDS = ['normal', 'over', 'open', 'short'];

/** 스위치 번호까지 나눈 9가지 확률을 할 일이 같은 4가지로 묶음 */
export function byKind(probs, faults) {
  const sum = { normal: 0, over: 0, open: 0, short: 0 };
  probs.forEach((p, i) => { sum[faults[i].kind] += p; });
  return sum;
}

// 0.5초마다 판단할 때의 값. 검증 구간으로 고르고 시험 구간으로 확인함
export const RULE = { sure: 0.8, up: 2, down: 4 };

/**
 * 한 번 튄 값에 화면이 바뀌지 않게 함.
 * 고장은 두 번(1초) 이어지면 알리고, 정상은 네 번(2초) 이어져야 되돌림.
 */
export function createJudge() {
  let now = 'normal';
  let next = null;
  let count = 0;
  return {
    push(kinds) {
      const best = KINDS.reduce((a, b) => (kinds[b] > kinds[a] ? b : a));
      const seen = kinds[best] >= RULE.sure ? best : now;
      if (seen === now) {
        next = null;
        count = 0;
      } else {
        count = seen === next ? count + 1 : 1;
        next = seen;
        if (count >= (seen === 'normal' ? RULE.down : RULE.up)) {
          now = seen;
          next = null;
          count = 0;
        }
      }
      return now;
    }
  };
}

// 온도 환산. thermistor_calib_data의 3,067줄로 구한 식이며 오차는 5도쯤
export function toCelsius(adc) {
  const ohm = 10000 / (1023 / adc - 1);
  return 1 / (CAL.a + CAL.b * Math.log(ohm)) - 273.15;
}
const CAL = { a: 0.00114778, b: 0.000233449 };

// 전류 환산. 원본 변환 코드의 0.074A/눈금
export const toAmp = (adc) => 0.074 * (adc - 512);

/** 한 구간에서 전류가 오르내린 폭(위아래 5%를 뺀 값) */
export function swing(rows, channel) {
  const v = rows.map((r) => r[channel]).sort((a, b) => a - b);
  const cut = Math.floor(v.length * 0.05);
  return toAmp(v[v.length - 1 - cut]) - toAmp(v[cut]);
}

const NAMES = ['Ia', 'Ib', 'VDC', 'IDC', 'T1', 'T2', 'T3', 'VD'];

/**
 * CSV 글을 100줄 이상 × 8칸 숫자로 읽음.
 * 첫 줄 이름으로 칸을 찾고, 순서나 다른 칸은 상관없음.
 * @returns {{rows:number[][]}|{error:string, detail?:string}}
 */
export function parseCsv(text) {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((l) => l.trim());
  if (!lines.length) return { error: 'empty' };
  const cut = [',', ';', '\t'].reduce((a, b) => (lines[0].split(b).length > lines[0].split(a).length ? b : a));
  const head = lines[0].split(cut).map((c) => c.trim().replace(/^"|"$/g, '').toLowerCase().replace(/^i_/, 'i'));
  const at = NAMES.map((n) => head.indexOf(n.toLowerCase()));
  const missing = NAMES.filter((_, i) => at[i] < 0);
  if (missing.length) return { error: 'columns', detail: missing.join(', ') };
  const rows = [];
  for (let i = 1; i < lines.length; i += 1) {
    const cells = lines[i].split(cut);
    const row = at.map((c) => (cells[c]?.trim() ? Number(cells[c].trim().replace(/^"|"$/g, '')) : NaN));
    if (row.some((v) => !Number.isFinite(v))) return { error: 'number', detail: String(i + 1) };
    rows.push(row);
  }
  if (rows.length < 100) return { error: 'short', detail: String(rows.length) };
  return { rows };
}

/**
 * 배운 범위를 벗어난 칸을 찾음. 100줄 중 5줄 넘게 벗어나면 판단하지 않음.
 * 범위 양쪽에 폭의 10%만큼 여유를 둠.
 */
export function outOfRange(rows, meta) {
  const [lo, hi] = meta.range;
  return NAMES.filter((_, c) => {
    const room = (hi[c] - lo[c]) * 0.1;
    const out = rows.filter((r) => r[c] < lo[c] - room || r[c] > hi[c] + room).length;
    return out > rows.length * 0.05;
  });
}
