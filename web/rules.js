// 확률을 운전자 안내로 바꾸는 규칙. 화면과 무관한 순수 계산.

export const KINDS = ['normal', 'over', 'open', 'short'];

/** 스위치 번호까지 나눈 9가지 확률을 할 일이 같은 4가지로 묶음 */
export function byKind(probs, faults) {
  const sum = { normal: 0, over: 0, open: 0, short: 0 };
  probs.forEach((p, i) => { sum[faults[i].kind] += p; });
  return sum;
}

// 0.5초마다 판단할 때의 값. test/engine.test.mjs가 고장 8가지와 정상 기록으로 확인함
export const RULE = { sure: 0.8, up: 2, down: 4 };

/**
 * 판단 하나하나를 운전자에게 보일 상태로 바꿈.
 * - 첫 판단은 확실하면 그대로 씀. 기록이 고장으로 시작할 수도 있음
 * - 고장은 두 번(1초) 이어지면 알리고, 정상은 네 번(2초) 이어져야 되돌림. 한 번 튄 값에 화면이 바뀌지 않음
 * - check: 알리기 전이지만 정상으로도 보이지 않음. 이때 정상이라고 말하지 않으려고 따로 둠
 * - after: 단선 · 단락 신호가 사라짐. 고쳐진 것으로 보지 않으려고 정상과 나눔
 * - blind: 센서 값이 범위를 벗어나 판단하지 않음(kinds가 null). 이미 알린 고장은 그대로 둠
 */
export function createJudge() {
  let now = null;
  let next = null;
  let count = 0;
  let locked = false;
  const settle = (kind) => {
    now = kind;
    next = null;
    count = 0;
    if (kind === 'open' || kind === 'short') locked = true;
  };
  return {
    push(kinds) {
      if (!kinds) {
        if (now === 'normal') settle(null);
        return now === null || now === 'after' ? 'blind' : now;
      }
      const best = KINDS.reduce((a, b) => (kinds[b] > kinds[a] ? b : a));
      const calm = locked ? 'after' : 'normal';
      const seen = kinds[best] < RULE.sure ? null : best === 'normal' ? calm : best;
      if (now === null) {
        if (seen) settle(seen);
      } else if (seen === null || seen === now) {
        next = null;
        count = 0;
      } else {
        count = seen === next ? count + 1 : 1;
        next = seen;
        if (count >= (seen === calm ? RULE.down : RULE.up)) settle(seen);
      }
      return now === null || (now === 'normal' && best !== 'normal') ? 'check' : now;
    }
  };
}

/**
 * 이어진 같은 상태를 한 구간으로 묶음. from과 to는 states의 순번.
 * 고장 바로 앞의 check는 그 고장의 시작으로 보고, 한 번뿐인 check는 앞 구간에 붙임.
 */
export function toSpans(states) {
  const runs = [];
  states.forEach((kind, i) => {
    const last = runs[runs.length - 1];
    if (last?.kind === kind) last.to = i; else runs.push({ kind, from: i, to: i });
  });
  const out = [];
  runs.forEach((run, i) => {
    const prev = out[out.length - 1];
    const after = runs[i + 1];
    if (run.kind === 'check' && ['over', 'open', 'short'].includes(after?.kind)) after.from = run.from;
    else if (prev && (prev.kind === run.kind || (run.kind === 'check' && run.from === run.to))) prev.to = run.to;
    else out.push({ ...run });
  });
  return out;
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

// 시간 열로 보는 이름. 뒤에 붙은 단위는 무시함: Time, timestamp, time (s), 시간
const TIME = /^(time|timestamp|datetime|date|t|시간|시각)\s*([([].*)?$/;

/** 시간 한 칸을 숫자로. 숫자는 그대로(초인지 밀리초인지 모름), 12:00:01.5나 날짜는 초로 */
function toTime(cell) {
  if (cell === '') return NaN;
  if (Number.isFinite(Number(cell))) return Number(cell);
  const hms = cell.match(/^(\d+):(\d{2}):(\d{2}(?:\.\d+)?)$/);
  return hms ? hms[1] * 3600 + hms[2] * 60 + Number(hms[3]) : Date.parse(cell) / 1000;
}

/** 시간 열이 0.1초 간격으로 이어지는지. 문제가 없으면 null */
function clockError(times) {
  const pace = (times[times.length - 1] - times[0]) / (times.length - 1);
  for (let i = 0; i < times.length; i += 1) {
    if (!Number.isFinite(times[i])) return { error: 'time', detail: String(i + 2) };
    if (times[i] < times[i - 1]) return { error: 'order', detail: String(i + 2) };
  }
  // 0.1은 초, 100은 밀리초로 적은 것
  const unit = [1, 1000].find((u) => Math.abs(pace / u - 0.1) < 0.01);
  if (!unit) return { error: 'pace', detail: String(Number(pace.toPrecision(3))) };
  const hole = times.findIndex((t, i) => t - times[i - 1] > 2 * unit);
  return hole > 0 ? { error: 'gap', detail: String(hole + 2) } : null;
}

/**
 * CSV 글을 100줄 이상 × 8열 숫자로 읽음.
 * 첫 줄 이름으로 열을 찾고, 순서나 다른 열은 상관없음. 시간 열이 있으면 0.1초 간격인지 확인함.
 * @returns {{rows:number[][], timed:boolean}|{error:string, detail?:string}}
 */
export function parseCsv(text) {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((l) => l.trim());
  if (!lines.length) return { error: 'empty' };
  const cut = [',', ';', '\t'].reduce((a, b) => (lines[0].split(b).length > lines[0].split(a).length ? b : a));
  const clean = (c) => c.trim().replace(/^"|"$/g, '').trim();
  const head = lines[0].split(cut).map((c) => clean(c).toLowerCase().replace(/^i_/, 'i'));
  const at = NAMES.map((n) => head.indexOf(n.toLowerCase()));
  const missing = NAMES.filter((_, i) => at[i] < 0);
  if (missing.length) return { error: 'columns', detail: missing.join(', ') };
  const clock = head.findIndex((h) => TIME.test(h));
  const rows = [];
  const times = [];
  for (let i = 1; i < lines.length; i += 1) {
    const cells = lines[i].split(cut).map(clean);
    const row = at.map((c) => (cells[c] ? Number(cells[c]) : NaN));
    if (row.some((v) => !Number.isFinite(v))) return { error: 'number', detail: String(i + 1) };
    rows.push(row);
    if (clock >= 0) times.push(toTime(cells[clock] ?? ''));
  }
  if (rows.length < 100) return { error: 'short', detail: String(rows.length) };
  return (clock >= 0 && clockError(times)) || { rows, timed: clock >= 0 };
}

/**
 * 끝 줄 번호를 주면 그 10초에서 학습 범위를 벗어난 열을 돌려주는 함수를 만듦.
 * 100줄 중 5줄 넘게 벗어난 열만 셈. 범위 양쪽에 폭의 10%만큼 여유를 두되,
 * 온도가 뜨거운 쪽은 여유를 두지 않음. 학습한 것보다 뜨거우면 모델이 단락으로 잘못 읽음.
 * hot: 온도 숫자가 아래로 벗어남. 숫자가 작을수록 뜨거우므로 학습한 것보다 뜨겁다는 뜻
 */
export function createSight(rows, meta) {
  const [lo, hi] = meta.range;
  // 처음부터 그 줄까지 벗어난 줄 수. 창마다 다시 세지 않으려는 것
  const sums = NAMES.map((name, c) => {
    const room = (hi[c] - lo[c]) * 0.1;
    const low = new Uint32Array(rows.length + 1);
    const high = new Uint32Array(rows.length + 1);
    rows.forEach((r, i) => {
      low[i + 1] = low[i] + (r[c] < lo[c] - (name.startsWith('T') ? 0 : room));
      high[i + 1] = high[i] + (r[c] > hi[c] + room);
    });
    return { low, high };
  });
  return (end) => NAMES.map((name, c) => {
    const low = sums[c].low[end] - sums[c].low[end - 100];
    const high = sums[c].high[end] - sums[c].high[end - 100];
    return { name, out: low + high, hot: name.startsWith('T') && low > high };
  }).filter(({ out }) => out > 5);
}
