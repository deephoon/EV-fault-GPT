import { KINDS, byKind, createJudge, createSight, parseCsv, swing, toAmp, toCelsius, toSpans } from './rules.js';

const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const HZ = 10;
const WIN = 100;
// 판단 간격(줄). 0.5초
const STEP = 5;
// 한 번에 확인할 수 있는 파일 길이(줄). 1시간
const MAX_ROWS = 36000;
// 안내가 바뀐 직후 이만큼(밀리초)은 단추를 무시함. 두 번 눌러 안전 단계를 건너뛰지 않게
const HOLD = 700;

/**
 * 운전자에게 할 말. 한 번에 한 가지만 보여 주고, 마치면 다음으로 넘어감.
 * 과열 때 급가속 금지, 정차 뒤 식히기, 화재 때 대피와 신고, 주황색 전선 금지는
 * 현대 · 기아 전기차 사용 설명서의 안내를 따름.
 */
const SAY = {
  wait: [{ say: '판단하는 중입니다', why: '' }],
  check: [{ say: '이상 신호를 확인하고 있습니다', why: '급하게 속도를 올리지 마세요. 곧 할 일을 알려 드립니다.' }],
  blind: [{ say: '고장을 판단할 수 없습니다', why: '센서 값이 학습한 범위를 벗어났습니다.' }],
  after: [{ say: '점검을 받기 전에는 운전하지 마세요', why: '이상 신호는 사라졌지만 다시 나타날 수 있습니다. 서비스센터에 연락하세요.' }],
  normal: [{ say: '이상 신호가 없습니다', why: '평소처럼 운전하세요.' }],
  over: [
    { say: '급하게 속도를 올리지 마세요', why: '모터에 전기를 보내는 스위치가 뜨겁습니다. 가까운 안전한\u00a0곳에 세워 식혀야 합니다.', next: '세웠습니다' },
    { say: '시동을 끄세요', why: '전기가 흐르지 않아야 식습니다.', next: '껐습니다' },
    { say: '식을 때까지 기다리세요', why: '식은 뒤에도 알림이 다시 뜨면 서비스센터에서 점검을 받으세요.' }
  ],
  open: [
    { say: '속도를 줄여 안전한\u00a0곳에 세우세요', why: '모터에 전기를 보내는 스위치 하나가 끊겼습니다. 힘이 약해지거나 차가 떨릴 수 있습니다.', next: '세웠습니다' },
    { say: '시동을 끄세요', why: '다시 출발하지 마세요.', next: '껐습니다' },
    { say: '서비스센터에 연락하세요', why: '모터에 전기를 보내는 인버터 점검이 필요하다고 말하세요.' }
  ],
  short: [
    { say: '비상등을 켜고 안전한\u00a0곳에 세우세요', why: '모터에 전기를 보내는 스위치가 붙어 떨어지지 않습니다. 갑자기 힘을 잃을 수 있습니다.', next: '세웠습니다' },
    { say: '시동을 끄고 내리세요', why: '주황색 전선은 고전압이니 만지지 마세요.', next: '내렸습니다' },
    { say: '차에서 떨어져 긴급출동을 부르세요', why: '점검을 받기 전에는 다시 출발하지 마세요.' }
  ]
};
const KIND_NAME = { normal: '정상', over: '과열', open: '단선', short: '단락', check: '확실하지 않음', blind: '판단하지 못함', after: '신호가 정상으로 돌아옴' };
// 고장 난 자리. 번호는 스위치 한 쌍, u는 위쪽 l은 아래쪽
const PLACE = { F1: ['2u'], F2: ['3l'], F3: ['1l'], F4: ['2u'], F5: ['3u'], F6: ['1u', '1l'], F7: ['1u', '1l', '2u', '2l'], F8: ['3u', '3l'] };

let meta;
let replay;
// 준비를 마친 일꾼. 비어 있으면 판단할 수 없는 상태
let workers = [];
// 준비 중인 것까지 만든 일꾼 모두. 멈출 때 빠짐없이 끄려는 것
let hired = [];
let normal;

const S = {
  id: null, rows: [], t: WIN, playing: false, sound: false,
  // 시계의 0초가 되는 줄. 녹화는 첫 판단이 나오는 자리, 내 파일은 파일의 처음
  zero: WIN,
  // 자리를 옮길 때마다 올라감. 옛 자리의 답은 버림
  run: 0,
  // asked: 판단을 마친 끝 줄, until: 화면에 보일 첫 판단의 끝 줄, judged: 화면에 보인 끝 줄
  asked: 0, until: 0, judged: 0, busy: false,
  // since: 자리를 옮긴 때. 새 안내가 나오면 0. held: 옮기기 전 안내, fresh: 다른 기록을 열어 처음부터 안내함
  since: 0, held: null, fresh: true,
  // 답을 기다리기 시작한 때. 기다리는 답이 없으면 0
  sentAt: 0,
  judge: createJudge(), sight: () => [], kind: 'wait', step: 0, shownAt: 0, last: null
};

/* ---------- 모델 ---------- */

/** 판단 모델을 맡은 일꾼 하나. 준비됐다는 답이 와야 씀 */
function hire(buffer) {
  return new Promise((ready, stop) => {
    const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const late = setTimeout(() => stop(new Error('판단 모델 준비가 20초를 넘김')), 20000);
    hired.push(w);
    w.jobs = new Map();
    w.onerror = (e) => { clearTimeout(late); stop(e); if (workers.length) crash(e); };
    w.onmessage = ({ data }) => {
      if (data.ready) { clearTimeout(late); ready(w); return; }
      w.jobs.get(data.id)?.done(data);
    };
    w.postMessage({ meta, buffer });
  });
}

async function load() {
  $('say').textContent = '판단 모델을 불러오는 중입니다';
  $('reason').textContent = '';
  $('next').hidden = true;
  try {
    const get = async (path, kind) => {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`${path} ${res.status}`);
      return res[kind]();
    };
    const [m, r, buffer] = await Promise.all([get('data/meta.json', 'json'), get('data/replay.json', 'json'), get('data/model.bin', 'arrayBuffer')]);
    meta = m;
    replay = r;
    const n = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    workers = await Promise.all(Array.from({ length: n }, () => hire(buffer)));
  } catch (err) {
    crash(err, '불러오지 못했습니다', '인터넷 연결을 확인한 뒤 다시 시도하세요.');
    return;
  }
  normal = summary(replay.F0.rows);
  $('all').innerHTML = meta.faults.map((f) => `<button type="button" data-rec="${f.id}" aria-pressed="false">${f.name}</button>`).join('');
  $('toggle').disabled = false;
  $('seek').disabled = false;
  drawBridge([]);
  // 정상 6초 뒤 과열로 넘어가는 녹화부터 보여 줌
  open('F6');
}

/** 판단이 멈추면 마지막 안내를 그대로 두지 않음. 정상이라는 옛 답이 남을 수 있음 */
function crash(err, title = '판단이 멈췄습니다', why = '지금은 고장을 알려 드릴 수 없습니다. 다시 시도하세요.') {
  console.error(err);
  const old = hired;
  hired = [];
  workers = [];
  old.forEach((w) => { w.terminate(); w.jobs.forEach((job) => job.stop(err)); });
  S.run += 1;
  S.since = 0;
  play(false);
  show('wait');
  $('say').textContent = title;
  $('reason').textContent = why;
  $('next').textContent = '다시 시도';
  $('next').hidden = false;
  $('toggle').disabled = true;
  $('seek').disabled = true;
  if ($('going')) { check += 1; say('<p>판단이 멈춰 확인을 마치지 못했습니다. 위 화면에서 다시 시도한 뒤 파일을 넣으세요.</p>'); }
}

let jobId = 0;
/** 끝 줄 번호까지의 10초를 판단함. 10초 넘게 답이 없으면 멈춘 것으로 봄 */
function think(rows, end, w = workers[0]) {
  jobId += 1;
  const id = jobId;
  return new Promise((done, stop) => {
    const finish = (tell) => (value) => { clearTimeout(late); w.jobs.delete(id); tell(value); };
    const job = { done: finish(done), stop: finish(stop) };
    const late = setTimeout(() => job.stop(new Error('판단이 10초를 넘김')), 10000);
    w.jobs.set(id, job);
    w.postMessage({ id, rows: rows.slice(end - WIN, end) });
  });
}

/* ---------- 재생 ---------- */

function open(id, custom) {
  S.id = id;
  S.rows = custom?.rows ?? replay[id].rows;
  S.sight = createSight(S.rows, meta);
  S.zero = custom ? 0 : WIN;
  S.fresh = true;
  $('source').textContent = custom
    ? `${custom.name} 파일을 재생하고 있습니다.`
    : '실험실 모터에서 잰 데이터입니다. 실제 차와 연결되어 있지 않습니다.';
  $('seek').min = (WIN - S.zero) / HZ;
  $('seek').max = (S.rows.length - S.zero) / HZ;
  const kind = meta.faults.find((f) => f.id === id)?.kind;
  document.querySelectorAll('[data-rec]').forEach((b) => {
    const mine = b.closest('.pick') ? meta.faults.find((f) => f.id === b.dataset.rec).kind === kind : b.dataset.rec === id;
    b.setAttribute('aria-pressed', String(mine));
  });
  seek(custom?.at ?? WIN);
  play(true);
}

/** 자리를 옮기면 앞 1.5초부터 다시 판단해 그 자리의 안내를 되살림. 되짚는 동안의 판단은 화면에 보이지 않음 */
function seek(t) {
  S.t = Math.max(WIN, Math.min(S.rows.length, t));
  S.run += 1;
  S.judge = createJudge();
  S.until = Math.floor(S.t / STEP) * STEP;
  S.asked = Math.max(WIN, S.until - STEP * 3) - STEP;
  if (!S.since) {
    S.since = performance.now();
    S.held = { kind: S.kind, step: S.step };
  }
  work();
  paint();
}

function play(on) {
  if (on && S.t >= S.rows.length) seek(WIN);
  S.playing = on;
  $('toggle').textContent = on ? '멈춤' : S.t >= S.rows.length && S.rows.length ? '다시 재생' : '재생';
}

/** 아직 판단하지 않은 자리를 하나씩 판단함. 여러 개를 미리 맡기지 않아 자리를 옮기면 바로 새 자리부터 봄 */
async function work() {
  if (S.busy) return;
  S.busy = true;
  try {
    while (workers.length && S.asked + STEP <= S.t) {
      const { run, rows } = S;
      const end = S.asked + STEP;
      const bad = S.sight(end);
      S.sentAt = performance.now();
      const answer = bad.length ? {} : await think(rows, end);
      S.sentAt = 0;
      if (run !== S.run) continue;
      S.asked = end;
      const kind = S.judge.push(answer.probs && byKind(answer.probs, meta.faults));
      if (end < S.until) continue;
      S.last = { ...answer, end, bad };
      S.judged = end;
      settle(kind);
      explain();
    }
  } catch (err) {
    // 이미 멈춘 뒤에 돌아온 답이면 다시 알리지 않음
    if (workers.length) crash(err);
  }
  S.busy = false;
}

/** 판단 결과를 화면에 반영함. 같은 안내면 그대로 두고, 같은 고장 안에서 자리를 옮겼으면 하던 단계를 이어 감 */
function settle(kind) {
  if (S.fresh) show(kind);
  else if (kind !== S.kind) show(kind, S.since && kind === S.held?.kind ? S.held.step : 0);
  S.fresh = false;
  S.since = 0;
}

let before = 0;
function frame(now) {
  const dt = Math.min(0.25, (now - before) / 1000);
  before = now;
  // 새 자리의 판단이 늦으면 옛 안내를 내림. 재생 중에 답이 2초 넘게 없으면 정상이라는 옛 안내도 내림
  const late = (S.since && now - S.since > 400) || (S.sentAt && now - S.sentAt > 2000 && ['normal', 'check'].includes(S.kind));
  if (late && S.kind !== 'wait' && workers.length) show('wait');
  if (S.playing && !S.since) {
    // 판단이 밀리는 기기에서는 시계가 판단보다 1초 넘게 앞서지 않음
    S.t = Math.min(S.rows.length, S.t + dt * HZ, Math.max(S.t, S.judged + STEP * 2));
    work();
    if (S.t >= S.rows.length) play(false);
    paint();
  }
  requestAnimationFrame(frame);
}

const mmss = (sec) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, '0')}`;

function paint() {
  const sec = (S.t - S.zero) / HZ;
  $('seek').value = sec;
  // 화면을 읽어 주는 도구가 매번 다시 읽지 않게 바뀔 때만 씀
  if ($('clock').textContent !== mmss(sec)) {
    $('clock').textContent = mmss(sec);
    $('seek').setAttribute('aria-valuetext', mmss(sec));
  }
  wave();
}

/** 최근 10초의 모터 전류. 지금이 오른쪽 끝 */
function wave() {
  const c = $('wave');
  const { clientWidth: w, clientHeight: h } = c;
  const dpr = Math.min(2, devicePixelRatio || 1);
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  if (!S.rows.length) return;
  // 움직임을 줄인 사람에게는 0.5초마다 한 번씩만 옮김
  const t = calm.matches ? Math.floor(S.t / STEP) * STEP : S.t;
  const first = Math.max(0, Math.floor(t) - WIN);
  g.beginPath();
  for (let i = first; i < Math.min(S.rows.length, Math.ceil(t) + 1); i += 1) {
    const x = w - ((t - i - 1) / (WIN - 1)) * w;
    const y = h / 2 - ((S.rows[i][0] - 512) / 165) * (h / 2 - 4);
    if (i === first) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.lineWidth = 2;
  g.lineJoin = 'round';
  g.strokeStyle = getComputedStyle($('drive')).color;
  g.stroke();
}

/* ---------- 운전자 안내 ---------- */

function show(kind, step = 0) {
  S.kind = kind;
  S.step = step;
  S.shownAt = performance.now();
  document.body.dataset.kind = kind;
  const now = SAY[kind][step];
  $('say').textContent = now.say;
  $('reason').textContent = kind === 'blind' ? blindReason(S.last.bad) : now.why;
  $('next').textContent = now.next ?? '';
  $('next').hidden = !now.next;
  $('back').hidden = step === 0;
  $('smoke').hidden = !['over', 'open', 'short'].includes(kind);
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(document.body).getPropertyValue('--a').trim();
  wave();
  speak();
}

/** 어느 센서 때문에 판단하지 못하는지. 온도가 높은 쪽으로 벗어났으면 그것부터 알림 */
function blindReason(bad) {
  const hot = bad.filter((b) => b.hot).map((b) => `${b.name[1]}번`);
  return hot.length
    ? `${hot.join(', ')} 스위치 온도가 학습한 범위보다 높게 나옵니다. 안전한\u00a0곳에 세워 식히세요.`
    : `${bad.map((b) => b.name).join(', ')} 센서 값이 학습한 범위를 벗어났습니다. 센서와 연결을 확인하세요.`;
}

function speak() {
  if (!('speechSynthesis' in window)) return;
  speechSynthesis.cancel();
  // 곧 바뀔 말은 읽지 않음. 바로 뒤의 할 일이 끊김
  if (!S.sound || S.kind === 'wait' || S.kind === 'check') return;
  const u = new SpeechSynthesisUtterance(`${$('say').textContent}. ${$('reason').textContent}`);
  u.lang = 'ko-KR';
  speechSynthesis.speak(u);
}

/** 단계를 옮김. 안내가 막 바뀌었으면 무시함 */
function move(by) {
  if (performance.now() - S.shownAt < HOLD) return;
  // 차를 세웠으니 녹화도 멈춤
  play(false);
  show(S.kind, S.step + by);
  // 누른 단추가 사라지면 키보드 초점을 문장으로 옮김
  if ($(by > 0 ? 'next' : 'back').hidden) { $('say').tabIndex = -1; $('say').focus({ preventScroll: true }); }
}
$('next').addEventListener('click', () => { if (workers.length) move(1); else load(); });
$('back').addEventListener('click', () => move(-1));
// 누르고 있는 키가 단계를 잇달아 넘기지 않게
document.querySelector('.act').addEventListener('keydown', (e) => { if (e.repeat) e.preventDefault(); });

$('sound').addEventListener('click', () => {
  S.sound = !S.sound;
  $('sound').textContent = S.sound ? '소리 끄기' : '소리 켜기';
  if (workers.length) speak();
});
if (!('speechSynthesis' in window)) $('sound').hidden = true;

/* ---------- 판단 근거 ---------- */

function summary(rows) {
  const mean = (c) => rows.reduce((a, r) => a + toCelsius(r[c]), 0) / rows.length;
  return [swing(rows, 0), swing(rows, 1), mean(4), mean(5), mean(6)];
}

function explain() {
  const { probs, top, cam = [], end, bad } = S.last;
  const kinds = probs && byKind(probs, meta.faults);
  const best = kinds ? KINDS.reduce((a, b) => (kinds[b] > kinds[a] ? b : a)) : 'normal';
  const pct = (p) => Math.min(99, Math.round(p * 100));
  const fault = meta.faults[top];
  const sure = probs?.[top] >= 0.8;
  $('verdict').textContent = !probs
    ? `${bad.map((b) => b.name).join(', ')} 센서 값이 범위를 벗어나 판단하지 않았습니다`
    : best === 'normal'
      ? `정상일 가능성이 ${pct(kinds.normal)}%입니다`
      : sure
        ? `${fault.name}일 가능성이 ${pct(probs[top])}%입니다`
        : `${KIND_NAME[best]}일 가능성이 ${pct(kinds[best])}%입니다. 어느 스위치인지는 확실하지 않습니다`;

  // 녹화에 붙은 정답. 스위치 번호는 틀릴 수 있어 함께 보여 줌
  const onset = replay[S.id]?.onset ?? 0;
  const real = S.id && (end > onset ? meta.faults.find((f) => f.id === S.id) : meta.faults[0]);
  $('truth').textContent = real ? `이 기록의 실제 상태는 ${real.name}입니다.` : '';

  const rows = S.rows.slice(end - WIN, end);
  const now = summary(rows);
  const names = ['모터 전류 A상이 오르내린 폭', '모터 전류 B상이 오르내린 폭', '1번 스위치 온도', '2번 스위치 온도', '3번 스위치 온도'];
  $('compare').innerHTML = names.map((name, i) => {
    const amp = i < 2;
    // 전류는 1/4 넘게, 온도는 6도 넘게 다르면 굵게 표시
    const odd = amp ? Math.abs(now[i] / normal[i] - 1) > 0.25 : Math.abs(now[i] - normal[i]) > 6;
    const text = (v) => (amp ? `${v.toFixed(1)}A` : `약 ${Math.round(v)}°C`);
    return `<tr${odd ? ' class="odd"' : ''}><th scope="row">${name}</th><td>${text(now[i])}</td><td>${text(normal[i])}</td></tr>`;
  }).join('');

  // 스위치 번호가 확실할 때만 그림에 표시함
  drawBridge(sure ? PLACE[fault.id] ?? [] : [], best);
  drawTrace(rows, cam, best);

  const order = (probs ?? []).map((p, i) => [p, meta.faults[i].name]).sort((a, b) => b[0] - a[0]).slice(0, 4);
  $('odds').innerHTML = order.map(([p, name]) => `<li><span>${name}</span><i style="--p:${p < 0.005 ? 0 : (p * 100).toFixed(1)}" aria-hidden="true"></i><b>${p < 0.005 ? '0' : pct(p)}%</b></li>`).join('');
}

/** 스위치 여섯 개. 끊기면 벌어지고, 붙어 버리면 이어지고, 뜨거우면 번짐 */
function drawBridge(bad, kind) {
  let s = '<path class="wire" d="M20 30H300M20 220H300"/><text x="20" y="20">+</text><text x="20" y="242">−</text>';
  [1, 2, 3].forEach((n) => {
    const x = 70 + (n - 1) * 90;
    const tap = 110 + (n - 1) * 15;
    s += `<path class="wire" d="M${x} 30V60M${x} 100V150M${x} 190V220M${x} ${tap}H320"/><circle cx="${x}" cy="${tap}" r="3" fill="#8a9693"/>`;
    [['u', 60], ['l', 150]].forEach(([side, y]) => {
      const hit = bad.includes(`${n}${side}`);
      if (hit && kind === 'over') s += `<circle class="heat" cx="${x}" cy="${y + 20}" r="30"/>`;
      const arm = hit && kind === 'short' ? `M${x} ${y}V${y + 40}` : hit && kind === 'open' ? `M${x} ${y + 40}l-26 -20M${x} ${y}v4` : `M${x} ${y + 40}l-14 -36M${x} ${y}v2`;
      s += `<path class="sw${hit ? ' bad' : ''}" d="${arm}"/>`;
    });
    const mine = bad.some((b) => b.startsWith(String(n)));
    s += `<text x="${x}" y="20" text-anchor="middle"${mine ? ' class="bad-text"' : ''}>${n}번</text>`;
  });
  s += '<circle class="wire" cx="334" cy="125" r="21" style="fill:var(--paper)"/><text x="334" y="130" text-anchor="middle">모터</text>';
  $('bridge').innerHTML = s;
  $('bridge-cap').textContent = {
    over: '배터리의 전기를 모터로 보내는 스위치입니다. 색이 칠해진 곳이 뜨겁습니다.',
    open: '배터리의 전기를 모터로 보내는 스위치입니다. 굵은 선이 끊겨 이어지지 않습니다.',
    short: '배터리의 전기를 모터로 보내는 스위치입니다. 굵은 선이 붙어 떨어지지 않습니다.'
  }[bad.length ? kind : ''] ?? '배터리의 전기를 모터로 보내는 스위치 여섯 개입니다.';
}

function drawTrace(rows, cam, kind) {
  const hot = kind === 'over';
  // 과열이면 가장 뜨거운 스위치 둘, 그 밖에는 모터 전류 두 줄
  const picked = hot
    ? [4, 5, 6].map((c) => [`${c - 3}번`, rows.map((r) => toCelsius(r[c]))]).sort((a, b) => Math.max(...b[1]) - Math.max(...a[1])).slice(0, 2)
    : [0, 1].map((c) => ['AB'[c] + '상', rows.map((r) => toAmp(r[c]))]);
  const lines = picked.map(([, line]) => line);
  const flat = lines.flat();
  const lo = hot ? 20 : -12;
  const hi = hot ? Math.max(55, ...flat) : 12;
  const y = (v) => 210 - ((v - lo) / (hi - lo)) * 200;
  const marked = cam.some((v) => v > 0.25);
  $('trace').innerHTML = cam.map((v, i) => (v > 0.25 ? `<rect x="${i * 10}" y="0" width="10" height="220" shape-rendering="crispEdges" opacity="${(v * 0.28).toFixed(3)}"/>` : '')).join('')
    + lines.map((l) => `<polyline points="${l.map((v, i) => `${i * 10 + 5},${y(v).toFixed(1)}`).join(' ')}"/>`).join('');
  $('trace-cap').textContent = `최근 10초의 ${hot ? '스위치 온도' : '모터 전류'}입니다. 진한 선이 ${picked[0][0]}, 옅은 선이 ${picked[1][0]}입니다.${marked ? ' 색이 칠해진 구간을 주로 보고 판단했습니다.' : ''}`;
}

/* ---------- 내 데이터 ---------- */

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const say = (html) => { $('report').innerHTML = html; };
let check = 0;

async function readFile(file) {
  check += 1;
  const mark = check;
  if (!workers.length) { say('<p>판단 모델을 아직 불러오지 못했습니다. 잠시 뒤 다시 넣으세요.</p>'); return; }
  // 1시간을 담아도 5MB를 넘지 않음
  if (file.size > 20e6) { say('<p>파일이 너무 큽니다. 1시간이 넘지 않게 나눠 넣으세요.</p>'); return; }
  const got = parseCsv(await file.text());
  if (mark !== check) return;
  const wrong = {
    empty: () => '빈 파일입니다.',
    columns: (d) => `첫 줄에서 ${esc(d)} 열을 찾지 못했습니다. 열 이름을 확인하세요.`,
    time: (d) => `${esc(d)}번째 줄의 시간을 읽지 못했습니다. 고친 뒤 다시 넣으세요.`,
    order: (d) => `${esc(d)}번째 줄에서 시간이 거꾸로 갑니다. 시간 순서대로 정렬해 다시 넣으세요.`,
    gap: (d) => `${esc(d)}번째 줄에서 시간이 2초 넘게 끊깁니다. 이어서 잰 구간별로 나눠 넣으세요.`,
    pace: (d) => `시간 열의 간격이 평균 ${esc(d)}입니다. 0.1초마다 한 줄이 되게 맞춰 넣으세요.`,
    number: (d) => `${esc(d)}번째 줄에 숫자가 아니거나 빈 값이 있습니다. 고친 뒤 다시 넣으세요.`,
    short: (d) => `데이터가 ${esc(d)}줄입니다. 10초(100줄) 이상 필요합니다.`
  }[got.error];
  if (wrong) { say(`<p>${wrong(got.detail)}</p>`); return; }
  if (got.rows.length > MAX_ROWS) { say('<p>1시간(36,000줄)까지 확인할 수 있습니다. 나눠서 넣으세요.</p>'); return; }
  const { rows } = got;
  const ends = [];
  for (let e = WIN; e <= rows.length; e += STEP) ends.push(e);
  const sight = createSight(rows, meta);
  const blocked = ends.map(sight);
  if (blocked.every((b) => b.length)) {
    const names = [...new Set(blocked.flat().map((b) => b.name))].join(', ');
    say(`<p>${names} 값이 학습 범위를 벗어나 판단하지 않았습니다. 단위를 바꾸지 않은 0~1023 숫자인지, 같은 종류의 센서인지 확인하세요.${
      blocked.flat().some((b) => b.hot) ? ' 센서가 맞다면 학습할 때보다 뜨겁다는 뜻이니 온도부터 확인하세요.' : ''}</p>`);
    return;
  }
  const answers = new Array(ends.length);
  let done = 0;
  let at = 0;
  say('<p id="going">확인하는 중입니다. 0%</p><button id="quit" type="button">그만두기</button>');
  $('quit').onclick = () => { check += 1; say('<p>확인을 그만뒀습니다.</p>'); };
  try {
    await Promise.all(workers.map(async (w) => {
      while (at < ends.length && mark === check) {
        const i = at;
        at += 1;
        if (!blocked[i].length) answers[i] = await think(rows, ends[i], w);
        done += 1;
        if (mark === check && done % 10 === 0) $('going').textContent = `확인하는 중입니다. ${Math.floor((done / ends.length) * 100)}%`;
      }
    }));
  } catch (err) {
    if (mark === check && workers.length) crash(err);
    return;
  }
  if (mark !== check) return;

  const judge = createJudge();
  const spans = toSpans(answers.length ? ends.map((_, i) => judge.push(answers[i] ? byKind(answers[i].probs, meta.faults) : null)) : []);
  // 첫 판단은 처음 10초를 모두 본 결과라 0초부터 표시함
  const sec = (i, edge) => (i === 0 && !edge ? 0 : (ends[i] + (edge ? 0 : -STEP)) / HZ);
  const some = (...names) => spans.filter((s) => names.includes(s.kind)).length;
  /** 구간 이름. 고장이면 그 구간에서 가장 자주 나온 스위치까지 */
  const label = (s) => {
    const votes = {};
    for (let i = s.from; i <= s.to; i += 1) if (answers[i] && meta.faults[answers[i].top].kind === s.kind) votes[answers[i].top] = (votes[answers[i].top] ?? 0) + 1;
    const [id] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0] ?? [];
    if (s.kind === 'blind') {
      const bad = blocked.slice(s.from, s.to + 1).flat();
      const names = [...new Set(bad.map((b) => b.name))].join(', ');
      return `${KIND_NAME.blind} (${bad.every((b) => b.hot) ? `${names} 온도가 학습한 범위보다 높음` : `${names} 값이 범위를 벗어남`})`;
    }
    return s.kind === 'normal' || id === undefined ? KIND_NAME[s.kind] : meta.faults[id].name;
  };
  const faults = some('over', 'open', 'short');
  const unread = [some('blind') && `판단하지 못한 구간이 ${some('blind')}곳`, some('check') && `확실하지 않은 구간이 ${some('check')}곳`].filter(Boolean).join(', ');
  say(`<p>${mmss(rows.length / HZ)} 길이의 데이터를 확인했습니다. ${faults ? `고장으로 보이는 구간이 ${faults}곳 있습니다.` : '고장으로 보이는 구간이 없습니다.'}${
    unread ? ` ${faults ? '' : '다만 '}${unread} 있습니다.` : ''}${got.timed ? '' : ' 시간 열이 없어 1초에 10번 잰 것으로 보고 계산했습니다.'}</p>
    <div class="strip" aria-hidden="true">${spans.map((s) => `<span class="k-${s.kind}" style="flex:${s.to - s.from + 1}"></span>`).join('')}</div>
    <ol class="spans">${spans.map((s, i) => `<li><span>${mmss(sec(s.from))}~${mmss(i === spans.length - 1 ? rows.length / HZ : sec(s.to, true))}</span><span>${label(s)}</span><button type="button" data-span="${i}">이때 보기<span class="sr">, ${label(s)}</span></button></li>`).join('')}</ol>`);
  $('report').querySelectorAll('[data-span]').forEach((b) => {
    b.onclick = () => {
      open(null, { rows, name: file.name, at: ends[spans[Number(b.dataset.span)].from] });
      $('drive').scrollIntoView();
      $('toggle').focus({ preventScroll: true });
    };
  });
}

$('file').addEventListener('change', (e) => {
  const [file] = e.target.files;
  // 같은 파일을 고쳐 다시 넣어도 알아채도록 비움
  e.target.value = '';
  if (file) readFile(file);
});
['dragenter', 'dragover'].forEach((n) => $('drop').addEventListener(n, (e) => { e.preventDefault(); $('drop').classList.add('over'); }));
$('drop').addEventListener('dragleave', (e) => { if (!$('drop').contains(e.relatedTarget)) $('drop').classList.remove('over'); });
$('drop').addEventListener('drop', (e) => {
  e.preventDefault();
  $('drop').classList.remove('over');
  if (e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]);
});
$('sample').addEventListener('click', () => {
  if (!replay) return;
  const csv = ['Ia,Ib,VDC,IDC,T1,T2,T3,VD', ...replay.F7.rows.map((r) => r.join(','))].join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'motor-sample.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

/* ---------- 조작 ---------- */

document.addEventListener('click', (e) => {
  const rec = e.target.closest('[data-rec]');
  if (!rec || !workers.length) return;
  open(rec.dataset.rec);
  if (rec.closest('#all')) $('drive').scrollIntoView();
});
$('toggle').addEventListener('click', () => play(!S.playing));
$('seek').addEventListener('input', (e) => { play(false); seek(S.zero + Number(e.target.value) * HZ); $('toggle').textContent = '재생'; });
document.addEventListener('keydown', (e) => {
  // 단추 위에서 누른 Space는 그 단추의 것
  if (e.code !== 'Space' || e.target.closest('button, a, input, label')) return;
  if (scrollY > innerHeight / 2 || !workers.length) return;
  e.preventDefault();
  play(!S.playing);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) speechSynthesis?.cancel(); });
addEventListener('resize', wave);
// 멈춰 둔 채 바탕색이 바뀌면 물결도 새 글자색으로 다시 그림
$('drive').addEventListener('transitionend', wave);

requestAnimationFrame(frame);
load();
