import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createEngine } from '../engine.js';
import { byKind, createJudge, createSight, parseCsv, toCelsius, toSpans } from '../rules.js';

const read = (p) => readFileSync(new URL(p, import.meta.url));
const meta = JSON.parse(read('../data/meta.json'));
const replay = JSON.parse(read('../data/replay.json'));
const bin = read('../data/model.bin');
const engine = createEngine(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
/** 10초 창 하나를 네 가지 상태의 확률로 */
const see = (rows) => byKind(engine.run(engine.scale(rows)).probs, meta.faults);

test('파이썬이 계산한 확률과 같다', () => {
  const { windows, probs } = JSON.parse(read('./expected.json'));
  let worst = 0;
  windows.forEach((win, n) => {
    const x = new Float32Array(800);
    win.forEach((row, t) => row.forEach((v, c) => { x[c * 100 + t] = v; }));
    engine.run(x).probs.forEach((p, i) => { worst = Math.max(worst, Math.abs(p - probs[n][i])); });
  });
  assert.ok(worst < 0.005, `가장 큰 차이 ${worst}`);
});

test('고장 8가지를 7초 안에 맞는 종류로 알리고, 정상에서는 울리지 않는다', () => {
  const report = [];
  for (const { id, kind } of meta.faults) {
    const { rows, onset } = replay[id];
    const judge = createJudge();
    let heard = null;
    for (let end = 100; end <= rows.length; end += 5) {
      const now = judge.push(see(rows.slice(end - 100, end)));
      if (kind === 'normal') assert.equal(now, 'normal', `${id} ${end}`);
      if (now !== 'normal' && now !== 'check' && !heard) heard = { now, sec: (end - (onset ?? 0)) / 10 };
    }
    if (kind === 'normal') assert.equal(heard, null);
    else {
      assert.equal(heard?.now, kind, id);
      report.push(`${id} ${heard.sec}`);
      assert.ok(heard.sec > 0 && heard.sec <= 7, `${id} ${heard.sec}초`);
    }
  }
  console.log('알리기까지 걸린 초:', report.join(', '));
});

const only = (kind) => ({ normal: 0, over: 0, open: 0, short: 0, [kind]: 1 });
const walk = (judge, kinds) => kinds.map((k) => judge.push(k && only(k)));

test('한 번 튄 값에는 알리지 않되, 정상이라고도 하지 않는다', () => {
  assert.deepEqual(walk(createJudge(), ['normal', 'over', 'normal', 'over', 'over', 'normal', 'normal', 'normal', 'normal']),
    ['normal', 'check', 'normal', 'check', 'over', 'over', 'over', 'over', 'normal']);
  assert.equal(createJudge().push({ normal: 0.3, over: 0.7, open: 0, short: 0 }), 'check');
});

test('고장으로 시작하는 10초짜리 기록도 고장으로 본다', () => {
  for (const { id, kind } of meta.faults.slice(1)) {
    // 단락 녹화는 고장 뒤가 10초보다 짧아 섞인 창이 됨. 그때도 정상이라고 하지 않으면 됨
    const pure = replay[id].rows.length - replay[id].onset >= 100;
    const seen = createJudge().push(see(replay[id].rows.slice(-100)));
    if (pure) assert.equal(seen, kind, id); else assert.notEqual(seen, 'normal', id);
  }
});

test('단선 · 단락은 신호가 사라져도 정상으로 돌리지 않는다', () => {
  assert.deepEqual(walk(createJudge(), ['short', ...Array(4).fill('normal'), 'open', 'open']), ['short', 'short', 'short', 'short', 'after', 'after', 'open']);
});

test('센서 값이 벗어난 창은 판단하지 않는다', () => {
  assert.deepEqual(walk(createJudge(), ['normal', null, 'normal', 'short', 'short', null]), ['normal', 'blind', 'normal', 'check', 'short', 'short']);
  const { rows } = replay.F0;
  const dead = rows.map((r, i) => (i >= 200 && i < 350 ? r.map(() => 0) : r));
  const sight = createSight(dead, meta);
  assert.deepEqual(sight(200), []);
  assert.equal(sight(300).length, 8);
  assert.deepEqual(sight(460), []);
  // 온도 숫자가 아래로 벗어나면 학습한 것보다 뜨거운 것
  assert.deepEqual(createSight(rows.map((r) => r.map((v, c) => (c === 4 ? 150 : v))), meta)(100), [{ name: 'T1', out: 100, hot: true }]);
});

test('구간으로 묶을 때 고장 앞의 확인 중은 그 고장에 붙인다', () => {
  const kinds = (list) => toSpans(list).map((s) => `${s.kind} ${s.from}-${s.to}`);
  assert.deepEqual(kinds(['normal', 'check', 'check', 'short', 'short']), ['normal 0-0', 'short 1-4']);
  assert.deepEqual(kinds(['normal', 'check', 'normal', 'check', 'check', 'normal']), ['normal 0-2', 'check 3-4', 'normal 5-5']);
});

test('온도 센서는 숫자가 작을수록 뜨겁다', () => {
  assert.ok(toCelsius(300) > toCelsius(500));
  assert.ok(Math.abs(toCelsius(296) - 50) < 5);
});

test('CSV를 읽고, 읽을 수 없으면 까닭을 알린다', () => {
  const head = 'VD,T1,T2,T3,Ia,Ib,VDC,IDC,FDD';
  const line = '510,500,501,475,530,390,507,506,F0';
  const ok = parseCsv(`\uFEFF${head}\r\n${Array(100).fill(line).join('\r\n')}\r\n`);
  assert.deepEqual(ok.rows[0], [530, 390, 507, 506, 500, 501, 475, 510]);
  assert.equal(ok.timed, false);
  assert.deepEqual(createSight(ok.rows, meta)(100), []);
  assert.equal(parseCsv('').error, 'empty');
  assert.equal(parseCsv(`Ia,Ib\n1,2`).detail, 'VDC, IDC, T1, T2, T3, VD');
  assert.deepEqual(parseCsv(`${head}\n${line}\n510,,1,1,1,1,1,1,F0`), { error: 'number', detail: '3' });
  assert.equal(parseCsv(`${head}\n${line}`).error, 'short');
});

test('시간 열이 0.1초 간격이 아니면 까닭을 알린다', () => {
  const file = (time, n = 120) => parseCsv(`Time (s),Ia,Ib,VDC,IDC,T1,T2,T3,VD\n${Array.from({ length: n }, (_, i) => `${time(i)},530,390,507,506,500,501,475,510`).join('\n')}`);
  assert.equal(file((i) => (i * 0.1).toFixed(1)).timed, true);
  assert.equal(file((i) => 1700000000000 + i * 100).timed, true);
  // 초 단위까지만 적은 시계
  assert.equal(file((i) => `09:59:${String(Math.floor(i / 10) + 30)}`).timed, true);
  assert.deepEqual(file((i) => i * 0.01), { error: 'pace', detail: '0.01' });
  assert.equal(file((i) => i).error, 'pace');
  assert.deepEqual(file((i) => (i === 50 ? 0 : i * 0.1)), { error: 'order', detail: '52' });
  assert.deepEqual(file((i) => i * 0.1 + (i >= 1150 ? 5 : 0), 1200), { error: 'gap', detail: '1152' });
  assert.equal(file((i) => (i === 3 ? '?' : i * 0.1)).error, 'time');
});
