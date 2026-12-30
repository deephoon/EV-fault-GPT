import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createEngine } from '../engine.js';
import { byKind, createJudge, outOfRange, parseCsv, toCelsius } from '../rules.js';

const read = (p) => readFileSync(new URL(p, import.meta.url));
const meta = JSON.parse(read('../data/meta.json'));
const replay = JSON.parse(read('../data/replay.json'));
const bin = read('../data/model.bin');
const engine = createEngine(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));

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
      const { probs } = engine.run(engine.scale(rows.slice(end - 100, end)));
      const now = judge.push(byKind(probs, meta.faults));
      if (now !== 'normal' && !heard) heard = { now, sec: (end - (onset ?? 0)) / 10 };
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

test('한 번 튄 값에는 바뀌지 않는다', () => {
  const k = (kind) => ({ normal: 0, over: 0, open: 0, short: 0, [kind]: 1 });
  const j = createJudge();
  assert.deepEqual(['normal', 'over', 'normal', 'over', 'over', 'normal', 'normal', 'normal', 'normal'].map((x) => j.push(k(x))),
    ['normal', 'normal', 'normal', 'normal', 'over', 'over', 'over', 'over', 'normal']);
  // 확신이 모자라면 지금 상태를 지킴
  assert.equal(createJudge().push({ normal: 0.3, over: 0.7, open: 0, short: 0 }), 'normal');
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
  assert.deepEqual(outOfRange(ok.rows, meta), []);
  assert.deepEqual(outOfRange(ok.rows.map((r) => [3.2, ...r.slice(1)]), meta), ['Ia']);
  assert.equal(parseCsv('').error, 'empty');
  assert.equal(parseCsv(`Ia,Ib\n1,2`).detail, 'VDC, IDC, T1, T2, T3, VD');
  assert.deepEqual(parseCsv(`${head}\n${line}\n510,,1,1,1,1,1,1,F0`), { error: 'number', detail: '3' });
  assert.equal(parseCsv(`${head}\n${line}`).error, 'short');
});
