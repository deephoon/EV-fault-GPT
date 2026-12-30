import { createEngine } from './engine.js';

let engine;

// 만들다가 실패하면 오류가 그대로 화면 쪽 onerror로 감. 준비됐다는 답이 없으면 화면은 시작하지 않음
self.onmessage = ({ data }) => {
  if (data.meta) {
    engine = createEngine(data.meta, data.buffer);
    self.postMessage({ ready: true });
    return;
  }
  self.postMessage({ id: data.id, ...engine.run(engine.scale(data.rows)) });
};
