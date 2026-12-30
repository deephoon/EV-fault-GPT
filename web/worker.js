import { createEngine } from './engine.js';

let engine;

self.onmessage = ({ data }) => {
  if (data.meta) {
    engine = createEngine(data.meta, data.buffer);
    return;
  }
  self.postMessage({ id: data.id, ...engine.run(engine.scale(data.rows)) });
};
