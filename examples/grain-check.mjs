import { createHash } from 'node:crypto';
import { Image } from '../lib/index.js';

const width = 320;
const height = 240;
const data = new Uint8Array(width * height);
for (let i = 0; i < data.length; i++) data[i] = (i * 19) & 255;
const plate = new Image(width, height, { colorModel: 'GREY', data });

plate.medianFilter({ cellSize: 3 });
const times = [];
let out;
for (let i = 0; i < 5; i++) {
  const start = process.hrtime.bigint();
  out = plate.medianFilter({ cellSize: 3 });
  times.push(Number(process.hrtime.bigint() - start) / 1e6);
}
const ordered = times.slice().sort((a, b) => a - b);
const kept = ordered.slice(1, 4).reduce((sum, value) => sum + value, 0);
const view = out.getRawImage().data;
const raw = Buffer.from(view.buffer, view.byteOffset, view.byteLength);
const digest = createHash('sha256').update(raw).digest('hex');
console.log('grain', kept.toFixed(1));
console.log('spot', out.getValue(8, 8, 0), out.getValue(40, 30, 0), out.getValue(160, 120, 0));
console.log('mark', digest);
