// Private MCP server (stateless, JSON responses) for Arabic text-to-speech with Gemini.
// Voice, dialect and tone settings are exported from the "ستوديو صوت العرب" app.
import crypto from 'node:crypto';
import { readFileSync } from 'node:fs';
import { GoogleGenAI } from '@google/genai';
import { put } from '@vercel/blob';
import { Mp3Encoder } from '@breezystack/lamejs';

const CFG = JSON.parse(readFileSync(new URL('../config.json', import.meta.url), 'utf8'));
const MODELS = ['gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts', 'gemini-3.1-flash-tts-preview'];
const VOICES = Object.fromEntries(CFG.v.map((x) => x.split('=')));
const MAX_CHARS = 2000;
// Marks that only Mushaf text carries: Quran must never be synthesized.
const MUSHAF = /[\u06D6-\u06ED\u0671\uFD3E\uFD3F\u08D3-\u08FF]/;

const TOOLS = [
  { name: 'speak',
    description: 'Generate Arabic speech and return a link to an MP3. Uses one daily request (about 10 per model, 3 models). Never send Quran verses. Spell numbers as words and add tashkeel before calling.',
    inputSchema: { type: 'object', required: ['text'], properties: {
      text: { type: 'string', maxLength: MAX_CHARS },
      dialect: { type: 'string', enum: Object.keys(CFG.d), default: 'fusha' },
      accent: { type: 'string', description: 'Optional accent id; see list_options.' },
      tone: { type: 'string', enum: Object.keys(CFG.t), default: 'educational' },
      voice: { type: 'string', enum: Object.keys(VOICES), default: 'Charon' } } } },
  { name: 'list_options', description: 'List voices (with their Arabic names), dialects, accents and tones.',
    inputSchema: { type: 'object', properties: {} }, annotations: { readOnlyHint: true } },
];

function toMp3(pcm, rate) {
  const samples = new Int16Array(pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + (pcm.length & ~1)));
  const enc = new Mp3Encoder(1, rate, 128);
  const out = [];
  for (let i = 0; i < samples.length; i += 1152) out.push(Buffer.from(enc.encodeBuffer(samples.subarray(i, i + 1152))));
  out.push(Buffer.from(enc.flush()));
  return { mp3: Buffer.concat(out), seconds: samples.length / rate };
}

function rawPcm(b64, mime = '') {
  let buf = Buffer.from(b64, 'base64');
  let rate = Number(/rate=(\d+)/.exec(mime)?.[1]) || 24000;
  if (buf.toString('ascii', 0, 4) === 'RIFF') {
    for (let o = 12; o + 8 <= buf.length;) {
      const id = buf.toString('ascii', o, o + 4), size = buf.readUInt32LE(o + 4);
      if (id === 'fmt ') rate = buf.readUInt32LE(o + 12);
      if (id === 'data') { buf = buf.subarray(o + 8, o + 8 + size); break; }
      o += 8 + size + (size % 2);
    }
  }
  return { pcm: buf, rate };
}

async function synthesize(text, style, voiceName) {
  const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY, apiVersion: 'v1beta' });
  const errors = [];
  for (const model of MODELS) {
    const part = model.startsWith('gemini-3.8') ? { text, speechMetadata: { style } } : { text: `${style}\n\n${text}` };
    try {
      const res = await ai.models.generateContent({
        model,
        contents: [{ role: 'user', parts: [part] }],
        config: { responseModalities: ['AUDIO'], speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
          abortSignal: AbortSignal.timeout(55000) },
      });
      const audio = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data)?.inlineData;
      if (audio) return { ...rawPcm(audio.data, audio.mimeType), model };
      errors.push(`${model}: no audio returned`);
    } catch (e) {
      errors.push(`${model}: ${String(e?.message || e).slice(0, 200)}`);
    }
  }
  throw new Error(`All voice models failed (a daily limit may be reached). ${errors.join(' | ')}`);
}

async function callTool(name, args = {}) {
  if (name === 'list_options') {
    return JSON.stringify({ voices: VOICES, tones: Object.keys(CFG.t),
      dialects: Object.fromEntries(Object.entries(CFG.d).map(([k, d]) => [k, { default: d.def, accents: Object.keys(d.a) }])) });
  }
  if (name !== 'speak') throw new Error('Unknown tool');
  const { text, dialect = 'fusha', accent, tone = 'educational', voice = 'Charon' } = args;
  if (typeof text !== 'string' || !text.trim()) throw new Error('text is empty');
  if (text.length > MAX_CHARS) throw new Error(`text is longer than ${MAX_CHARS} characters; split it`);
  if (MUSHAF.test(text)) throw new Error('This looks like Quran text. Use a real reciter, not a synthetic voice.');
  const d = CFG.d[dialect];
  if (!d || !CFG.t[tone] || !VOICES[voice]) throw new Error('Unknown dialect, tone or voice');
  if (accent && !d.a[accent]) throw new Error(`Unknown accent. Use one of: ${Object.keys(d.a).join(', ')}`);
  const style = [d.a[accent || d.def], CFG.t[tone],
    'Direction: keep the same voice, pitch, speed and accent character consistently from start to end.'].join(' ');
  const { pcm, rate, model } = await synthesize(text.trim(), style, voice);
  const { mp3, seconds } = toMp3(pcm, rate);
  const blob = await put(`audio/${Date.now()}-${voice}.mp3`, mp3, { access: 'public', addRandomSuffix: true, contentType: 'audio/mpeg' });
  return JSON.stringify({ url: blob.url, download: blob.downloadUrl, seconds: Math.round(seconds), model, voice: VOICES[voice] });
}

const sha = (s) => crypto.createHash('sha256').update(String(s)).digest();

export default async function handler(req, res) {
  const expected = process.env.CONNECTOR_KEY;
  const given = new URL(req.url, 'http://x').searchParams.get('key') || '';
  if (!expected || expected.length < 20 || !crypto.timingSafeEqual(sha(given), sha(expected))) {
    return res.status(404).end();
  }
  if (req.method !== 'POST') return res.status(405).end();
  const msg = typeof req.body === 'string' ? JSON.parse(req.body) : req.body;
  if (!msg || msg.id === undefined) return res.status(202).end();
  const reply = (body) => res.status(200).json({ jsonrpc: '2.0', id: msg.id, ...body });
  if (msg.method === 'initialize') {
    return reply({ result: { protocolVersion: msg.params?.protocolVersion || '2025-06-18',
      capabilities: { tools: {} }, serverInfo: { name: 'arabic-voice', version: '1.0.0' } } });
  }
  if (msg.method === 'ping') return reply({ result: {} });
  if (msg.method === 'tools/list') return reply({ result: { tools: TOOLS } });
  if (msg.method === 'tools/call') {
    try {
      const out = await callTool(msg.params?.name, msg.params?.arguments);
      return reply({ result: { content: [{ type: 'text', text: out }] } });
    } catch (e) {
      return reply({ result: { content: [{ type: 'text', text: e.message }], isError: true } });
    }
  }
  return reply({ error: { code: -32601, message: 'Method not found' } });
}
