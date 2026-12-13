import { supportsVP8 } from "./vp8.js";

// Four big-endian uint32 fields precede PCM16LE and a single JPEG or VP8 frame.
const HEADER_BYTES = 16;

export async function selectMediaMode(capabilities, preference) {
  if (preference === "json" || capabilities?.binary_media === false) return "json";
  if (preference !== "binary" && capabilities?.video_codec === "vp8" && await supportsVP8()) return "vp8";
  return "binary";
}

export function mediaSocketURL(page, mode) {
  const url = new URL("ws?portrait=1", page);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  if (mode === true || mode === "binary") url.searchParams.set("media", "binary");
  if (mode === "vp8") url.searchParams.set("media", "vp8");
  return url.href;
}

function decodeBase64(encoded) {
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function checkLengths(pcmBytes, videoBytes) {
  if (!pcmBytes || pcmBytes % 2 || videoBytes <= 0) throw new RangeError("无效的音画包长度");
}

export function readMessage(data, mode) {
  if (typeof data === "string") {
    const message = JSON.parse(data);
    if (message.type === "media") {
      message.pcm = decodeBase64(message.pcm);
      message.jpeg = decodeBase64(message.jpeg);
      checkLengths(message.pcm.length, message.jpeg.length);
    }
    return message;
  }
  const header = new DataView(data, 0, HEADER_BYTES);
  const pcmBytes = header.getUint32(12);
  checkLengths(pcmBytes, data.byteLength - HEADER_BYTES - pcmBytes);
  return {
    type: "media",
    turn: header.getUint32(0),
    offset: header.getUint32(4),
    source_frame: header.getUint32(8),
    rate: 22050,
    pcm: new Uint8Array(data, HEADER_BYTES, pcmBytes),
    [mode === "vp8" ? "vp8" : "jpeg"]: new Uint8Array(data, HEADER_BYTES + pcmBytes),
  };
}

export function decodeAudio(context, {pcm, rate}) {
  const samples = new DataView(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  const buffer = context.createBuffer(1, pcm.byteLength / 2, rate);
  const values = buffer.getChannelData(0);
  for (let i = 0; i < values.length; i++) values[i] = samples.getInt16(i * 2, true) / 32768;
  return buffer;
}
