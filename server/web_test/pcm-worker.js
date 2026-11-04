// AudioWorklet: turn mic audio into raw 16 kHz, mono, 16-bit PCM.
// This is the same format the iPhone app will send.
//
// The browser gives us float samples at its own rate (often 48000 or 44100 Hz),
// in small blocks of 128 samples. We:
//   1. Downsample to 16000 Hz. Each output sample is the average of the input
//      samples it covers. Averaging also removes high sounds that would
//      cause noise ("aliasing").
//   2. Turn each float (-1 to 1) into a 16-bit whole number.
//   3. Send one frame every 0.5 s (8000 samples) to the page.

const TARGET_RATE = 16000;
const FRAME_SAMPLES = 8000; // 0.5 s

class PcmWorker extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE; // input samples per output sample
    this.boundary = this.ratio; // where the current output sample ends
    this.position = 0; // input samples seen so far
    this.sum = 0;
    this.count = 0;
    this.frame = new Int16Array(FRAME_SAMPLES);
    this.filled = 0;

    // The page sends "flush" when the user taps Stop.
    this.port.onmessage = (event) => {
      if (event.data === "flush") this.sendFrame();
    };
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i++) {
      this.sum += channel[i];
      this.count += 1;
      this.position += 1;
      if (this.position >= this.boundary) {
        this.addSample(this.sum / this.count);
        this.sum = 0;
        this.count = 0;
        this.boundary += this.ratio;
      }
    }
    return true; // keep running
  }

  addSample(value) {
    const clamped = Math.max(-1, Math.min(1, value));
    this.frame[this.filled] = Math.round(clamped * 32767);
    this.filled += 1;
    if (this.filled === FRAME_SAMPLES) this.sendFrame();
  }

  sendFrame() {
    if (this.filled === 0) return;
    const out = this.frame.slice(0, this.filled);
    this.port.postMessage(out.buffer, [out.buffer]);
    this.filled = 0;
  }
}

registerProcessor("pcm-worker", PcmWorker);
