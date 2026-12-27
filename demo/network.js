// The same forward pass as in Fashion_MNIST.ipynb, written in plain JavaScript.

const CLASSES = [
  "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
  "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
];

function decodeBytes(base64) {
  return Uint8Array.from(atob(base64), (ch) => ch.charCodeAt(0));
}

function decodeFloats(base64) {
  return new Float32Array(decodeBytes(base64).buffer);
}

function createNetwork(weights) {
  const W1 = decodeFloats(weights.W1);
  const b1 = decodeFloats(weights.b1);
  const W2 = decodeFloats(weights.W2);
  const b2 = decodeFloats(weights.b2);
  const hiddenSize = b1.length;
  const outputSize = b2.length;

  // pixels: 784 values from 0 to 255
  return function forward(pixels) {
    const hidden = Float64Array.from(b1);
    for (let i = 0; i < pixels.length; i++) {
      const x = pixels[i] / 255;
      if (x === 0) continue;
      for (let j = 0; j < hiddenSize; j++) hidden[j] += x * W1[i * hiddenSize + j];
    }
    for (let j = 0; j < hiddenSize; j++) hidden[j] = Math.max(0, hidden[j]); // ReLU

    const scores = Float64Array.from(b2);
    for (let j = 0; j < hiddenSize; j++) {
      for (let k = 0; k < outputSize; k++) scores[k] += hidden[j] * W2[j * outputSize + k];
    }

    // Softmax
    const max = Math.max(...scores);
    const exp = Array.from(scores, (s) => Math.exp(s - max));
    const sum = exp.reduce((a, b) => a + b, 0);
    const probabilities = exp.map((e) => e / sum);

    return {
      hidden: Array.from(hidden),
      probabilities,
      prediction: probabilities.indexOf(Math.max(...probabilities)),
    };
  };
}
