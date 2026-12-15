function topThree(scores, tokenizer) {
  let a = -1,
    b = -1,
    c = -1;
  for (let i = 0; i < scores.length; i++) {
    if (a < 0 || scores[i] > scores[a]) {
      c = b;
      b = a;
      a = i;
    } else if (b < 0 || scores[i] > scores[b]) {
      c = b;
      b = i;
    } else if (c < 0 || scores[i] > scores[c]) c = i;
  }
  return [a, b, c].map((i) => [i, tokenizer.decode([i]) || tokenizer.idToToken[i], scores[i]]);
}

export function comparePrompt(api, tokenizer, text, bit, count = 12) {
  const prompt = tokenizer.encodePlain(text);
  if (!prompt.length || tokenizer.decode(prompt) !== text)
    throw Error("Try a different prompt. Some characters could not be encoded.");
  if (prompt.length + count - 1 > 64)
    throw Error(
      "This prompt has " + prompt.length + " tokens. Shorten it to " + (65 - count) + " or fewer.",
    );
  if (!Number.isInteger(bit) || bit < 0 || bit > 7) throw Error("Choose one of the eight bits.");
  const scores = new Int32Array(api.memory.buffer, api.scores(), 49152);
  const hidden = new Int32Array(api.memory.buffer, api.hidden(), 576 * 30);
  const baseline = [];
  function run(edit) {
    const ids = [...prompt],
      rankings = [],
      layer_changes = Array(30).fill(0),
      score_changes = [];
    let shared = true;
    for (let p = 0; p < prompt.length + count - 1; p++) {
      const id = api.forward(ids[p], p, edit);
      if (id < 0) throw Error("The model reached an unsupported value. Try another prompt.");
      if (edit === -1) baseline.push({ scores: scores.slice(), hidden: hidden.slice(), id });
      if (shared) {
        const ref = baseline[p];
        let changed = 0;
        for (let i = 0; i < scores.length; i++) changed += Number(scores[i] !== ref.scores[i]);
        score_changes.push(changed);
        for (let i = 0; i < hidden.length; i++)
          if (hidden[i] !== ref.hidden[i]) layer_changes[Math.floor(i / 576)]++;
        if (p >= prompt.length - 1 && id !== ref.id) shared = false;
      }
      if (p >= prompt.length - 1) {
        rankings.push(topThree(scores, tokenizer));
        ids.push(id);
      }
    }
    const generated = ids.slice(prompt.length);
    return {
      rankings,
      layer_changes,
      score_changes,
      tokens: rankings.map((row) => row[0][1]),
      text: tokenizer.decode(generated),
      ids: generated,
    };
  }
  return { prompt, original: run(-1), edited: run(bit) };
}
