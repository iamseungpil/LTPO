# LTPO Latent Token Analysis

## 1. How Latent Tokens Are Modified

Latent tokens are **not real vocabulary tokens** — they are placeholder tokens whose embeddings are directly optimized in the continuous embedding space.

### Placeholder Assignment (`ltpo.py:18-28`)
- **LLaMA**: `<|reserved_special_token_i|>` (sequential special tokens)
- **Qwen**: `<|endoftext|>` repeated
- **Mistral**: `<unk>` repeated

### Optimization Loop (`ltpo.py:168-218`)
The system uses a **reinforcement-learning-style update** to modify latent token embeddings:

1. Extract embeddings from latent token positions as a trainable parameter
2. For each optimization step (default 10):
   - Add Gaussian noise (epsilon) to the current embeddings
   - Compute a confidence-based reward
   - Update embeddings via gradient ascent: `embedding += lr * reward * epsilon / sigma²`
   - Decay noise level: `sigma *= sigma_decay`
3. Track the best-performing embeddings across all steps

## 2. Confidence Score Calculation (`ltpo.py:102-117`)

The confidence score measures how "certain" the model is at latent token positions:

1. Insert current latent embeddings into the input
2. Run a forward pass to get logits for all positions
3. **Only evaluate logits at latent token positions** (not output positions)
4. For each latent position: extract top-k (default k=10) softmax probabilities
5. Compute: `-sum(log(top_k_probs)) / k` (entropy-like metric)
6. Average across all latent token positions

Higher confidence → the model has sharper predictions at latent positions → better "internal reasoning"

## 3. Output Tokens Are Not Observed During Optimization

**Confirmed: the system never looks at actual output tokens during the optimization process.**

- The `get_confidence()` loop only iterates over `thought_idx[0]` to `thought_idx[1]` — strictly latent positions
- Actual text generation (`model.generate()`) happens **after** optimization completes (`ltpo.py:226-235`)
- Neither the content nor quality of generated answers is used as a reward signal

This is the core design philosophy: optimize the model's "internal thinking" (latent embeddings) using a proxy reward (prediction confidence at latent positions), without ever evaluating the downstream output.
