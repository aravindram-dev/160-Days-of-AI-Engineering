# 160 Days of AI Engineering

Beginner-friendly lessons with small Python experiments. Each lesson pairs a concept with an example you can change and tests you can run.

## Lesson index

| Day | Lesson | Try it | Check it |
| --- | --- | --- | --- |
| 01 | [Tokenization](#day-01-tokenization) | [Python example](day01_tokenization.py) | [Tests](test_day01_tokenization.py) |
| 02 | [Transformer Architecture](#day-02-transformer-architecture) | [Python example](day02_transformer.py) | [Tests](test_day02_transformer.py) |

The sequence begins with tokenization, transformer architecture, self-attention, context windows, KV cache, temperature and top-p, and system prompts.

## Getting started

Use Python 3.10 or newer. Run commands from the repository root. Run all tests with `python -m unittest discover -v`.

Lessons, examples and tests are written with AI assistance. The index records published materials, not personal completion.

## Day 01 Tokenization

How can a language model receive a sentence as numbers? A tokenizer splits text into pieces called tokens and maps each piece to an integer ID. A model can then look up an embedding vector for each ID.

Run the example locally. It uses only the Python standard library.

```sh
python day01_tokenization.py "Go, Go!"
```

```text
Tokens: ['Go', ',', ' ', 'Go', '!']
IDs: [0, 1, 2, 0, 3]
Decoded: 'Go, Go!'
```

### Follow the numbers

1. The first `Go` takes ID 0. The comma and space get IDs 1 and 2.
2. The second `Go` reuses 0. The exclamation mark gets 3.
3. Looking up each ID and joining the pieces restores the exact input. Five token positions use four distinct IDs.

### Try a change

Predict the result for `"Go, go!"` before running it. Lowercase `go` gets its own ID because this tokenizer preserves case. Try removing the space too. The comma still separates the words, but the sequence loses one token.

### Where this example differs from a model

This teaching tokenizer groups runs of word characters and runs of whitespace, then takes each remaining character separately. It builds a fresh vocabulary in first-seen order for each call. Keep the vocabulary with its IDs when decoding. Real language models use a specific tokenizer and vocabulary shared across inputs, often splitting words into subwords. Use the target model's tokenizer for actual context limits or cost estimates.

## Day 02 Transformer Architecture

How can the same word have different meanings in **river bank** and **money bank**? Day 01 turned text into IDs. Here we start with two tokens and look up a small vector for each. The starting vector for `bank` is always `(0, 0, 1)`. Watch what happens after one decoder block.

```sh
python day02_transformer.py
```

```text
river bank -> (-0.508, -0.707, 2.341)
money bank -> (-0.707, -0.508, 2.341)
```

Only the first word changed. The final vector for `bank` changed with it. These numbers describe features inside the model. They are not probabilities.

### Follow one token through the block

| Stage | What happens to the second token |
| --- | --- |
| Embedding and position | The example adds 0.1 to the third coordinate of `bank` to mark its position. |
| Causal self-attention | After normalization, `bank` combines information from itself and the preceding word. |
| First residual connection | The block adds that mixture to the original position-aware vector. |
| Feed-forward network | The same small network transforms each normalized row independently. |
| Second residual connection | The block adds the network's output back to the row, keeping three coordinates. |

A residual connection carries the previous vector forward so the layer can add a correction. Layer normalization keeps the scale of the inputs to each sublayer consistent.

### Try reversing the order

Run `python -c "from day02_transformer import decoder; print(decoder(['bank', 'river'])[0] == decoder(['bank', 'money'])[0])"`. The answer is `True`. At position zero, causal attention can only see the first word. The code enforces this by passing a prefix to `attend`.

### Scope of the experiment

This is one decoder-only block with a single attention head, fixed word vectors and hand-picked weights. It demonstrates context dependence without learning word meanings. A typical generative Transformer stacks many blocks, uses multiple heads and projects the final representation into scores for possible next tokens. The original [Transformer paper](https://arxiv.org/abs/1706.03762) also describes an encoder and attention between the decoder and encoder.

Day 03 will look inside the attention calculation.
