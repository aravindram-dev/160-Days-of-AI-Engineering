# 160 Days of AI Engineering

Beginner-friendly lessons with small Python experiments. Each lesson pairs a concept with an example you can change and tests you can run.

## Lesson index

| Day | Lesson | Try it | Check it |
| --- | --- | --- | --- |
| 01 | [Tokenization](#day-01-tokenization) | [Python example](day01_tokenization.py) | [Tests](test_day01_tokenization.py) |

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
