# 160 Days of AI Engineering

Beginner-friendly lessons with small Python experiments. Each lesson pairs a concept with an example you can change and tests you can run.

## Lesson index

| Day | Lesson | Try it | Check it |
| --- | --- | --- | --- |
| 01 | [Tokenization](#day-01-tokenization) | [Python example](day01_tokenization.py) | [Tests](test_day01_tokenization.py) |
| 02 | [Transformer Architecture](#day-02-transformer-architecture) | [Python example](day02_transformer.py) | [Tests](test_day02_transformer.py) |
| 03 | [Self-Attention](#day-03-self-attention) | [Python example](day03_self_attention.py) | [Tests](test_day03_self_attention.py) |
| 04 | [Context Windows](#day-04-context-windows) | [Python example](day04_context_windows.py) | [Tests](test_day04_context_windows.py) |
| 05 | [KV Cache](#day-05-kv-cache) | [Python example](day05_kv_cache.py) | [Tests](test_day05_kv_cache.py) |
| 06 | [Temperature and Top-p](#day-06-temperature-and-top-p) | [Python example](day06_sampling.py) | [Tests](test_day06_sampling.py) |
| 07 | [System Prompts](#day-07-system-prompts) | [Python example](day07_system_prompts.py) | [Tests](test_day07_system_prompts.py) |
| 08 | [Few-shot Prompting](#day-08-few-shot-prompting) | [Python example](day08_few_shot.py) | [Tests](test_day08_few_shot.py) |
| 09 | [Chain of Thought](#day-09-chain-of-thought) | [Python example](day09_answer_checks.py) | [Tests](test_day09_answer_checks.py) |
| 10 | [Reasoning Models](#day-10-reasoning-models) | [Python example](day10_reasoning_models.py) | [Tests](test_day10_reasoning_models.py) |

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

## Day 03 Self-Attention

Can two inputs have identical attention weights and still produce different outputs? Run `python day03_self_attention.py` to compare the final token in two phrases.

| Phrase | Scores for the two tokens | Weights | Output for bank |
| --- | --- | --- | --- |
| river bank | 1, 0 | 0.731, 0.269 | 0.731 |
| money bank | 1, 0 | 0.731, 0.269 | −0.731 |

### Trace the calculation

Self-attention gets its queries, keys and values from the same sequence. In causal attention, each token can use itself and earlier tokens. The example builds the list one token at a time, so future tokens are absent.

1. **Query** — What is the current token looking for? The query for `bank` is (√2, √2).
2. **Keys** — What does each visible token match? The keys for `river`, `money` and `bank` are (1, 0), (0, 1) and (0, 0). Take the dot product with each visible key and divide by √2 because the keys have two components. Either first word gets score 1 and `bank` gets 0.
3. **Softmax** — Convert the scores into proportions. The first word gets e/(e + 1), approximately 73.1%. The rest goes to `bank`.
4. **Values** — What information gets mixed? The values are +1 for `river`, −1 for `money` and 0 for `bank`. The weighted sum changes sign when the first word changes.

The example reuses Day 02's embeddings with hand-picked projections and a single number per value. It isolates attention by leaving out the other decoder operations. The signs are teaching choices. A trained model learns its projections and typically mixes vectors.

### Predict before running

What happens if both clues appear together?

```sh
python -c "from day03_self_attention import self_attention; print(self_attention(['river', 'money', 'bank'])[-1].output)"
```

The output is `0.0`. Both clues receive equal weight, so their opposite contributions cancel. This is why weights alone cannot tell you the output.

## Day 04 Context Windows

A meeting assistant has two notes, `Room B12` and `Time noon`. You ask **Which room?** Can the assistant still see the answer?

A context window limits the number of tokens a model can work with at once. In this experiment, input and generated output share one window. We reserve four tokens for the reply, keep the question intact and add complete notes from newest to oldest until the next one would overflow.

Run `python day04_context_windows.py` from the repository root.

| Window | Input budget | Input used | Notes in the prompt |
| --- | --- | --- | --- |
| 16 | 12 | 12 | Room B12 and Time noon |
| 15 | 11 | 8 | Time noon |

### Where did the room go?

Day 01's tokenizer counts `Which room?` as four tokens, including the space and question mark. Each note costs three tokens plus a newline. With 11 input tokens available, the question and newest note use eight. The three remaining slots cannot hold the complete room note.

Day 03 showed how a token can attend to earlier tokens. Here, the room never reaches the model in the smaller prompt. A saved conversation can contain information that is missing from a particular request.

### Try changing the policy

Swap the two notes in the Python example and rerun it. The room now survives in both windows. Keeping recent notes is simple, but a search for relevant notes could prioritize the room regardless of its age.

This script prints the prompt without calling a model. It uses a teaching tokenizer and a chosen trimming policy. For a real application, count the model's formatted input, including instructions and message boundaries, and check its output limit.

## Day 05: KV Cache

Imagine a decoder has just read `river bank` and now receives `money`. Which work from the first two tokens can it reuse?

In causal attention, earlier positions cannot see later tokens. With the same model and an unchanged prefix, their keys and values stay valid. A **key** helps the new query decide how much attention to give a position. A **value** supplies that position's contribution to the output. The KV cache saves both at each position.

Run `python day05_kv_cache.py` from the repository root. It feeds four fixed tokens into the tiny attention head from Day 03. One version replays the entire prefix at each step. The other adds one pair to the cache and computes only the newest output.

| Prefix | New pairs on replay | New pairs with cache |
| --- | ---: | ---: |
| river | 1 | 1 |
| river bank | 2 | 1 |
| river bank money | 3 | 1 |
| river bank money bank | 4 | 1 |
| Total | 10 | 4 |

Compare the two output columns. They agree even though the cached version computes fewer pairs. These counts measure work in this example, not elapsed time. The second `bank` gets its own entry because the cache tracks positions.

### What still costs work?

The newest query still scores all visible keys and combines their values. At step four it reads four entries. Keeping those entries uses memory that grows with the sequence. Caching does not expand the context window from Day 04.

Try replacing `river` with `money` and rerun the script. Watch the first `bank` output change sign. Start a fresh cache for each independent sequence so earlier words cannot leak into the next example.

## Day 06: Temperature and Top-p

How might a model finish “We took the …”? Run `python day06_sampling.py` to try four possible next tokens. The script uses invented scores (called **logits**) and a seeded random draw, so you can repeat the experiment offline.

### How the choices change

1. **Temperature** changes the gaps between scores. Divide the logits by a positive temperature and use Day 03’s softmax to turn them into probabilities. A lower temperature concentrates probability on the highest scores. A higher one spreads it more evenly.
2. **Top-p** keeps the most likely tokens, in descending order, until their combined probability reaches or exceeds the threshold. Divide the retained probabilities by their sum so they add up to one again.
3. Draw one token using those final probabilities.

| Temperature | Top-p | train | bus | taxi | ferry |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 64.4% | 23.7% | 8.7% | 3.2% |
| 0.5 | 0.8 | 100% | — | — | — |
| 1 | 0.8 | 73.1% | 26.9% | — | — |
| 2 | 0.8 | 50.6% | 30.7% | 18.6% | — |

At temperature 1, train alone covers 64.4%. Adding bus brings the total to about 88.1%, enough to cross 80%. The chance of train becomes 64.4 ÷ 88.1, or about 73.1%. Dashes mark excluded tokens. Rounding can make a row sum to slightly less than 100%.

### Try it

Change top-p from 0.8 to 0.9 at temperature 1. Predict which token joins the shortlist before running the script. Then try temperature zero. This example treats zero as a request to pick the highest score directly, using input order to settle ties.

## Day 07 System Prompts

Imagine a Python tutor with two buttons, **Give me a hint** and **Explain the answer**. Both buttons send the same question. How does the app tell the tutor which kind of help to give?

A **system prompt** describes how the assistant should behave. In this example the app chooses a role, a teaching approach and a reply format. The **user message** holds the learner’s question. Keeping the two messages separate lets you change the teaching approach without rewriting the question.

Run `python day07_system_prompts.py`. The script prints both requests and checks two sample replies offline. It makes no model calls.

### Compare the requests

The question in both is “Why does `len(set([4, 4, 9]))` return 2?”

| Mode | Instruction | Expected JSON field |
| --- | --- | --- |
| Hint | Give one clue without revealing the answer. | `hint` |
| Explain | Explain the answer with a small example. | `explain` |

The hint asks you to list each distinct number once. The explanation names the two remaining values, 4 and 9. Compare the printed messages to see which text changed.

### What can the app check?

The prompt asks for JSON. The Python function `read_reply` checks that the reply has the expected field and a nonblank string. Try replacing the hint sample with each of these replies.

| Sample | Result |
| --- | --- |
| `{"explain":"Two values remain."}` | Rejected because the field name is wrong for hint mode. |
| `{"hint":"The answer is 2."}` | Accepted by the format check, even though it gives away the answer. |

The second reply shows why a tutor needs a separate quality check. Ask whether the clue leaves the learner a meaningful step to do. A valid JSON object alone cannot tell you that.

## Day 08 Few-shot Prompting

A library help desk receives two messages that both use the word “keep.” One reader already has the book. The other wants a copy set aside. How can we show a model the difference?

Day 07 used a system message to describe the task. **Few-shot prompting** adds a few worked examples to the request. Each example pairs a user message with the assistant reply we want. The examples stay in the context and do not update the model’s weights.

| Example request | Reply | Clue |
| --- | --- | --- |
| Can I keep my copy until Friday? | `RENEW` | The reader has the book. |
| Can you keep a copy for me until Friday? | `HOLD` | The library needs to reserve it. |
| What time do you close on Friday? | `OTHER` | This is about opening hours. |

### Compare the two prompts

Run `python day08_few_shot.py`. Both requests end with “My book is due tomorrow. Can I have another week?”

- **Zero-shot** uses two messages, the instruction and the new request.
- **Three-shot** adds three user and assistant pairs between those messages, bringing the total to eight.

The final request has no assistant reply yet. The expected label is `RENEW` because the reader wants to extend a current loan. The script prints the prompts offline. It does not call a model or measure accuracy.

### Try a controlled comparison

Pass `EXAMPLES[:1]` to `build_messages` and check that you get four messages. Which distinction disappears when the second example is missing?

To test whether examples help a model, prepare fresh requests with known labels. Use the same model, settings and test requests for both prompts. Count correct labels separately for each version. The script rejects repeated example questions and exact test-question matches after normalizing case and whitespace. Check paraphrases yourself to avoid giving away an answer.

## Day 09 Chain of Thought

Day 08 paired questions with answers. **Chain-of-thought prompting** adds intermediate reasoning to worked examples so a model can see how the quantities connect. A written explanation can contain errors even when the final answer is correct. For a task with clear rules, you can check the key claims independently.

### Try a packing problem

A library needs to ship 23 books. Each box holds seven books. What is the smallest number of boxes needed, and how many spaces will be empty?

An answer alone might say **four boxes**. A worked example adds a check you can reproduce. Three boxes hold only 21 books. Four hold 28, leaving five empty spaces.

Run `python day09_answer_checks.py` from the repository root. The script checks three fictional answers locally without calling a model.

| Boxes | Empty spaces | Result |
| ---: | ---: | --- |
| 4 | 7 | The box count is right, but the spare count is wrong. |
| 4 | 5 | Both claims pass. |
| 5 | 13 | Four boxes suffice, and five would leave 12 spaces. |

### Why check one fewer box?

If the proposed boxes hold all the books and removing one makes the shipment impossible, the count is minimal. Every smaller count has even less capacity. The script also checks that the reported empty spaces equal total capacity minus the book count.

Try `check(23, 7, Claim(5, 12))`. The spare count now matches, yet the shipment still uses an unnecessary box. This is why checking arithmetic alone can miss a goal like “use the fewest boxes.”

The checks evaluate visible claims. They cannot establish how a model arrived at an answer or whether a prompt improves accuracy.


## Day 10 Reasoning Models

A reasoning model is trained to work through multi-step problems before giving a final answer. It can spend extra computation on a single response. How would you decide whether extra work is worth the cost?

Run `python day10_reasoning_models.py` to explore a related choice you can control in an application. Give each packing task up to one, two or three attempts. Day 9’s checker stops the search as soon as an answer satisfies every constraint.

| Maximum attempts per task | Tasks solved | Answers checked |
| --- | --- | --- |
| 1 | 1 of 3 | 3 |
| 2 | 2 of 3 | 5 |
| 3 | 2 of 3 | 6 |

For 23 books, the second answer fixes the spare count. For 19 books, even the third answer fails. Four boxes holding five books each leave one empty slot. Change the last proposal to `Claim(4, 1)` and predict which row will change before rerunning.

These fictional answers demonstrate retries outside a model. They do not simulate internal reasoning effort or measure real model accuracy. To compare reasoning settings in practice, keep the tasks and grading rules fixed, then compare verified results, elapsed time and cost.
