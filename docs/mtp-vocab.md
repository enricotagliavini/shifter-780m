# MTP draft shortlist for non-English text

## Why the default shortlist fails on other languages

`--mtp-vocab V` limits the MTP draft head to `V` token ids, which keeps the draft cheap. For Qwen4 EXL3 these ids
are the first ids of the checkpoint's proposal order: the markdown fence, then ids `0..131071` in BPE merge order.
That order favours English and code.

A 32768-id shortlist covers only 66-75% of the tokens of Italian text. For the remaining tokens the draft is wrong
before verification starts.

Shortlist coverage on held-out text with Qwen4's tokenizer:

| Held-out text | Default, 32768 ids | `vocab/qwen4_mtp_it.txt`, 32768 ids |
|---|---|---|
| Italian news (Leipzig) | 65.8% | **99.1%** |
| Italian Wikipedia (Leipzig) | 68.1% | **98.3%** |
| Italian assistant replies | 70.8% | **98.1%** |
| *I promessi sposi* (19th-century prose) | 75.4% | **98.8%** |
| English function-calling turns (glaive) | 95.4% | **99.2%** |
| Shell / SQL / Python | 94.0% | **96.2%** |
| A private Italian agent's own outputs (text + tool calls) | 93.4% | **96.5%** |

The held-out texts are the last 50,000 lines of each source, plus the two outside texts (*I promessi sposi* and the
private agent's outputs). None of them was used for the ranking.

## Usage

```bash
ENGINE_MTP_VOCAB_FILE=vocab/qwen4_mtp_it.txt python3 serve.py ... --spec-k 1 --mtp-vocab 32768
```

The engine takes the ids in the file first, then fills the shortlist in its default order, so `--mtp-vocab` still
sets the size. It logs `mtp: draft shortlist order from ... (N ids, then default order)` at load time. With
`ENGINE_MTP_VOCAB_FILE` unset nothing changes.

## Add Cyrillic tokens without a training corpus

For a fixed baseline, both tools keep the existing draft IDs and then
add tokens containing a complete Cyrillic character. ByteLevel fragments
that do not decode to a full character do not count. The tools use only
the tokenizer and proposal metadata. They need no sample conversations.

Run the command for your checkpoint in the server's Python environment.
Use a fresh output path. The file contains draft IDs in the format read
by `ENGINE_MTP_VOCAB_FILE`.

```sh
# Qwen4 EXL3
python tools/build_qwen4_cyrillic_vocab.py --tokenizer "$MODEL/tokenizer.json" \
    --base-size 65536 --size 83768 --out q4.txt

# Qwen3.6 Shifter SQ4 GGUF
python tools/build_qwen36_cyrillic_vocab.py --model "$SQ4_MODEL" \
    --base-size 65536 --out q36.txt
```

Set `ENGINE_MTP_VOCAB_FILE` to the absolute path of the file and pass the
reported `size` to `serve.py --mtp-vocab`. For example, the Qwen4 command
requests 83768 rows including the 56 IDs the engine reserves. That number
is an example for one tokenizer. The SQ4 tool reads the embedded proposal
order, accounts for promoted control tokens, and chooses the smallest
multiple of four that fits unless given `--size`. Keep the two files
separate. Rebuild when changing tokenizer or checkpoint.

A larger draft head can take longer. Compare against both the original
shortlist and a default shortlist of the same size, with the same prompts
and sampling settings. Check accepted tokens and elapsed generation time
on both code and natural language. The target vocabulary stays unchanged.
Coverage of tokenizer entries alone cannot predict throughput.

## Measured effect (Radeon 780M)

The setup:
- Qwen4 EXL3 3.17bpw, `ENGINE_DENSE_SQ=4` (#13), `ENGINE_KV_Q8=1` (#19) and the verify changes of #22;
- `--spec-k 1`, greedy decoding, 400 generated tokens per run.

The list used in these runs was built the same way as the shipped one. Its sources were Leipzig news and Wikipedia,
OpenSubtitles words, and the private agent's outputs in place of the public assistant and agent sources. Its
coverage of Italian text is the same as the shipped list's within 0.5 points.

| Prompt | Default 32768 | `--mtp-vocab 0` (full vocabulary) | Italian list, 32768 |
|---|---|---|---|
| Italian story | 19.9 tok/s (53.6% accepted) | 22.4 (80.2%) | **23.9** (78.7%) |
| Italian business letter | 19.7 (45.4%) | 20.6 (61.6%) | **22.1** (60.1%) |
| English story | 21.5 (58.4%) | — | 21.9 (59.8%) |

What the runs show:
- The Italian list keeps the acceptance of the full vocabulary at the cost of the short one: 3.7-4.4 ms per draft,
  against 9.9 ms with `--mtp-vocab 0`.
- 24576, 32768 and 49152 ids gave identical acceptance.
- English does not get worse, because the list keeps a prior on the default order.

## Building a list for another language

`tools/build_mtp_vocab.py` ranks token ids by their weighted frequency in sample text and word lists. It also adds
a small prior on the default order, which keeps the identifiers, paths and markdown a model still emits. It prints
the coverage of held-out text against the default order.

```bash
python3 tools/build_mtp_vocab.py --tokenizer models/qwen4-exl3-3.17bpw/tokenizer.json \
    --text news-sentences.txt:0.15 --text wiki-sentences.txt:0.15 --words words.txt:0.15 \
    --text assistant-replies.txt:0.25 --text agent.txt:0.15 --text code.txt:0.15 \
    --heldout "my text=sample.txt" --out vocab/qwen4_mtp_xx.txt
```

Use running text in the target language: Leipzig `*-sentences.txt` files work as they are. Assistant-style replies
matter more than encyclopedic text, because the draft predicts what the model writes. Without some tool-call and
code text the list misses tokens such as `<parameter=`, `curl` or `SELECT`, and agent outputs lose coverage.

Sources of `vocab/qwen4_mtp_it.txt`. `tools/mtp_vocab_sources.py` turns the last four into plain text:

| Source | Licence | Weight |
|---|---|---|
| [Leipzig Corpora Collection](https://wortschatz-leipzig.de/en/download/ita) `ita_news_2023_1M` | CC BY 4.0 | 0.15 |
| [Leipzig Corpora Collection](https://wortschatz-leipzig.de/en/download/ita) `ita_wikipedia_2021_1M` | CC BY 4.0 | 0.15 |
| [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) `it_full.txt` (OpenSubtitles 2018) | MIT / CC BY-SA 4.0 | 0.15 |
| [DeepMount00/italian_conversations](https://huggingface.co/datasets/DeepMount00/italian_conversations), assistant turns | CC | 0.25 |
| [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2), assistant turns, calls in Qwen `<tool_call>` format | Apache 2.0 | 0.15 |
| [nl2bash](https://huggingface.co/datasets/AnishJoshi/nl2bash-custom), [sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (CC BY 4.0), [python-codes-25k](https://huggingface.co/datasets/flytech/python-codes-25k) | not stated except sql-create-context | 0.15 |

The file only holds token ids ranked by frequency. It contains no text from the sources.
