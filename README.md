# nt2

Runs [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) on Apple silicon in Rust and
Metal. Powered by Neutrino, Fermion Research.

## Setup

Needs Rust 1.100 and Xcode with the Metal 4 toolchain. Tested only on an M5 Pro with macOS 26;
prompts are processed on the matrix units that the M5 generation introduced.

Put these files from the model page into `~/models/neutrino-2`, or point `--model` or `NT2_MODEL`
at another directory:

- `neutrino-2-mac.weights`
- `tokenizer.json`
- `chat_template.jinja`

Optional, for answers 25 to 45% faster: put `neutrino-2-draft-mac-v4.weights` from
[Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft) into
`~/models/neutrino-2-draft` or next to the other files. It is found there, or with `--draft` or
`NT2_DRAFT`. It guesses tokens for the model to check, so it changes the speed but not the answers.

```sh
make build
./target/release/nt2 info        # checks the files and the GPU
```

## Use

```sh
nt2 chat                         # /reset, /effort LEVEL, /exit
nt2 generate "Why is the sky blue?"
echo "Summarize: ..." | nt2 generate --effort none --temperature 0
nt2 serve                        # OpenAI-compatible, http://127.0.0.1:9931/v1
nt2 bench --profile              # speed, and GPU time per stage
```

| Option | Default | |
|---|---|---|
| `--effort` | `medium` | `none`, `minimal`, `low`, `medium`, `high`, `max` |
| `--max-new` | `16384` | most tokens per answer, thinking included |
| `--ctx` | `128k` | context size in tokens; see [memory](#memory-for-the-context) |
| `--temperature`, `--top-p` | `0.6`, `0.95` | temperature 0 is greedy |
| `--seed` | random | makes sampling repeatable |
| `--no-draft` | | decodes without the draft head |

`generate` prints the answer to stdout. Thinking and statistics go to stderr.

The server offers `/v1/chat/completions` (with streaming, tools, `stop`, `seed`,
`reasoning_effort` and `thinking_budget`), `/v1/models` and `/health`. It answers one request at a
time and queues the rest. Listening on anything but loopback requires `--api-key`.

### Memory for the context

A larger `--ctx` needs more RAM. All of it is reserved at startup, however short the prompt is:

| `--ctx` | RAM for the context | Total |
|---|---|---|
| `32k` | 1.1 GB | 2.5 GB |
| `64k` | 2.1 GB | 3.6 GB |
| `128k` (default) | 4.3 GB | 5.8 GB |
| `256k` | 8.6 GB | 10.1 GB |
| `512k` | 17 GB | 19 GB (estimate) |
| `1024k` (maximum) | 34 GB | 36 GB (estimate) |

The total is the peak for a short answer with the draft head. It does not count the mapped weights,
which take up to another 5 GB. `nt2 serve` can use more, because it keeps recent prompts for reuse.

## Speed and accuracy

Measured on an M5 Pro (20 GPU cores, 64 GB) against the official runtime 0.3.28, both with an fp16
cache. Without speculative decoding:

| | nt2 | official |
|---|---|---|
| Decoding after a 44-token prompt | 79 tok/s | 80 tok/s |
| Decoding after a 3,715-token prompt | 72 tok/s | 71 tok/s |
| Decoding after a 12,978-token prompt | 67 tok/s | 64 tok/s |
| 3,715-token prompt | 702 tok/s | 660 tok/s |
| 12,978-token prompt | 641 tok/s | 593 tok/s |

With the draft head, for the first 200 tokens of an answer. The speed depends on how predictable
the text is, and the two runtimes did not write the same text:

| | nt2, greedy | nt2, temperature 0.6 | official, greedy | official, 0.6 |
|---|---|---|---|---|
| Arithmetic | 116 tok/s | 111 tok/s | 131 tok/s | 98 tok/s |
| Python class | 120 tok/s | 108 tok/s | 118 tok/s | 111 tok/s |
| JSON | 115 tok/s | 107 tok/s | 95 tok/s | 93 tok/s |
| Story | 101 tok/s | 102 tok/s | 96 tok/s | 94 tok/s |

After an 18,000-token prompt it was 78 tok/s with the draft head and 62 without.

Greedy output was identical to the official runtime for 48 tokens after prompts of 44 and 3,715
tokens. After 12,978 tokens it diverged at the 11th, between two close candidates.

## License

The code in this repository is under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE).

The model weights are not included and are not covered by it. They are under the
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md):
free for personal, research and educational use, and for organisations with less than US$1M in both
revenue and funding, which must register commercial use. Larger organisations need a commercial
license from Fermion Research.
