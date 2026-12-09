# Models and runtime used for the paper

Ollama 0.40.21. Hardware: Apple M1, 8 GB RAM.

| Ollama name | ID | Digest | Parameters | Quantisation |
|---|---|---|---|---|
| llama3.2:3b | a80c4f17acd5 | a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72 | 3.2B | Q4_K_M |
| gemma3:4b | 68ceab7e468a | 68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7 | 3.9B | Q4_K_M |
| medgemma:4b | 9fe4e9a6c9bd | 9fe4e9a6c9bda2d007bb595515550eafbc8e226622adff9257f3241eba334c4d | 4.3B | Q4_K_M |

Decoding: greedy (temperature 0), seed 42, num_ctx 8192, num_predict 1024.
Prompts: `src/bhc_config.py` (`BASELINE` is the paper's E1 instruction; E2 appends `length_instruction(100, 140)`).

To reproduce exactly: `pip install -r environment/pip_freeze.txt`, then `ollama pull` each model and check that `ollama list` shows the same IDs.
